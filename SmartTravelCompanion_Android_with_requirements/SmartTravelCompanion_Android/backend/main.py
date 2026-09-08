import hashlib
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel

# --------------------------------------------------------------------------
# Flight status ML model (preprocessing + training lives in model_training.py)
# --------------------------------------------------------------------------
import model_training as _model_training_module


def _resolve_get_model():
    """
    main.py expects a function that returns:
        {"model": ..., "encoders": {...}, "feature_columns": [...], "target_column": "..."}

    This tries the common alternative names so main.py keeps working no
    matter which one model_training.py actually defines, and fails loudly
    (listing what IS available) if none match — instead of the opaque
    "cannot import name 'get_model'" ImportError.
    """
    candidates = ["get_model", "load_model", "get_flight_model", "train_model", "get_bundle"]
    for name in candidates:
        func = getattr(_model_training_module, name, None)
        if callable(func):
            return func

    available = [n for n in dir(_model_training_module) if not n.startswith("_")]
    raise ImportError(
        "model_training.py has no recognizable model-loading function "
        f"(tried {candidates}). Names actually defined in model_training.py: {available}. "
        "Rename your function to get_model(), or update the `candidates` list above "
        "to include its real name."
    )


get_model = _resolve_get_model()

# --------------------------------------------------------------------------
# Crowd level ML model (preprocessing + training + prediction all live
# together in crowd_model.py)
# --------------------------------------------------------------------------
from crowd_model import LOCATIONS, DAYS, is_airport, predict_crowd_level

app = FastAPI()

# Session cookie support (used to keep the user logged in after /api/login,
# and read back by /api/me, the AI assistant, and the wallet endpoints).
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("SECRET_KEY", "dev-secret-change-me"),
    max_age=60 * 60 * 24 * 30,  # 30 days
)

BASE_DIR = Path(__file__).resolve().parent
# "Forntend" lives NEXT TO "Backend" (i.e. one level above this file's
# folder), not inside it — so we go up one directory (.parent) before
# appending "Forntend".
FRONTEND_DIR = BASE_DIR.parent / "Forntend"
DB_PATH = BASE_DIR / "traveller.db"

EMAIL_RE = re.compile(r"^\S+@\S+\.\S+$")

STARTING_WALLET_BALANCE = 500


# --------------------------------------------------------------------------
# Database helpers
# --------------------------------------------------------------------------

def get_db():
    # Always use the same absolute database file beside main.py.
    # timeout prevents temporary database-lock failures.
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            phone TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wallets (
            user_id INTEGER PRIMARY KEY,
            balance INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wallet_transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            transaction_type TEXT NOT NULL,
            title TEXT NOT NULL,
            amount INTEGER NOT NULL,
            source TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            is_read INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_no TEXT NOT NULL UNIQUE,
            user_id INTEGER NOT NULL,
            type TEXT NOT NULL DEFAULT 'metro',
            from_station TEXT NOT NULL,
            to_station TEXT NOT NULL,
            passengers INTEGER NOT NULL,
            stops INTEGER NOT NULL DEFAULT 0,
            interchange INTEGER NOT NULL DEFAULT 0,
            total_fare INTEGER NOT NULL,
            issued_at TEXT NOT NULL,
            valid_upto TEXT NOT NULL,
            journey_type TEXT,
            distance_km REAL,
            platform TEXT,
            equipment_id TEXT,
            airline TEXT,
            flight_no TEXT,
            departure TEXT,
            arrival TEXT,
            travel_date TEXT,
            travel_class TEXT,
            gate TEXT,
            security TEXT,
            fare INTEGER DEFAULT 0,
            tax INTEGER DEFAULT 0,
            payment_method TEXT,
            status TEXT DEFAULT 'Confirmed',
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    # Backward-compatible migration for an existing traveller.db.
    ticket_columns = {
        "type": "TEXT NOT NULL DEFAULT 'metro'",
        "journey_type": "TEXT",
        "distance_km": "REAL",
        "platform": "TEXT",
        "equipment_id": "TEXT",
        "airline": "TEXT",
        "flight_no": "TEXT",
        "departure": "TEXT",
        "arrival": "TEXT",
        "travel_date": "TEXT",
        "travel_class": "TEXT",
        "gate": "TEXT",
        "security": "TEXT",
        "fare": "INTEGER DEFAULT 0",
        "tax": "INTEGER DEFAULT 0",
        "payment_method": "TEXT",
        "status": "TEXT DEFAULT 'Confirmed'",
    }
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(tickets)").fetchall()}
    for column, definition in ticket_columns.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE tickets ADD COLUMN {column} {definition}")

    conn.commit()
    conn.close()


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/api/db-status")
def api_db_status(request: Request):
    """Diagnostic endpoint showing the exact DB and current user's counts."""
    user_id = require_user_id(request)
    conn = get_db()
    try:
        wallet = conn.execute(
            "SELECT balance FROM wallets WHERE user_id = ?", (user_id,)
        ).fetchone()
        tickets = conn.execute(
            "SELECT COUNT(*) AS n FROM tickets WHERE user_id = ?", (user_id,)
        ).fetchone()["n"]
        transactions = conn.execute(
            "SELECT COUNT(*) AS n FROM wallet_transactions WHERE user_id = ?", (user_id,)
        ).fetchone()["n"]
        return {
            "database": str(DB_PATH),
            "user_id": user_id,
            "wallet_balance": int(wallet["balance"]) if wallet else 0,
            "ticket_count": int(tickets),
            "transaction_count": int(transactions),
        }
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Flight status model: load once at import time (trains automatically on
# first run if flight_model.pkl doesn't exist yet - see model_training.py)
# --------------------------------------------------------------------------

_flight_bundle = get_model()
_flight_model = _flight_bundle["model"]
_flight_encoders = _flight_bundle["encoders"]
_flight_feature_columns = _flight_bundle["feature_columns"]
_flight_target_column = _flight_bundle["target_column"]
_flight_target_encoder = _flight_encoders[_flight_target_column]

# "On Time" is treated as the only non-delayed outcome; anything else
# (Delayed, Cancelled, ...) counts as delayed for the frontend's is_delayed flag.
ON_TIME_LABEL = "On Time"


# --------------------------------------------------------------------------
# Password hashing (stdlib only — no extra dependency needed)
# --------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100_000)
    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, hex_digest = stored.split("$")
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100_000)
    return secrets.compare_digest(digest.hex(), hex_digest)


def require_user_id(request: Request) -> int:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not signed in")
    return user_id


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

@app.get("/")
def root(request: Request):
    if request.session.get("user_id"):
        return RedirectResponse(url="/home")
    return RedirectResponse(url="/login")


@app.get("/login")
def login_page(request: Request):
    # Already signed in (valid session cookie) — skip straight to home.
    if request.session.get("user_id"):
        return RedirectResponse(url="/home")
    return FileResponse(FRONTEND_DIR / "4.Login.html")


@app.get("/signup")
def signup_page(request: Request):
    if request.session.get("user_id"):
        return RedirectResponse(url="/home")
    return FileResponse(FRONTEND_DIR / "5.Signup.html")


@app.get("/home")
def home(request: Request):
    # Not signed in — send back to login instead of showing the home page.
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "1.Home.html")


@app.get("/flight-status")
def flight_status():
    return FileResponse(FRONTEND_DIR / "2.Flight_Status.html")


@app.get("/crowd")
def crowd():
    return FileResponse(FRONTEND_DIR / "3.Crowd.html")


@app.get("/metro-booking")
def Metro_Booking():
    return FileResponse(FRONTEND_DIR / "6.Metro_Booking.html")


@app.get("/flight-booking")
def Flight_Booking():
    return FileResponse(FRONTEND_DIR / "7.Flight_Booking.html")


@app.get("/smart-tips")
def smart_tips(request: Request):
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "9.Smart_Tips.html")


@app.get("/assistant")
def assistant(request: Request):
    # The AI Assistant reads/writes the signed-in user's wallet and tickets,
    # so it needs a session the same way /home does.
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "8.AI_Assistant.html")



@app.get("/profile")
def profile(request: Request):
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "10.Profile.html")


@app.get("/live-journey")
def live_Jou(request: Request):
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "11.Live_Journey.html")

@app.get("/wallet")
def wallet(request: Request):
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "12.Wallet.html")


@app.get("/tickets")
def tickets(request: Request):
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "13.Tickets.html")


@app.get("/notifications")
def notifications_page(request: Request):
    if not request.session.get("user_id"):
        return RedirectResponse(url="/login")
    return FileResponse(FRONTEND_DIR / "14.Notifications.html")


# --------------------------------------------------------------------------
# Auth: signup / login / logout / me
# --------------------------------------------------------------------------

class SignupRequest(BaseModel):
    name: str
    email: str
    phone: str
    password: str


class LoginRequest(BaseModel):
    identifier: str
    password: str
    remember: Optional[bool] = False


def error_response(status_code: int, message: str, field: Optional[str] = None):
    body = {"error": message}
    if field:
        body["field"] = field
    return JSONResponse(body, status_code=status_code)


@app.post("/api/signup")
def api_signup(payload: SignupRequest, request: Request):
    name = payload.name.strip()
    email = payload.email.strip().lower()
    phone = payload.phone.strip()
    password = payload.password

    if not name:
        return error_response(400, "Enter your full name", "name")
    if not EMAIL_RE.match(email):
        return error_response(400, "Enter a valid email address", "email")
    if len(phone) < 7:
        return error_response(400, "Enter a valid phone number", "phone")
    if len(password) < 8:
        return error_response(400, "Password must be at least 8 characters", "pass")

    conn = get_db()
    existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if existing:
        conn.close()
        return error_response(409, "An account with this email already exists", "email")

    password_hash = hash_password(password)
    cur = conn.execute(
        "INSERT INTO users (name, email, phone, password_hash) VALUES (?, ?, ?, ?)",
        (name, email, phone, password_hash),
    )
    user_id = cur.lastrowid
    # Every new account starts with a wallet so the AI assistant / metro
    # booking flow has a balance to work with right away.
    conn.execute(
        "INSERT OR IGNORE INTO wallets (user_id, balance) VALUES (?, ?)",
        (user_id, STARTING_WALLET_BALANCE),
    )
    conn.commit()
    conn.close()

    # Log the new account straight in with a fresh session, replacing any
    # stale session cookie left over from a previous user on this browser —
    # otherwise /api/wallet, /api/wallet/transactions, and the tickets
    # endpoints would keep serving the OLD session's user_id, making a brand
    # new signup appear to inherit the previous user's wallet/ticket history.
    request.session.clear()
    request.session["user_id"] = user_id
    request.session["user_name"] = name

    return JSONResponse(
        {"message": "Account created successfully", "user": {"id": user_id, "name": name, "email": email}},
        status_code=201,
    )


@app.post("/api/login")
def api_login(payload: LoginRequest, request: Request):
    identifier = payload.identifier.strip().lower()
    password = payload.password

    if not identifier:
        return error_response(400, "Enter your email or phone number", "email")
    if not password:
        return error_response(400, "Enter your password", "pass")

    conn = get_db()
    user = conn.execute(
        "SELECT * FROM users WHERE email = ? OR phone = ?", (identifier, identifier)
    ).fetchone()
    conn.close()

    if not user or not verify_password(password, user["password_hash"]):
        return error_response(401, "Invalid email/phone or password")

    request.session["user_id"] = user["id"]
    request.session["user_name"] = user["name"]

    return JSONResponse(
        {"message": "Signed in successfully", "user": {"id": user["id"], "name": user["name"], "email": user["email"]}},
        status_code=200,
    )


@app.get("/api/logout")
def api_logout(request: Request):
    request.session.clear()
    return JSONResponse({"message": "Logged out"})


@app.get("/api/me")
def api_me(request: Request):
    user_id = require_user_id(request)
    conn = get_db()
    user = conn.execute("SELECT email FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return {
        "user": {
            "id": user_id,
            "name": request.session.get("user_name"),
            "email": user["email"] if user else None,
        }
    }


# --------------------------------------------------------------------------
# Wallet
# --------------------------------------------------------------------------

def get_or_create_wallet(conn, user_id: int) -> int:
    row = conn.execute(
        "SELECT balance FROM wallets WHERE user_id = ?",
        (user_id,),
    ).fetchone()

    if row is None:
        conn.execute(
            "INSERT OR IGNORE INTO wallets (user_id, balance) VALUES (?, ?)",
            (user_id, STARTING_WALLET_BALANCE),
        )
        row = conn.execute(
            "SELECT balance FROM wallets WHERE user_id = ?",
            (user_id,),
        ).fetchone()

    return row["balance"] if row else STARTING_WALLET_BALANCE


# --------------------------------------------------------------------------
# Notifications
# --------------------------------------------------------------------------

def create_notification(conn, user_id: int, title: str, message: str, category: str = "general") -> None:
    """Insert a notification row. Uses the caller's connection/transaction —
    it does NOT commit, so call this alongside the rest of an atomic
    operation (e.g. inside the same BEGIN IMMEDIATE block as a cancellation)
    and let the caller's own conn.commit() persist it."""
    conn.execute(
        """
        INSERT INTO notifications (user_id, title, message, category, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (user_id, title, message, category, datetime.now().isoformat()),
    )


@app.get("/api/notifications")
def api_get_notifications(request: Request):
    user_id = require_user_id(request)
    conn = get_db()
    try:
        rows = conn.execute(
            """
            SELECT id, title, message, category, is_read, created_at
            FROM notifications
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 100
            """,
            (user_id,),
        ).fetchall()

        notifications = [
            {
                "id": row["id"],
                "title": row["title"],
                "message": row["message"],
                "category": row["category"],
                "is_read": bool(row["is_read"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

        unread_count = sum(1 for n in notifications if not n["is_read"])

        return {"notifications": notifications, "unread_count": unread_count}
    finally:
        conn.close()


@app.post("/api/notifications/{notification_id}/read")
def api_mark_notification_read(notification_id: int, request: Request):
    user_id = require_user_id(request)
    conn = get_db()
    try:
        cur = conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?",
            (notification_id, user_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Notification not found.")
        return {"message": "Marked as read."}
    finally:
        conn.close()


@app.post("/api/notifications/read-all")
def api_mark_all_notifications_read(request: Request):
    user_id = require_user_id(request)
    conn = get_db()
    try:
        conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE user_id = ? AND is_read = 0",
            (user_id,),
        )
        conn.commit()
        return {"message": "All notifications marked as read."}
    finally:
        conn.close()


@app.get("/api/wallet")
def api_wallet(request: Request):
    user_id = require_user_id(request)
    conn = get_db()

    try:
        balance = get_or_create_wallet(conn, user_id)
        conn.commit()
        return {"balance": balance}
    finally:
        conn.close()


class AddMoneyRequest(BaseModel):
    amount: int
    source: str = "bank"


@app.post("/api/wallet/add-money")
def api_add_money(payload: AddMoneyRequest, request: Request):
    user_id = require_user_id(request)
    amount = int(payload.amount)

    if amount <= 0:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid amount.",
        )

    if amount > 50000:
        raise HTTPException(
            status_code=400,
            detail="Maximum single top-up is ₹50,000.",
        )

    conn = get_db()

    try:
        conn.execute("BEGIN IMMEDIATE")

        current_balance = get_or_create_wallet(conn, user_id)
        wallet_limit = 50000

        if current_balance + amount > wallet_limit:
            available = wallet_limit - current_balance
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Wallet limit is ₹50,000. "
                    f"You can add up to ₹{max(available, 0)} more."
                ),
            )

        new_balance = current_balance + amount

        conn.execute(
            "UPDATE wallets SET balance = ? WHERE user_id = ?",
            (new_balance, user_id),
        )

        conn.execute(
            """
            INSERT INTO wallet_transactions
            (user_id, transaction_type, title, amount, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                "credit",
                "Added from HDFC Bank",
                amount,
                payload.source,
                datetime.now().isoformat(),
            ),
        )

        conn.commit()

        return {
            "success": True,
            "message": f"₹{amount} added successfully.",
            "amount": amount,
            "balance": new_balance,
        }

    except HTTPException:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        print("ADD MONEY ERROR:", repr(e))
        raise HTTPException(
            status_code=500,
            detail="Unable to add money to wallet.",
        )
    finally:
        conn.close()


@app.get("/api/wallet/transactions")
def api_wallet_transactions(request: Request):
    user_id = require_user_id(request)
    conn = get_db()

    try:
        rows = conn.execute(
            """
            SELECT id, transaction_type, title, amount, source, created_at
            FROM wallet_transactions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 50
            """,
            (user_id,),
        ).fetchall()

        transactions = []

        for row in rows:
            transactions.append({
                "id": row["id"],
                "type": "topup" if row["transaction_type"] == "credit" else "debit",
                "title": row["title"],
                "amount": row["amount"],
                "source": row["source"],
                "date": row["created_at"],
            })

        return {"transactions": transactions}
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Metro route / fare logic (Python port of the assistant's JS, kept as the
# source of truth so a client can't just send its own fare to book_ticket)
# --------------------------------------------------------------------------

PURPLE = ["PCMC", "Bhosari", "Kasarwadi", "Dapodi", "Khadki",
          "Shivajinagar", "Civil Court", "Budhwar Peth", "Mandai", "Swargate"]
AQUA = ["Vanaz", "Anand Nagar", "Nal Stop", "Deccan Gymkhana", "PMC",
        "Pune Railway Station", "Ruby Hall Clinic", "Yerawada",
        "Kalyani Nagar", "Ramwadi"]
INTERCHANGE = "Civil Court"
ALL_STATIONS = {s: True for s in PURPLE + AQUA}


def line_of(station: str):
    lines = []
    if station in PURPLE:
        lines.append("purple")
    if station in AQUA:
        lines.append("aqua")
    return lines


def fare_for_stops(stops: int) -> int:
    if stops <= 2:
        return 10
    if stops <= 4:
        return 20
    if stops <= 7:
        return 30
    if stops <= 11:
        return 40
    return 50


def build_route(source: str, dest: str):

    # Same line
    if source in PURPLE and dest in PURPLE:
        stops = abs(PURPLE.index(source) - PURPLE.index(dest))

        return {
            "interchange": False,
            "stops": stops,
            "fare": fare_for_stops(stops)
        }

    if source in AQUA and dest in AQUA:
        stops = abs(AQUA.index(source) - AQUA.index(dest))

        return {
            "interchange": False,
            "stops": stops,
            "fare": fare_for_stops(stops)
        }

    # Purple -> Aqua
    if source in PURPLE and dest in AQUA:

        stops = (
            abs(PURPLE.index(source) - PURPLE.index(INTERCHANGE))
            + abs(AQUA.index("Pune Railway Station") - AQUA.index(dest))
        )

        return {
            "interchange": True,
            "stops": stops,
            "fare": fare_for_stops(stops)
        }

    # Aqua -> Purple
    if source in AQUA and dest in PURPLE:

        stops = (
            abs(AQUA.index(source) - AQUA.index("Pune Railway Station"))
            + abs(PURPLE.index(INTERCHANGE) - PURPLE.index(dest))
        )

        return {
            "interchange": True,
            "stops": stops,
            "fare": fare_for_stops(stops)
        }

    raise HTTPException(
        status_code=400,
        detail="Unable to calculate route."
    )


def gen_ticket_no(prefix: str, now: datetime) -> str:
    rand = secrets.randbelow(900) + 100
    return f"{prefix}{now.strftime('%Y%m%d%H%M%S')}{rand}"


class BookTicketRequest(BaseModel):
    from_station: str
    to_station: str
    passengers: int
    journey_type: str = "Single"


@app.post("/api/book-ticket")
def api_book_ticket(payload: BookTicketRequest, request: Request):
    """Atomically deduct the logged-in user's wallet and store a metro ticket."""
    user_id = require_user_id(request)

    source = payload.from_station.strip()
    dest = payload.to_station.strip()

    if source not in ALL_STATIONS or dest not in ALL_STATIONS:
        raise HTTPException(status_code=400, detail="Unknown station.")
    if source == dest:
        raise HTTPException(status_code=400, detail="Source and destination are the same station.")
    if payload.passengers < 1 or payload.passengers > 6:
        raise HTTPException(status_code=400, detail="Passengers must be between 1 and 6.")

    route = build_route(source, dest)
    total_fare = route["fare"] * payload.passengers

    conn = get_db()
    try:
        # BEGIN IMMEDIATE prevents two simultaneous bookings from spending
        # the same wallet balance.
        conn.execute("BEGIN IMMEDIATE")
        balance = get_or_create_wallet(conn, user_id)

        if total_fare > balance:
            raise HTTPException(
                status_code=400,
                detail=f"Your wallet balance (₹{balance}) is not enough for this ticket (₹{total_fare}).",
            )

        now = datetime.now()
        valid_upto = now + timedelta(hours=2)
        ticket_no = gen_ticket_no("PM", now)

        station_index = PURPLE.index(source) if source in PURPLE else AQUA.index(source)
        platform = f"PF {1 + (station_index % 2)}"
        equipment_id = f"EQ{1000 + secrets.randbelow(9000)}"
        new_balance = balance - total_fare

        conn.execute(
            "UPDATE wallets SET balance = ? WHERE user_id = ?",
            (new_balance, user_id),
        )
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_no, user_id, type, from_station, to_station,
                passengers, stops, interchange, total_fare,
                issued_at, valid_upto, journey_type, distance_km,
                platform, equipment_id, fare, tax, payment_method, status
            )
            VALUES (?, ?, 'metro', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'wallet', 'Confirmed')
            """,
            (
                ticket_no, user_id, source, dest, payload.passengers,
                route["stops"], int(route["interchange"]), total_fare,
                now.isoformat(), valid_upto.isoformat(),
                payload.journey_type.strip() or "Single",
                float(route["stops"]), platform, equipment_id,
                total_fare,
            ),
        )

        conn.execute(
            """
            INSERT INTO wallet_transactions
            (user_id, transaction_type, title, amount, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                "debit",
                f"Metro: {source} → {dest}",
                total_fare,
                "metro",
                now.isoformat(),
            ),
        )

        conn.commit()

        return {
            "ticket_no": ticket_no,
            "type": "metro",
            "from_station": source,
            "to_station": dest,
            "passengers": payload.passengers,
            "stops": route["stops"],
            "interchange": route["interchange"],
            "total_fare": total_fare,
            "platform": platform,
            "equipment_id": equipment_id,
            "issued_at": now.isoformat(),
            "valid_upto": valid_upto.isoformat(),
            "new_balance": new_balance,
        }
    except HTTPException:
        conn.rollback()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


class BookFlightRequest(BaseModel):
    from_city: str
    to_city: str
    airline: str
    flight_no: str
    departure: str
    arrival: str
    travel_date: str
    travel_class: str
    passengers: int
    fare: int
    tax: int = 0
    gate: str
    security: str
    payment_method: str = "wallet"


@app.post("/api/book-flight")
def api_book_flight(payload: BookFlightRequest, request: Request):
    """Atomically deduct wallet balance and permanently store a flight ticket."""
    user_id = require_user_id(request)

    if payload.passengers < 1 or payload.passengers > 6:
        raise HTTPException(status_code=400, detail="Passengers must be between 1 and 6.")
    if payload.fare < 0 or payload.tax < 0:
        raise HTTPException(status_code=400, detail="Invalid fare.")
    if not payload.from_city.strip() or not payload.to_city.strip():
        raise HTTPException(status_code=400, detail="Source and destination are required.")
    if payload.from_city.strip() == payload.to_city.strip():
        raise HTTPException(status_code=400, detail="Source and destination cannot be the same.")

    total = payload.fare + payload.tax
    if total <= 0:
        raise HTTPException(status_code=400, detail="Invalid total fare.")

    conn = get_db()
    try:
        conn.execute("BEGIN IMMEDIATE")
        balance = get_or_create_wallet(conn, user_id)

        if total > balance:
            raise HTTPException(
                status_code=400,
                detail=f"Your wallet balance (₹{balance}) is not enough for this flight (₹{total}).",
            )

        now = datetime.now()
        ticket_no = gen_ticket_no("FL", now)
        new_balance = balance - total

        conn.execute(
            "UPDATE wallets SET balance = ? WHERE user_id = ?",
            (new_balance, user_id),
        )
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_no, user_id, type, from_station, to_station,
                passengers, stops, interchange, total_fare,
                issued_at, valid_upto,
                airline, flight_no, departure, arrival, travel_date,
                travel_class, gate, security, fare, tax,
                payment_method, status
            )
            VALUES (?, ?, 'flight', ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Confirmed')
            """,
            (
                ticket_no, user_id,
                payload.from_city.strip(), payload.to_city.strip(),
                payload.passengers, total,
                now.isoformat(), now.isoformat(),
                payload.airline.strip(), payload.flight_no.strip(),
                payload.departure.strip(), payload.arrival.strip(),
                payload.travel_date.strip(), payload.travel_class.strip(),
                payload.gate.strip(), payload.security.strip(),
                payload.fare, payload.tax, payload.payment_method.strip(),
            ),
        )

        conn.execute(
            """
            INSERT INTO wallet_transactions
            (user_id, transaction_type, title, amount, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                "debit",
                f"Flight: {payload.from_city.strip()} → {payload.to_city.strip()}",
                total,
                "flight",
                now.isoformat(),
            ),
        )

        conn.commit()

        return {
            "ticket_no": ticket_no,
            "type": "flight",
            "from": payload.from_city.strip(),
            "to": payload.to_city.strip(),
            "airline": payload.airline.strip(),
            "flight_no": payload.flight_no.strip(),
            "departure": payload.departure.strip(),
            "arrival": payload.arrival.strip(),
            "date": payload.travel_date.strip(),
            "class": payload.travel_class.strip(),
            "passengers": payload.passengers,
            "fare": payload.fare,
            "tax": payload.tax,
            "total": total,
            "gate": payload.gate.strip(),
            "security": payload.security.strip(),
            "paymentMethod": payload.payment_method.strip(),
            "status": "Confirmed",
            "bookedAt": now.isoformat(),
            "new_balance": new_balance,
        }
    except HTTPException:
        conn.rollback()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ticket_row_to_dict(row):
    d = dict(row)
    result = {
        "id": d["ticket_no"],
        "type": d.get("type") or "metro",
        "from": d["from_station"],
        "to": d["to_station"],
        "passengers": d["passengers"],
        "fare": d["total_fare"],
        "total": d["total_fare"],
        "date": d["issued_at"],
        "bookedAt": d["issued_at"],
        "status": d.get("status") or "Confirmed",
    }

    if result["type"] == "flight":
        result.update({
            "airline": d.get("airline") or "",
            "flightNo": d.get("flight_no") or "",
            "departure": d.get("departure") or "",
            "arrival": d.get("arrival") or "",
            "date": d.get("travel_date") or d["issued_at"],
            "class": d.get("travel_class") or "",
            "fare": d.get("fare") or 0,
            "tax": d.get("tax") or 0,
            "total": d["total_fare"],
            "gate": d.get("gate") or "",
            "security": d.get("security") or "",
            "paymentMethod": d.get("payment_method") or "wallet",
        })
    else:
        result.update({
            "journeyType": d.get("journey_type") or "Single",
            "stops": d.get("stops") or 0,
            "interchange": bool(d.get("interchange")),
            "distance": d.get("distance_km") or 0,
            "platform": d.get("platform") or "-",
            "equipment": d.get("equipment_id") or "-",
            "validUpto": d.get("valid_upto") or "",
            "needsInterchange": bool(d.get("interchange")),
        })
    return result


@app.get("/api/tickets")
def api_get_tickets(request: Request):
    user_id = require_user_id(request)
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM tickets WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        return {"tickets": [ticket_row_to_dict(row) for row in rows]}
    finally:
        conn.close()


@app.post("/api/tickets/{ticket_no}/cancel")
def api_cancel_ticket(ticket_no: str, request: Request):
    """Cancel a Confirmed ticket and refund its fare to the user's wallet."""
    user_id = require_user_id(request)

    conn = get_db()
    try:
        # BEGIN IMMEDIATE prevents a double-cancel (or a cancel racing a new
        # booking) from crediting the refund twice or losing the update.
        conn.execute("BEGIN IMMEDIATE")

        ticket = conn.execute(
            "SELECT * FROM tickets WHERE ticket_no = ? AND user_id = ?",
            (ticket_no, user_id),
        ).fetchone()

        if not ticket:
            raise HTTPException(status_code=404, detail="Ticket not found.")

        current_status = ticket["status"] or "Confirmed"
        if current_status == "Cancelled":
            raise HTTPException(status_code=400, detail="This ticket is already cancelled.")

        refund_amount = int(ticket["total_fare"] or 0)
        balance = get_or_create_wallet(conn, user_id)
        new_balance = balance + refund_amount

        conn.execute(
            "UPDATE tickets SET status = 'Cancelled' WHERE ticket_no = ? AND user_id = ?",
            (ticket_no, user_id),
        )
        conn.execute(
            "UPDATE wallets SET balance = ? WHERE user_id = ?",
            (new_balance, user_id),
        )

        ticket_type = (ticket["type"] or "metro").capitalize()
        route_label = f"{ticket['from_station']} \u2192 {ticket['to_station']}"
        conn.execute(
            """
            INSERT INTO wallet_transactions
            (user_id, transaction_type, title, amount, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                "credit",
                f"Refund: {ticket_type} {route_label}",
                refund_amount,
                "refund",
                datetime.now().isoformat(),
            ),
        )

        create_notification(
            conn,
            user_id,
            title="Ticket Cancelled",
            message=f"Your {ticket_type} ticket ({route_label}) was cancelled. \u20b9{refund_amount} has been refunded to your wallet.",
            category="refund",
        )

        conn.commit()

        return {
            "message": f"Ticket cancelled. \u20b9{refund_amount} refunded to your wallet.",
            "ticket_no": ticket_no,
            "status": "Cancelled",
            "refund_amount": refund_amount,
            "new_balance": new_balance,
        }
    except HTTPException:
        conn.rollback()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@app.delete("/api/tickets/{ticket_no}")
def api_delete_ticket(ticket_no: str, request: Request):
    user_id = require_user_id(request)
    conn = get_db()
    try:
        cur = conn.execute(
            "DELETE FROM tickets WHERE ticket_no = ? AND user_id = ?",
            (ticket_no, user_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Ticket not found.")
        return {"message": "Ticket deleted successfully"}
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Flight status prediction
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------

class FlightInput(BaseModel):
    airline: str
    source: str
    destination: str
    weather: str


def run_flight_prediction(payload: FlightInput):
    """
    Predict flight status using the trained ML model.
    """

    raw = {
        "airline": payload.airline,
        "source": payload.source,
        "destination": payload.destination,
        "weather": payload.weather,
    }

    # Encode input using the SAME encoders used during training
    encoded = []

    for col in _flight_feature_columns:

        if col not in raw:
            raise HTTPException(
                status_code=400,
                detail=f"Missing input column: {col}"
            )

        le = _flight_encoders[col]
        value = raw[col]

        # Check whether value exists in training data
        if value not in le.classes_:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown {col}: '{value}'. "
                    f"Known values: {list(le.classes_)}"
                )
            )

        encoded.append(
            le.transform([value])[0]
        )

    # Predict status
    prediction = _flight_model.predict([encoded])[0]

    # Prediction probabilities
    probabilities = _flight_model.predict_proba([encoded])[0]

    # Find predicted class
    pred_index = probabilities.argmax()

    predicted_status = _flight_target_encoder.inverse_transform(
        [pred_index]
    )[0]

    # Calculate delay risk
    if ON_TIME_LABEL in _flight_target_encoder.classes_:

        on_time_index = list(
            _flight_target_encoder.classes_
        ).index(ON_TIME_LABEL)

        delay_risk = 1 - probabilities[on_time_index]

    else:

        delay_risk = 1 - probabilities.max()

    # Determine whether flight is delayed
    is_delayed = predicted_status != ON_TIME_LABEL

    # Find most important feature
    try:

        importances = _flight_model.feature_importances_

        top_feature_index = importances.argmax()

        top_feature = _flight_feature_columns[
            top_feature_index
        ]

        primary_factor = (
            f"{top_feature.capitalize()}: "
            f"{raw[top_feature]}"
        )

    except Exception:

        primary_factor = f"Weather: {raw['weather']}"

    return {
        "prediction": predicted_status,
        "status": predicted_status,
        "is_delayed": bool(is_delayed),
        "delay_risk_percent": round(
            float(delay_risk) * 100,
            1
        ),
        "primary_factor": primary_factor
    }


# ------------------------------------------------------------
# Main API endpoint
# ------------------------------------------------------------

@app.post("/api/predict-flight")
def predict_flight(payload: FlightInput):

    return run_flight_prediction(payload)


# ------------------------------------------------------------
# Additional endpoint for simple HTML/JavaScript connection
# ------------------------------------------------------------
# This allows your HTML to use:
# http://127.0.0.1:8000/predict
#
# Your existing /api/predict-flight endpoint will continue
# working as well.

@app.post("/predict")
def predict_flight_simple(payload: FlightInput):

    return run_flight_prediction(payload)


# --------------------------------------------------------------------------
# Crowd level prediction
# --------------------------------------------------------------------------

class CrowdInput(BaseModel):
    location: str
    use_current_time: bool = False
    day: Optional[str] = None
    time: Optional[str] = None  # "HH:MM" 24-hour, from <input type="time">


def crowd_note(location: str, hour: int) -> str:
    if is_airport(location) and (5 <= hour <= 8 or 18 <= hour <= 22):
        return "Flight departure/arrival rush around this time."
    if not is_airport(location) and (9 <= hour <= 11 or 18 <= hour <= 20):
        return "Typical commute rush hour."
    if hour <= 4 or hour >= 23:
        return "Quiet overnight hours."
    return "Crowd levels are typically moderate at this time."


@app.post("/api/predict-crowd")
def predict_crowd(payload: CrowdInput):
    if payload.location not in LOCATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown location: '{payload.location}'. Known values: {LOCATIONS}",
        )

    if payload.use_current_time:
        now = datetime.now()
        hour = now.hour
        day = DAYS[now.weekday()]
    else:
        if not payload.day or not payload.time:
            raise HTTPException(
                status_code=400,
                detail="day and time are required when use_current_time is false.",
            )
        hour = int(payload.time.split(":")[0])
        day = payload.day

    result = predict_crowd_level(payload.location, day, hour)
    level = result["level"]

    return {
        "level": level,  # "low" | "medium" | "high"
        "crowd_score": result["crowd_score"],
        "gauge_fill": {"low": 1, "medium": 2, "high": 3}[level],
        "note": crowd_note(payload.location, hour),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)