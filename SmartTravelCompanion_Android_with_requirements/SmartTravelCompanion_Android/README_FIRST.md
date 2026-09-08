# Smart Travel Companion — Android Studio Project

This folder contains an Android Studio WebView app created around the supplied Smart Travel Companion FastAPI project.

## What is included

- `app/` — Android Studio application shell.
- `backend/` — your supplied FastAPI backend and ML files.
- `Forntend/` — your supplied HTML frontend.

## Important architecture

The APK does **not** run Python/FastAPI inside Android. The APK opens the FastAPI application in Android WebView. Therefore the backend must be reachable from the phone.

### Android Emulator

The default debug URL is:

`http://10.0.2.2:8000`

Start FastAPI on the laptop with:

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Then run the Android app in the emulator.

### Physical Android phone on the same Wi-Fi

1. Run `ipconfig` on Windows.
2. Find the laptop IPv4 address, for example `192.168.1.10`.
3. In `app/build.gradle.kts`, change the debug `BACKEND_URL` from `http://10.0.2.2:8000` to `http://192.168.1.10:8000`.
4. Keep the laptop and phone on the same Wi-Fi.
5. Allow Python/Uvicorn through Windows Firewall if Windows asks.
6. Run the app from Android Studio on the phone.

## Production

For a real APK that works when the laptop is OFF, deploy the FastAPI backend to a server and use an HTTPS URL in the release `BACKEND_URL`, for example:

`https://api.example.com`

Then disable cleartext HTTP in the manifest/network security config before release.

## Open in Android Studio

Open **this folder** (`SmartTravelCompanion_Android`) in Android Studio. Let Gradle sync. Then connect your Android phone with USB debugging enabled, select the device, and press Run.

## Generate APK

Android Studio: `Build` → `Generate App Bundles or APKs` → `Generate APKs`.

The debug APK is normally under:

`app/build/outputs/apk/debug/app-debug.apk`

## Current app behavior

- Uses your existing HTML/CSS/JavaScript screens.
- Uses your existing FastAPI endpoints.
- Keeps the FastAPI session cookie in WebView.
- Supports Android Back navigation through web history.
- Opens external links in the appropriate Android app/browser.
- Supports local HTTP for development.
