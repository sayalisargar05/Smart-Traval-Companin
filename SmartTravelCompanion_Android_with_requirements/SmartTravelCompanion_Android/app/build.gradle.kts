plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.smarttravel.companion"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.smarttravel.companion"
        minSdk = 23
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        debug {
            // Change this to your laptop's IPv4 address for a physical phone.
            // Android Emulator can use http://10.0.2.2:8000 for a server on the host PC.
            buildConfigField("String", "BACKEND_URL", "\"http://10.0.2.2:8000\"")
        }
        release {
            isMinifyEnabled = false
            // For production, change BACKEND_URL to an HTTPS cloud/server URL and
            // disable cleartext traffic in AndroidManifest.xml/network_security_config.xml.
            buildConfigField("String", "BACKEND_URL", "\"https://YOUR-BACKEND-DOMAIN.example\"")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    buildFeatures {
        buildConfig = true
    }
}

dependencies {
    // No third-party Android libraries are required for the WebView shell.
}
