[app]
title = CameraOverlay
package.name = cameraoverlay
package.domain = org.example
source.dir = .
source.include_exts = py
version = 1.0

requirements = python3,kivy==2.3.1,numpy,opencv

# Camera permission is required
android.permissions = CAMERA

android.api = 33
android.minapi = 26
android.ndk = 25b
android.sdk = 33
android.archs = arm64-v8a

# Orientation
orientation = portrait

# Fullscreen
fullscreen = 0

[buildozer]
log_level = 2
warn_on_root = 1
