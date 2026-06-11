"""
CameraOverlay — Android/Desktop Camera Version
================================================
Same modes as the Windows RobloxOverlay:
  - Normal   : raw camera feed
  - Edge     : Canny edge detection
  - Motion   : MOG2 background subtraction + optional rainbow colormap

Controls (on-screen buttons):
  [MODE]    — cycle Normal → Edge → Motion
  [RAINBOW] — toggle rainbow colormap (Motion mode only)
  [RESET]   — reset background model
  [QUIT]    — exit

Requirements
------------
  pip install kivy opencv-contrib-python numpy

For Android build (Buildozer):
  - See buildozer.spec section at the bottom of this file
  - Needs: kivy, opencv (p4a recipe), numpy
"""

import threading
import time

import cv2
import numpy as np

# Kivy imports
from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.core.window import Window

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODE_NORMAL = 0
MODE_EDGE   = 1
MODE_MOTION = 2
MODE_NAMES  = ["NORMAL", "EDGE", "MOTION"]

MOTION_HISTORY      = 15
MOG2_VAR_THRESHOLD  = 0.1
MOTION_LEARN_RATE   = -1
BG_REFRESH_INTERVAL = 8
TARGET_FPS          = 30   # camera capture fps


# ---------------------------------------------------------------------------
# CV Processor (CPU — OpenCL-accelerated on Android via cv2.UMat if available)
# ---------------------------------------------------------------------------
class CVProcessor:
    def __init__(self):
        self._kernel        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._cached_bg     = None
        self._bg_frame_count = 0
        self._reset_mog2()

    def _reset_mog2(self):
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=MOTION_HISTORY,
            varThreshold=MOG2_VAR_THRESHOLD,
            detectShadows=False,
        )
        self._cached_bg      = None
        self._bg_frame_count = 0

    def reset_bg(self):
        self._reset_mog2()

    def process(self, frame_bgr: np.ndarray, mode: int, rainbow: bool) -> np.ndarray:
        if mode == MODE_NORMAL:
            return frame_bgr

        if mode == MODE_EDGE:
            gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        # MODE_MOTION
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        fg   = self.bg_sub.apply(gray, learningRate=MOTION_LEARN_RATE)
        mask = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)

        self._bg_frame_count += 1
        if self._bg_frame_count >= BG_REFRESH_INTERVAL or self._cached_bg is None:
            bg = self.bg_sub.getBackgroundImage()
            if bg is not None:
                self._cached_bg = bg if bg.ndim == 2 else cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
            self._bg_frame_count = 0

        if self._cached_bg is not None:
            diff      = cv2.absdiff(gray, self._cached_bg)
            intensity = cv2.bitwise_and(diff, diff, mask=mask)
            if cv2.countNonZero(intensity) > 200:
                cv2.normalize(intensity, intensity, 0, 255, cv2.NORM_MINMAX)
        else:
            intensity = mask

        if rainbow:
            return cv2.applyColorMap(intensity, cv2.COLORMAP_JET)
        else:
            return cv2.cvtColor(intensity, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Triple buffer (same pattern as Windows version)
# ---------------------------------------------------------------------------
class TripleBuffer:
    def __init__(self):
        self._slots     = [None, None, None]
        self._lock      = threading.Lock()
        self._write_idx = 0
        self._ready_idx = 1
        self._free_idx  = 2
        self._has_frame = False

    def put(self, frame: np.ndarray):
        self._slots[self._write_idx] = frame
        with self._lock:
            self._free_idx, self._ready_idx, self._write_idx = (
                self._ready_idx, self._write_idx, self._free_idx,
            )
            self._has_frame = True

    def get_nowait(self):
        with self._lock:
            if not self._has_frame:
                return None, False
            self._has_frame = False
            return self._slots[self._ready_idx], True


# ---------------------------------------------------------------------------
# Main UI widget
# ---------------------------------------------------------------------------
class OverlayWidget(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", **kwargs)

        self._mode          = MODE_NORMAL
        self._rainbow       = False
        self._running       = True
        self._proc          = CVProcessor()
        self._tbuf          = TripleBuffer()

        # --- Camera image display ---
        self._img_widget = Image(allow_stretch=True, keep_ratio=True)
        self.add_widget(self._img_widget)

        # --- Status label ---
        self._status = Label(
            text=self._status_text(),
            size_hint=(1, None),
            height=36,
            font_size="14sp",
            color=(0.2, 1, 0.4, 1),
            bold=True,
        )
        self.add_widget(self._status)

        # --- Button bar ---
        btn_bar = BoxLayout(
            orientation="horizontal",
            size_hint=(1, None),
            height=64,
            spacing=6,
            padding=[6, 4],
        )

        btn_style = dict(
            bold=True,
            font_size="15sp",
            background_color=(0.1, 0.1, 0.1, 1),
            color=(1, 1, 1, 1),
        )

        self._btn_mode = Button(text="MODE", **btn_style)
        self._btn_mode.bind(on_press=self._on_mode)
        btn_bar.add_widget(self._btn_mode)

        self._btn_rainbow = Button(text="RAINBOW: OFF", **btn_style)
        self._btn_rainbow.bind(on_press=self._on_rainbow)
        btn_bar.add_widget(self._btn_rainbow)

        btn_reset = Button(text="RESET BG", **btn_style)
        btn_reset.bind(on_press=self._on_reset)
        btn_bar.add_widget(btn_reset)

        btn_quit = Button(text="QUIT", background_color=(0.6, 0.1, 0.1, 1),
                          bold=True, font_size="15sp", color=(1, 1, 1, 1))
        btn_quit.bind(on_press=self._on_quit)
        btn_bar.add_widget(btn_quit)

        self.add_widget(btn_bar)

        # --- Start camera worker thread ---
        self._cap         = None
        self._stop_event  = threading.Event()
        self._cam_thread  = threading.Thread(
            target=self._camera_worker, daemon=True, name="CameraWorker",
        )
        self._cam_thread.start()

        # --- Kivy clock: pull frames at TARGET_FPS ---
        Clock.schedule_interval(self._update_display, 1.0 / TARGET_FPS)

    # ------------------------------------------------------------------
    def _status_text(self):
        mode_color = ["[color=aaffaa]", "[color=aaeeff]", "[color=ffaa44]"][self._mode]
        rainbow_str = "  🌈 ON" if self._rainbow and self._mode == MODE_MOTION else ""
        return f"{mode_color}Mode: {MODE_NAMES[self._mode]}[/color]{rainbow_str}"

    def _refresh_status(self):
        self._status.markup = True
        self._status.text   = self._status_text()

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------
    def _on_mode(self, *_):
        self._mode = (self._mode + 1) % 3
        if self._mode == MODE_MOTION:
            self._proc.reset_bg()
        self._refresh_status()

    def _on_rainbow(self, *_):
        self._rainbow = not self._rainbow
        self._btn_rainbow.text = f"RAINBOW: {'ON' if self._rainbow else 'OFF'}"
        self._btn_rainbow.background_color = (
            (0.2, 0.5, 0.9, 1) if self._rainbow else (0.1, 0.1, 0.1, 1)
        )
        self._refresh_status()

    def _on_reset(self, *_):
        self._proc.reset_bg()

    def _on_quit(self, *_):
        self._stop_event.set()
        self._running = False
        App.get_running_app().stop()

    # ------------------------------------------------------------------
    # Camera worker — runs in its own thread
    # ------------------------------------------------------------------
    def _camera_worker(self):
        # Camera index 0 = back camera on Android (usually)
        # Try index 1 for front camera
        self._cap = cv2.VideoCapture(0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        if not self._cap.isOpened():
            print("[overlay] ERROR: Could not open camera")
            return

        print(f"[overlay] Camera opened: "
              f"{int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"@ {int(self._cap.get(cv2.CAP_PROP_FPS))}fps")

        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            result = self._proc.process(frame, self._mode, self._rainbow)
            self._tbuf.put(result)

        self._cap.release()

    # ------------------------------------------------------------------
    # Render — called by Kivy clock on main thread
    # ------------------------------------------------------------------
    def _update_display(self, dt):
        frame, has_frame = self._tbuf.get_nowait()
        if not has_frame or frame is None:
            return

        # Convert BGR → RGB for Kivy texture
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Flip vertically (OpenCV origin is top-left, Kivy is bottom-left)
        rgb = cv2.flip(rgb, 0)

        h, w = rgb.shape[:2]
        texture = Texture.create(size=(w, h), colorfmt="rgb")
        texture.blit_buffer(rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        self._img_widget.texture = texture

    def cleanup(self):
        self._stop_event.set()
        if self._cap and self._cap.isOpened():
            self._cap.release()


# ---------------------------------------------------------------------------
# Kivy App
# ---------------------------------------------------------------------------
class CameraOverlayApp(App):
    def build(self):
        Window.clearcolor = (0, 0, 0, 1)
        self._widget = OverlayWidget()
        return self._widget

    def on_stop(self):
        self._widget.cleanup()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    CameraOverlayApp().run()


# ---------------------------------------------------------------------------
# buildozer.spec key settings (for Android build)
# ---------------------------------------------------------------------------
"""
BUILDOZER.SPEC SETTINGS — paste these into your buildozer.spec:

[app]
title = CameraOverlay
package.name = cameraoverlay
package.domain = org.example
source.dir = .
source.include_exts = py
version = 1.0

requirements = python3,kivy,numpy,opencv

android.permissions = CAMERA
android.api = 33
android.minapi = 26
android.ndk = 25b
android.archs = arm64-v8a

[buildozer]
log_level = 2

NOTES:
- OpenCV on Android via Buildozer: use the 'opencv' recipe from
  python-for-android. It does NOT include CUDA (Android uses OpenCL/Vulkan).
- Camera index 0 = back camera, 1 = front camera on most Samsung devices.
- For camera permission on Android 10+, also add:
    android.permissions = CAMERA,READ_EXTERNAL_STORAGE
- Test on desktop first with: python camera_overlay.py
"""
