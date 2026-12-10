"""Hardware UVC camera enumeration, 4K MJPG negotiation, and lock-free capture.

Architecture notes:
- Enumerates Windows DirectShow video input devices dynamically via pygrabber
  (with safe OpenCV backend fallback when pygrabber is unavailable).
- Negotiates MJPG FOURCC *before* requesting 3840x2160 @ 30fps so USB 3.0 UVC
  bandwidth is not saturated by uncompressed YUY2.
- Runs cv2.VideoCapture inside a dedicated QThread owning all OpenCV reads and
  UVC property writes (dispatched through a lock-free SimpleQueue) to avoid
  DirectShow IAMCameraControl cross-thread deadlocks.
- Publishes frames into a lock-free single-slot LatestFrameSlot backed by an
  atomic CPython collections.deque(maxlen=1) so UI rendering and background CV
  workers never block hardware capture.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from itertools import count
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

logger = logging.getLogger(__name__)

TARGET_WIDTH = 3840
TARGET_HEIGHT = 2160
TARGET_FPS = 30.0


def decode_fourcc(fourcc_int: int) -> str:
    """Decode an OpenCV integer FOURCC code into a 4-character string."""
    if fourcc_int <= 0:
        return "UNKNOWN"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    decoded = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)
    return decoded.strip() or "UNKNOWN"


@dataclass(frozen=True, slots=True)
class CameraDeviceInfo:
    """Descriptor for an enumerated USB UVC video input device."""

    index: int
    name: str
    backend: int
    backend_name: str


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Immutable container for a single captured BGR frame."""

    frame_id: int
    timestamp_ns: int
    frame_bgr: np.ndarray


@dataclass(slots=True)
class CameraCapabilities:
    """Negotiated stream geometry and probed UVC hardware control support."""

    device_index: int
    device_name: str
    backend_name: str
    negotiated_width: int
    negotiated_height: int
    negotiated_fps: float
    negotiated_fourcc: str
    supports_autofocus: bool = False
    supports_focus: bool = False
    focus_range: tuple[float, float] = (0.0, 255.0)
    autofocus_enabled: bool = True
    focus_value: float = 0.0
    supports_auto_exposure: bool = False
    supports_exposure: bool = False
    exposure_range: tuple[float, float] = (-13.0, -1.0)
    auto_exposure_enabled: bool = True
    exposure_value: float = -6.0
    auto_exposure_on_val: float = 1.0
    auto_exposure_off_val: float = 0.0


class LatestFrameSlot:
    """Lock-free latest-frame buffer using atomic CPython deque(maxlen=1).

    The capture thread appends new FramePackets without ever waiting on a lock
    held by the UI or CV preview threads. Consumers read the most recent frame
    non-destructively in O(1) time.
    """

    def __init__(self) -> None:
        self._slot: deque[FramePacket] = deque(maxlen=1)

    def publish(self, packet: FramePacket) -> None:
        """Overwrite the slot with the newest frame."""
        self._slot.append(packet)

    def get_latest(self) -> FramePacket | None:
        """Return the latest frame packet, or None if no frame is available."""
        try:
            return self._slot[-1]
        except IndexError:
            return None

    def clear(self) -> None:
        """Discard any buffered frame."""
        self._slot.clear()


def _enumerate_directshow_names() -> list[str]:
    """Query Windows DirectShow video input friendly names via pygrabber."""
    if sys.platform != "win32":
        return []

    com_initialized = False
    try:
        import comtypes

        comtypes.CoInitialize()
        com_initialized = True
    except Exception:
        pass

    try:
        from pygrabber.dshow_graph import FilterGraph

        graph = FilterGraph()
        devices = graph.get_input_devices()
        return [str(name) for name in devices]
    except Exception as exc:
        logger.debug("pygrabber DirectShow enumeration unavailable: %s", exc)
        return []
    finally:
        if com_initialized:
            try:
                import comtypes

                comtypes.CoUninitialize()
            except Exception:
                pass


def enumerate_uvc_devices(max_probe: int = 8) -> list[CameraDeviceInfo]:
    """Dynamically enumerate connected USB UVC cameras.

    On Windows 10/11, uses DirectShow FilterGraph enumeration first so device
    names match Windows Device Manager / UVC descriptors. Falls back to probing
    OpenCV capture indices if DirectShow metadata is unavailable.
    """
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    backend_name = "DirectShow" if sys.platform == "win32" else "Default"

    names = _enumerate_directshow_names()
    if names:
        return [
            CameraDeviceInfo(
                index=idx,
                name=f"{name} (#{idx})",
                backend=backend,
                backend_name=backend_name,
            )
            for idx, name in enumerate(names)
        ]

    # Fallback probe when pygrabber is absent or returns empty
    devices: list[CameraDeviceInfo] = []
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened():
                devices.append(
                    CameraDeviceInfo(
                        index=idx,
                        name=f"USB UVC Camera #{idx}",
                        backend=backend,
                        backend_name=backend_name,
                    )
                )
        finally:
            cap.release()
    return devices


class CameraCaptureThread(QThread):
    """Dedicated QThread owning cv2.VideoCapture reads and UVC property writes."""

    stream_opened = Signal(object)  # CameraCapabilities
    stream_error = Signal(str)
    stats_updated = Signal(float, int, int, str)  # fps, width, height, fourcc
    control_applied = Signal(str, object)

    def __init__(
        self,
        device: CameraDeviceInfo,
        latest_slot: LatestFrameSlot,
        target_width: int = TARGET_WIDTH,
        target_height: int = TARGET_HEIGHT,
        target_fps: float = TARGET_FPS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._device = device
        self._latest_slot = latest_slot
        self._target_width = target_width
        self._target_height = target_height
        self._target_fps = target_fps

        self._stop_event = threading.Event()
        self._command_queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._frame_counter = count(1)
        self._capabilities: CameraCapabilities | None = None

    def enqueue_control(self, control: str, value: Any) -> None:
        """Queue a UVC hardware property update to run on the capture thread."""
        self._command_queue.put((control, value))

    def request_stop(self) -> None:
        """Signal the capture loop to terminate cleanly."""
        self._stop_event.set()

    def _negotiate_4k_mjpg(self, cap: cv2.VideoCapture) -> tuple[int, int, float, str]:
        """Negotiate MJPG compression before requesting 3840x2160 @ 30fps."""
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # CRITICAL: Set MJPG FOURCC *before* frame dimensions so DirectShow / UVC
        # selects the compressed MJPEG stream descriptor instead of YUY2.
        mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._target_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._target_height))
        cap.set(cv2.CAP_PROP_FPS, float(self._target_fps))

        actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
        actual_fourcc = decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))
        return actual_w, actual_h, actual_fps, actual_fourcc

    def _open_capture_device(self) -> tuple[cv2.VideoCapture | None, str]:
        """Open the UVC device via DirectShow, falling back to MSMF only if open fails."""
        cap = cv2.VideoCapture(self._device.index, self._device.backend)
        used_backend = self._device.backend_name

        if not cap.isOpened():
            cap.release()
            if sys.platform == "win32" and self._device.backend == cv2.CAP_DSHOW:
                logger.warning(
                    "DirectShow failed to open camera %d; trying MSMF fallback.",
                    self._device.index,
                )
                cap = cv2.VideoCapture(self._device.index, cv2.CAP_MSMF)
                used_backend = "MediaFoundation"

        if not cap.isOpened():
            cap.release()
            return None, used_backend

        w, h, _, fourcc = self._negotiate_4k_mjpg(cap)
        logger.info(
            "Camera %d opened via %s: %dx%d FOURCC=%s",
            self._device.index,
            used_backend,
            w,
            h,
            fourcc,
        )
        return cap, used_backend

    def _probe_capabilities(
        self, cap: cv2.VideoCapture, backend_name: str
    ) -> CameraCapabilities:
        """Probe which UVC focus and exposure controls are supported by driver."""
        w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fourcc = decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))

        caps = CameraCapabilities(
            device_index=self._device.index,
            device_name=self._device.name,
            backend_name=backend_name,
            negotiated_width=w,
            negotiated_height=h,
            negotiated_fps=fps if fps > 0 else self._target_fps,
            negotiated_fourcc=fourcc,
        )

        # Probe Autofocus & Focus
        af_val = cap.get(cv2.CAP_PROP_AUTOFOCUS)
        if af_val >= 0:
            caps.supports_autofocus = True
            caps.autofocus_enabled = bool(round(af_val))

        focus_val = cap.get(cv2.CAP_PROP_FOCUS)
        if focus_val >= 0 or caps.supports_autofocus:
            caps.supports_focus = True
            caps.focus_value = max(0.0, float(focus_val)) if focus_val >= 0 else 0.0

        # Probe Auto-Exposure & Manual Exposure conventions
        # DirectShow typically reports 1.0 (Auto) / 0.0 (Manual); MSMF uses 0.75 / 0.25
        ae_val = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        exp_val = cap.get(cv2.CAP_PROP_EXPOSURE)

        if ae_val >= 0:
            caps.supports_auto_exposure = True
            if abs(ae_val - 0.75) < 0.05 or abs(ae_val - 0.25) < 0.05:
                caps.auto_exposure_on_val = 0.75
                caps.auto_exposure_off_val = 0.25
                caps.auto_exposure_enabled = ae_val > 0.5
            elif ae_val >= 2.0:
                caps.auto_exposure_on_val = 3.0
                caps.auto_exposure_off_val = 1.0
                caps.auto_exposure_enabled = ae_val >= 2.0
            else:
                caps.auto_exposure_on_val = 1.0
                caps.auto_exposure_off_val = 0.0
                caps.auto_exposure_enabled = bool(round(ae_val))

        # Windows DirectShow exposure values are negative log2(seconds), e.g. -13 .. -1
        if exp_val != -1.0 or caps.supports_auto_exposure:
            # Verify exposure property is actually readable/non-sentinel
            if -20.0 <= exp_val <= 10000.0:
                caps.supports_exposure = True
                caps.exposure_value = float(exp_val)
                if exp_val > 0:
                    # Some MSMF/UVC drivers report positive exposure steps
                    caps.exposure_range = (0.0, max(255.0, exp_val * 2.0))
                else:
                    caps.exposure_range = (-13.0, -1.0)

        self._capabilities = caps
        return caps

    def _apply_control(self, cap: cv2.VideoCapture, control: str, value: Any) -> None:
        """Apply a single UVC property change on the owning capture thread."""
        caps = self._capabilities
        if caps is None:
            return

        if control == "autofocus":
            enabled = bool(value)
            ok = cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if enabled else 0.0)
            if ok:
                caps.autofocus_enabled = enabled
            if not enabled and caps.supports_focus:
                cap.set(cv2.CAP_PROP_FOCUS, float(caps.focus_value))
            self.control_applied.emit("autofocus", caps.autofocus_enabled)

        elif control == "focus":
            val = float(value)
            if caps.autofocus_enabled and caps.supports_autofocus:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0.0)
                caps.autofocus_enabled = False
                self.control_applied.emit("autofocus", False)
            if cap.set(cv2.CAP_PROP_FOCUS, val):
                caps.focus_value = val
            self.control_applied.emit("focus", caps.focus_value)

        elif control == "auto_exposure":
            enabled = bool(value)
            target = caps.auto_exposure_on_val if enabled else caps.auto_exposure_off_val
            ok = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, target)
            if not ok:
                # Fallback across Windows DirectShow / MSMF flag conventions
                for on_v, off_v in ((1.0, 0.0), (0.75, 0.25), (3.0, 1.0)):
                    cand = on_v if enabled else off_v
                    if cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, cand):
                        caps.auto_exposure_on_val = on_v
                        caps.auto_exposure_off_val = off_v
                        ok = True
                        break
            if ok:
                caps.auto_exposure_enabled = enabled
            if not enabled and caps.supports_exposure:
                cap.set(cv2.CAP_PROP_EXPOSURE, float(caps.exposure_value))
            self.control_applied.emit("auto_exposure", caps.auto_exposure_enabled)

        elif control == "exposure":
            val = float(value)
            if caps.auto_exposure_enabled and caps.supports_auto_exposure:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, caps.auto_exposure_off_val)
                caps.auto_exposure_enabled = False
                self.control_applied.emit("auto_exposure", False)
            if cap.set(cv2.CAP_PROP_EXPOSURE, val):
                caps.exposure_value = val
            self.control_applied.emit("exposure", caps.exposure_value)

    def _drain_controls(self, cap: cv2.VideoCapture) -> None:
        """Apply all queued UVC hardware control updates."""
        while True:
            try:
                ctrl, val = self._command_queue.get_nowait()
            except queue.Empty:
                break
            try:
                self._apply_control(cap, ctrl, val)
            except Exception as exc:
                logger.warning("Failed applying UVC control %s=%r: %s", ctrl, val, exc)

    def run(self) -> None:
        """Execute the continuous hardware capture loop."""
        cap, backend_name = self._open_capture_device()
        if cap is None:
            self.stream_error.emit(
                f"Unable to open camera '{self._device.name}' (index {self._device.index})."
            )
            return

        try:
            caps = self._probe_capabilities(cap, backend_name)
            self.stream_opened.emit(caps)

            consecutive_failures = 0
            fps_frames = 0
            fps_window_start = time.monotonic()

            while not self._stop_event.is_set():
                self._drain_controls(cap)

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 30:
                        self.stream_error.emit(
                            f"Lost video signal from '{self._device.name}'."
                        )
                        break
                    self.msleep(10)
                    continue

                consecutive_failures = 0
                frame.setflags(write=False)
                packet = FramePacket(
                    frame_id=next(self._frame_counter),
                    timestamp_ns=time.monotonic_ns(),
                    frame_bgr=frame,
                )
                self._latest_slot.publish(packet)

                fps_frames += 1
                now = time.monotonic()
                elapsed = now - fps_window_start
                if elapsed >= 0.5:
                    measured_fps = fps_frames / elapsed
                    h, w = frame.shape[:2]
                    self.stats_updated.emit(
                        measured_fps, w, h, caps.negotiated_fourcc
                    )
                    fps_frames = 0
                    fps_window_start = now
        finally:
            self._latest_slot.clear()
            cap.release()


class CameraManager(QObject):
    """High-level coordinator for UVC camera selection, streaming, and controls."""

    stream_opened = Signal(object)  # CameraCapabilities
    stream_error = Signal(str)
    stats_updated = Signal(float, int, int, str)
    control_applied = Signal(str, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.latest_slot = LatestFrameSlot()
        self._thread: CameraCaptureThread | None = None
        self._current_device: CameraDeviceInfo | None = None

    @staticmethod
    def list_devices() -> list[CameraDeviceInfo]:
        """Enumerate currently connected USB UVC cameras."""
        return enumerate_uvc_devices()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    @property
    def current_device(self) -> CameraDeviceInfo | None:
        return self._current_device

    def start_camera(self, device: CameraDeviceInfo) -> None:
        """Stop any active camera thread and start capturing from `device`."""
        self.stop_camera()
        self._current_device = device

        thread = CameraCaptureThread(
            device=device,
            latest_slot=self.latest_slot,
            parent=self,
        )
        thread.stream_opened.connect(self.stream_opened)
        thread.stream_error.connect(self.stream_error)
        thread.stats_updated.connect(self.stats_updated)
        thread.control_applied.connect(self.control_applied)
        self._thread = thread
        thread.start()

    def stop_camera(self) -> None:
        """Stop the active capture thread cleanly and wait for hardware release."""
        if self._thread is not None:
            self._thread.request_stop()
            if not self._thread.wait(3000):
                logger.warning("Capture thread did not exit within 3000ms; terminating.")
                self._thread.terminate()
                self._thread.wait(1000)
            self._thread.deleteLater()
            self._thread = None
        self.latest_slot.clear()

    def set_autofocus(self, enabled: bool) -> None:
        if self._thread is not None:
            self._thread.enqueue_control("autofocus", enabled)

    def set_focus(self, value: float) -> None:
        if self._thread is not None:
            self._thread.enqueue_control("focus", value)

    def set_auto_exposure(self, enabled: bool) -> None:
        if self._thread is not None:
            self._thread.enqueue_control("auto_exposure", enabled)

    def set_exposure(self, value: float) -> None:
        if self._thread is not None:
            self._thread.enqueue_control("exposure", value)

    def grab_latest_frame(
        self, require_fresh: bool = False, timeout_ms: int = 800
    ) -> FramePacket | None:
        """Fetch the latest full-resolution BGR frame without blocking UI rendering."""
        current = self.latest_slot.get_latest()
        if not require_fresh or current is None:
            return current

        target_id = current.frame_id + 1
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while time.monotonic() < deadline:
            pkt = self.latest_slot.get_latest()
            if pkt is not None and pkt.frame_id >= target_id:
                return pkt
            time.sleep(0.005)
        return self.latest_slot.get_latest()
