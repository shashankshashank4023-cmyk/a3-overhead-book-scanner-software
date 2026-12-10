"""PySide6 / Qt 6 Operator Workstation GUI for A3 Register Digitization."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, QUrl, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QDesktopServices,
    QIcon,
    QImage,
    QKeySequence,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from camera_manager import CameraCapabilities, CameraDeviceInfo, CameraManager
from interactive_canvas import InteractiveDocumentCanvas
from pdf_builder import (
    PageOrientation,
    PdfExportResult,
    PhysicalPageSize,
    build_multipage_pdf,
)
from session_manager import SessionManager, SessionPage
from vision_processor import (
    CornerSmoother,
    EnhancementMode,
    ScanMode,
    detect_book_spine,
    detect_document_corners,
    enhance_document,
    split_spread,
    to_display_bgr,
    warp_document,
)

logger = logging.getLogger(__name__)


def bgr_to_qimage(frame_bgr: np.ndarray, max_width: int | None = None) -> QImage:
    """Convert a BGR NumPy array into an owned QImage without RGB channel swap."""
    h, w = frame_bgr.shape[:2]
    if max_width is not None and w > max_width:
        scale = float(max_width) / float(w)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        disp = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        disp = np.ascontiguousarray(frame_bgr)
        nw, nh = w, h

    qimg = QImage(
        disp.data,
        nw,
        nh,
        int(disp.strides[0]),
        QImage.Format.Format_BGR888,
    )
    return qimg.copy()


class PreviewPipelineWorker(QThread):
    """Background worker computing preview QImages and real-time A3/spine overlays."""

    preview_ready = Signal(object, int, int, object, bool, float, object, bool)

    def __init__(self, camera_manager: CameraManager, parent=None) -> None:
        super().__init__(parent)
        self._cam = camera_manager
        self._stop_event = threading.Event()
        self._paused = False
        self._scan_mode = ScanMode.SINGLE_A3
        self._enhancement_mode = EnhancementMode.ARCHIVAL_COLOR
        self._filter_preview = False
        self._smoother = CornerSmoother(alpha=0.38, max_jump_frac=0.10)
        self._last_frame_id = 0
        self._tick = 0
        self._last_split_ratio: float | None = None

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def set_scan_mode(self, mode: ScanMode) -> None:
        self._scan_mode = mode
        if mode == ScanMode.SINGLE_A3:
            self._last_split_ratio = None

    def set_enhancement_mode(self, mode: EnhancementMode) -> None:
        self._enhancement_mode = mode

    def set_filter_preview(self, enabled: bool) -> None:
        self._filter_preview = enabled

    def reset_smoother(self) -> None:
        self._smoother.reset()
        self._last_split_ratio = None

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        target_interval = 1.0 / 32.0
        while not self._stop_event.is_set():
            if self._paused:
                self.msleep(25)
                continue

            t0 = time.monotonic()
            packet = self._cam.latest_slot.get_latest()
            if packet is None or packet.frame_id == self._last_frame_id:
                self.msleep(6)
                continue

            self._last_frame_id = packet.frame_id
            frame = packet.frame_bgr
            orig_h, orig_w = frame.shape[:2]

            det = detect_document_corners(
                frame,
                scan_mode=self._scan_mode,
                preview_max_dim=768,
                refine_full_res=False,
            )
            smoothed = self._smoother.update(det.corners, det.detected, orig_w, orig_h)

            self._tick += 1
            if (
                self._scan_mode == ScanMode.OPEN_SPREAD
                and det.detected
                and (self._tick % 4 == 0 or self._last_split_ratio is None)
            ):
                w_p = 480
                h_p = max(160, int(round(w_p / max(det.aspect_ratio, 1.0))))
                warped_small = warp_document(frame, smoothed, output_size=(w_p, h_p))
                spine = detect_book_spine(warped_small)
                if spine.confidence >= 0.10 or self._last_split_ratio is None:
                    self._last_split_ratio = spine.split_ratio

            if self._filter_preview:
                pw = 960
                ph = max(240, int(round(pw / max(det.aspect_ratio, 1.0))))
                warped = warp_document(frame, smoothed, output_size=(pw, ph))
                enhanced = to_display_bgr(
                    enhance_document(warped, self._enhancement_mode)
                )
                qimg = bgr_to_qimage(enhanced, max_width=None)
                self.preview_ready.emit(
                    qimg,
                    enhanced.shape[1],
                    enhanced.shape[0],
                    smoothed,
                    det.detected,
                    det.confidence,
                    self._last_split_ratio,
                    True,
                )
            else:
                qimg = bgr_to_qimage(frame, max_width=1920)
                self.preview_ready.emit(
                    qimg,
                    orig_w,
                    orig_h,
                    smoothed,
                    det.detected,
                    det.confidence,
                    self._last_split_ratio,
                    False,
                )

            elapsed = time.monotonic() - t0
            sleep_s = target_interval - elapsed
            if sleep_s > 0.002:
                self.msleep(int(sleep_s * 1000.0))


class CaptureProcessingThread(QThread):
    """Background worker executing 4K warp, illumination flattening, split, and save."""

    capture_succeeded = Signal(list)  # list[SessionPage]
    capture_failed = Signal(str)

    def __init__(
        self,
        frame_bgr: np.ndarray,
        corners: np.ndarray,
        manual_corners: bool,
        scan_mode: ScanMode,
        enhancement_mode: EnhancementMode,
        split_ratio: float,
        manual_split: bool,
        gutter_trim_px: int,
        session_manager: SessionManager,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._frame_bgr = np.array(frame_bgr, copy=True)
        self._corners = np.array(corners, dtype=np.float32, copy=True)
        self._manual_corners = manual_corners
        self._scan_mode = scan_mode
        self._enhancement_mode = enhancement_mode
        self._split_ratio = split_ratio
        self._manual_split = manual_split
        self._gutter_trim_px = gutter_trim_px
        self._session = session_manager

    def run(self) -> None:
        try:
            active_corners = self._corners
            if not self._manual_corners:
                det = detect_document_corners(
                    self._frame_bgr,
                    scan_mode=self._scan_mode,
                    preview_max_dim=960,
                    refine_full_res=True,
                )
                if det.detected:
                    active_corners = det.corners

            warped = warp_document(self._frame_bgr, active_corners)

            if self._scan_mode == ScanMode.OPEN_SPREAD:
                ratio = self._split_ratio
                if not self._manual_split:
                    spine = detect_book_spine(warped)
                    if spine.confidence >= 0.08:
                        ratio = spine.split_ratio
                left_bgr, right_bgr = split_spread(
                    warped,
                    split_ratio=ratio,
                    gutter_trim_px=self._gutter_trim_px,
                )
                left_enh = enhance_document(left_bgr, self._enhancement_mode)
                right_enh = enhance_document(right_bgr, self._enhancement_mode)
                pages = self._session.add_capture_pages(
                    [(left_enh, "left"), (right_enh, "right")],
                    scan_mode=self._scan_mode,
                    enhancement_mode=self._enhancement_mode,
                )
            else:
                enhanced = enhance_document(warped, self._enhancement_mode)
                pages = self._session.add_capture_pages(
                    [(enhanced, "single")],
                    scan_mode=self._scan_mode,
                    enhancement_mode=self._enhancement_mode,
                )

            self.capture_succeeded.emit(pages)
        except Exception as exc:
            logger.exception("Capture processing failed")
            self.capture_failed.emit(str(exc))


class PdfExportThread(QThread):
    """Background worker generating the lossless 300 DPI multipage PDF."""

    progress = Signal(int, int)
    completed = Signal(object)  # PdfExportResult
    failed = Signal(str)

    def __init__(
        self,
        page_paths: list[Path],
        output_path: Path,
        page_size: PhysicalPageSize,
        orientation: PageOrientation = PageOrientation.AUTO,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._page_paths = page_paths
        self._output_path = output_path
        self._page_size = page_size
        self._orientation = orientation

    def run(self) -> None:
        try:
            result = build_multipage_pdf(
                page_sources=self._page_paths,
                output_pdf_path=self._output_path,
                page_size=self._page_size,
                orientation=self._orientation,
                progress_callback=lambda done, total: self.progress.emit(done, total),
            )
            self.completed.emit(result)
        except Exception as exc:
            logger.exception("PDF export failed")
            self.failed.emit(str(exc))


class PagePreviewDialog(QDialog):
    """Full-resolution scrollable inspector for a captured session page."""

    def __init__(self, page: SessionPage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            f"Page {page.seq_order} ({page.page_side.title()}) — "
            f"{page.width_px}x{page.height_px}px"
        )
        self.resize(980, 760)
        self.setStyleSheet("background-color: #111419; color: #E2E8F0;")

        layout = QVBoxLayout(self)
        info = QLabel(
            f"File: {page.file_path.name}  |  Resolution: {page.width_px} × {page.height_px} px  |  "
            f"Mode: {page.enhancement_mode.value}"
        )
        info.setStyleSheet("padding: 6px; color: #94A3B8;")
        layout.addWidget(info)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        img_label = QLabel()
        img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(str(page.file_path))
        if not pixmap.isNull():
            scaled = pixmap.scaled(
                920,
                680,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            img_label.setPixmap(scaled)
        else:
            img_label.setText("Unable to load page image.")
        scroll.setWidget(img_label)
        layout.addWidget(scroll)


class MainWindow(QMainWindow):
    """Main Windows 10/11 desktop workstation window for A3 register scanning."""

    def __init__(
        self,
        session_manager: SessionManager | None = None,
        auto_start_camera: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("A3 Physical Service Register Digitizer — 4K UVC Workstation")
        self.resize(1460, 920)
        self.setMinimumSize(1160, 740)

        self._session = session_manager or SessionManager()
        self._camera = CameraManager(self)
        self._preview_worker = PreviewPipelineWorker(self._camera, self)

        self._devices: list[CameraDeviceInfo] = []
        self._active_workers: set[QThread] = set()
        self._frozen_frame_bgr: np.ndarray | None = None
        self._frozen_raw_corners: np.ndarray | None = None
        self._last_live_corners: np.ndarray | None = None
        self._syncing_uvc_ui = False

        self._build_ui()
        self._apply_stylesheet()
        self._connect_signals()
        self._setup_shortcuts()

        # Recover any existing crash-safe session pages
        self._reload_filmstrip()

        # Enumerate connected USB UVC cameras on startup
        self._refresh_cameras(auto_start=auto_start_camera)

        self._preview_worker.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 8)
        root_layout.setSpacing(8)

        main_splitter = QSplitter(Qt.Orientation.Vertical)
        root_layout.addWidget(main_splitter, stretch=1)

        # Top workspace: Left/Center Canvas + Right Control Panel
        top_pane = QWidget()
        top_layout = QHBoxLayout(top_pane)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)

        # Left/Center preview & manual adjustment area
        canvas_container = QWidget()
        canvas_vbox = QVBoxLayout(canvas_container)
        canvas_vbox.setContentsMargins(0, 0, 0, 0)
        canvas_vbox.setSpacing(6)

        # Telemetry & Canvas Toolbar
        hud_bar = QFrame()
        hud_bar.setObjectName("HudBar")
        hud_layout = QHBoxLayout(hud_bar)
        hud_layout.setContentsMargins(10, 6, 10, 6)
        hud_layout.setSpacing(10)

        self._badge_live = QLabel("LIVE")
        self._badge_live.setObjectName("LiveBadge")
        self._badge_stream = QLabel("No Camera Connected")
        self._badge_stream.setObjectName("StreamBadge")
        self._badge_detect = QLabel("Detecting A3 Boundary...")
        self._badge_detect.setObjectName("DetectBadge")

        self._btn_freeze = QPushButton("Freeze && Adjust (F)")
        self._btn_freeze.setCheckable(True)
        self._btn_reset_corners = QPushButton("Reset Auto (R)")
        self._btn_fit_view = QPushButton("Fit View (0)")

        hud_layout.addWidget(self._badge_live)
        hud_layout.addWidget(self._badge_stream)
        hud_layout.addWidget(self._badge_detect)
        hud_layout.addStretch(1)
        hud_layout.addWidget(self._btn_freeze)
        hud_layout.addWidget(self._btn_reset_corners)
        hud_layout.addWidget(self._btn_fit_view)

        self._canvas = InteractiveDocumentCanvas()
        canvas_vbox.addWidget(hud_bar)
        canvas_vbox.addWidget(self._canvas, stretch=1)

        # Right Control Panel (scrollable vertically, no horizontal overflow)
        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFixedWidth(395)
        control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control_scroll.setFrameShape(QFrame.Shape.NoFrame)

        control_panel = QWidget()
        ctrl_vbox = QVBoxLayout(control_panel)
        ctrl_vbox.setContentsMargins(2, 0, 6, 0)
        ctrl_vbox.setSpacing(10)

        # 1. Camera & UVC Controls
        cam_group = QGroupBox("1. 4K USB UVC Camera")
        cam_form = QVBoxLayout(cam_group)
        cam_form.setSpacing(8)

        dev_row = QHBoxLayout()
        self._combo_camera = QComboBox()
        self._btn_refresh_cam = QPushButton("Refresh")
        self._btn_refresh_cam.setFixedWidth(74)
        dev_row.addWidget(self._combo_camera, stretch=1)
        dev_row.addWidget(self._btn_refresh_cam)
        cam_form.addLayout(dev_row)

        uvc_form = QFormLayout()
        uvc_form.setSpacing(6)

        self._chk_autofocus = QCheckBox("Auto Focus")
        self._chk_autofocus.setChecked(True)
        self._lbl_focus_val = QLabel("0")
        self._slider_focus = QSlider(Qt.Orientation.Horizontal)
        self._slider_focus.setRange(0, 255)
        focus_row = QHBoxLayout()
        focus_row.addWidget(self._slider_focus, stretch=1)
        focus_row.addWidget(self._lbl_focus_val)
        uvc_form.addRow(self._chk_autofocus)
        uvc_form.addRow("Manual Focus:", focus_row)

        self._chk_autoexp = QCheckBox("Auto Exposure")
        self._chk_autoexp.setChecked(True)
        self._lbl_exp_val = QLabel("-6")
        self._slider_exp = QSlider(Qt.Orientation.Horizontal)
        self._slider_exp.setRange(-13, -1)
        self._slider_exp.setValue(-6)
        exp_row = QHBoxLayout()
        exp_row.addWidget(self._slider_exp, stretch=1)
        exp_row.addWidget(self._lbl_exp_val)
        uvc_form.addRow(self._chk_autoexp)
        uvc_form.addRow("Manual Exposure:", exp_row)
        cam_form.addLayout(uvc_form)
        ctrl_vbox.addWidget(cam_group)

        # 2. Register Scan Mode
        mode_group = QGroupBox("2. Register Mode && Book Split")
        mode_vbox = QVBoxLayout(mode_group)
        mode_vbox.setSpacing(6)

        self._radio_single = QRadioButton("Single A3 Page Mode")
        self._radio_spread = QRadioButton("Open Two-Page Spread Mode")
        self._radio_single.setChecked(True)
        self._scan_mode_group = QButtonGroup(self)
        self._scan_mode_group.addButton(self._radio_single)
        self._scan_mode_group.addButton(self._radio_spread)
        mode_vbox.addWidget(self._radio_single)
        mode_vbox.addWidget(self._radio_spread)

        trim_row = QHBoxLayout()
        self._lbl_gutter_trim = QLabel("Gutter Shadow Trim (px):")
        self._spin_gutter_trim = QSpinBox()
        self._spin_gutter_trim.setRange(0, 120)
        self._spin_gutter_trim.setValue(16)
        self._spin_gutter_trim.setEnabled(False)
        trim_row.addWidget(self._lbl_gutter_trim)
        trim_row.addWidget(self._spin_gutter_trim)
        mode_vbox.addLayout(trim_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("PDF Sheet Scale (300 DPI):"))
        self._combo_page_size = QComboBox()
        self._combo_page_size.addItem("A3 (297 × 420 mm)", PhysicalPageSize.A3)
        self._combo_page_size.addItem("A4 (210 × 297 mm)", PhysicalPageSize.A4)
        size_row.addWidget(self._combo_page_size)
        mode_vbox.addLayout(size_row)
        ctrl_vbox.addWidget(mode_group)

        # 3. Enhancement Mode
        enh_group = QGroupBox("3. Illumination && Enhancement")
        enh_vbox = QVBoxLayout(enh_group)
        self._combo_enhancement = QComboBox()
        self._combo_enhancement.addItem(
            "Archival Color (LAB Flat-Field + Sharpen)", EnhancementMode.ARCHIVAL_COLOR
        )
        self._combo_enhancement.addItem(
            "Clean Grayscale (Normalized + Denoised)", EnhancementMode.CLEAN_GRAYSCALE
        )
        self._combo_enhancement.addItem(
            "High-Contrast B&W (Sauvola Adaptive)", EnhancementMode.HIGH_CONTRAST_BW
        )
        self._chk_filter_preview = QCheckBox("Live Filter Preview (P)")
        enh_vbox.addWidget(self._combo_enhancement)
        enh_vbox.addWidget(self._chk_filter_preview)
        ctrl_vbox.addWidget(enh_group)

        # 4. Capture & Export Actions
        act_group = QGroupBox("4. Capture && Session Actions")
        act_vbox = QVBoxLayout(act_group)
        act_vbox.setSpacing(8)

        self._btn_capture = QPushButton("Capture Page (Space)")
        self._btn_capture.setObjectName("PrimaryCaptureBtn")
        self._btn_capture.setMinimumHeight(46)

        row_edit = QHBoxLayout()
        self._btn_undo = QPushButton("Undo Capture (Ctrl+Z)")
        self._btn_remove = QPushButton("Remove Page (Del)")
        row_edit.addWidget(self._btn_undo)
        row_edit.addWidget(self._btn_remove)

        self._btn_export_pdf = QPushButton("Export Multipage PDF (Ctrl+E)")
        self._btn_export_pdf.setObjectName("ExportPdfBtn")
        self._btn_export_pdf.setMinimumHeight(40)

        self._export_progress = QProgressBar()
        self._export_progress.setVisible(False)
        self._export_progress.setTextVisible(True)

        act_vbox.addWidget(self._btn_capture)
        act_vbox.addLayout(row_edit)
        act_vbox.addWidget(self._btn_export_pdf)
        act_vbox.addWidget(self._export_progress)
        ctrl_vbox.addWidget(act_group)
        ctrl_vbox.addStretch(1)

        control_scroll.setWidget(control_panel)

        top_layout.addWidget(canvas_container, stretch=1)
        top_layout.addWidget(control_scroll)

        # Bottom Filmstrip Gallery
        film_group = QGroupBox("Captured Session Pages (Drag or Use Arrows to Reorder)")
        film_vbox = QVBoxLayout(film_group)
        film_vbox.setContentsMargins(8, 8, 8, 6)
        film_vbox.setSpacing(6)

        film_toolbar = QHBoxLayout()
        self._lbl_session_count = QLabel("0 pages in session")
        self._btn_move_left = QPushButton("◀ Move Left")
        self._btn_move_right = QPushButton("Move Right ▶")
        self._btn_inspect_page = QPushButton("Inspect Full-Res")
        self._btn_clear_session = QPushButton("Clear Session")

        film_toolbar.addWidget(self._lbl_session_count)
        film_toolbar.addStretch(1)
        film_toolbar.addWidget(self._btn_move_left)
        film_toolbar.addWidget(self._btn_move_right)
        film_toolbar.addWidget(self._btn_inspect_page)
        film_toolbar.addWidget(self._btn_clear_session)

        self._filmstrip = QListWidget()
        self._filmstrip.setViewMode(QListView.ViewMode.IconMode)
        self._filmstrip.setFlow(QListView.Flow.LeftToRight)
        self._filmstrip.setWrapping(False)
        self._filmstrip.setResizeMode(QListView.ResizeMode.Adjust)
        self._filmstrip.setMovement(QListView.Movement.Snap)
        self._filmstrip.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self._filmstrip.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._filmstrip.setIconSize(QSize(156, 114))
        self._filmstrip.setGridSize(QSize(176, 152))
        self._filmstrip.setMinimumHeight(175)
        self._filmstrip.setMaximumHeight(195)

        film_vbox.addLayout(film_toolbar)
        film_vbox.addWidget(self._filmstrip)

        main_splitter.addWidget(top_pane)
        main_splitter.addWidget(film_group)
        main_splitter.setStretchFactor(0, 4)
        main_splitter.setStretchFactor(1, 1)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready.")

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #161A20;
                color: #E2E8F0;
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #2A313D;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px 10px 10px 10px;
                font-weight: 600;
                color: #CBD5E1;
                background-color: #1C2129;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }
            QFrame#HudBar {
                background-color: #1C2129;
                border: 1px solid #2A313D;
                border-radius: 8px;
            }
            QLabel#LiveBadge {
                background-color: #059669;
                color: #FFFFFF;
                font-weight: 700;
                padding: 3px 10px;
                border-radius: 5px;
            }
            QLabel#StreamBadge, QLabel#DetectBadge {
                background-color: #262D38;
                color: #CBD5E1;
                padding: 3px 10px;
                border-radius: 5px;
            }
            QPushButton {
                background-color: #27303F;
                border: 1px solid #384457;
                border-radius: 6px;
                padding: 6px 12px;
                color: #F1F5F9;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #323D50;
                border-color: #4C5D77;
            }
            QPushButton:pressed {
                background-color: #1E2530;
            }
            QPushButton:checked {
                background-color: #D97706;
                border-color: #F59E0B;
                color: #FFFFFF;
            }
            QPushButton:disabled {
                background-color: #1C2129;
                color: #64748B;
                border-color: #262D38;
            }
            QPushButton#PrimaryCaptureBtn {
                background-color: #0284C7;
                border-color: #0EA5E9;
                font-size: 14px;
                font-weight: 700;
                color: #FFFFFF;
            }
            QPushButton#PrimaryCaptureBtn:hover {
                background-color: #0369A1;
            }
            QPushButton#ExportPdfBtn {
                background-color: #16A34A;
                border-color: #22C55E;
                font-size: 13px;
                font-weight: 700;
                color: #FFFFFF;
            }
            QPushButton#ExportPdfBtn:hover {
                background-color: #15803D;
            }
            QComboBox, QSpinBox {
                background-color: #111419;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 5px 8px;
                color: #F8FAFC;
            }
            QListWidget {
                background-color: #111419;
                border: 1px solid #2A313D;
                border-radius: 6px;
                padding: 6px;
            }
            QListWidget::item {
                background-color: #1E242E;
                border: 1px solid #2D3748;
                border-radius: 6px;
                padding: 4px;
                margin: 2px;
                color: #E2E8F0;
            }
            QListWidget::item:selected {
                border: 2px solid #0EA5E9;
                background-color: #1E3A5F;
            }
            """
        )

    def _connect_signals(self) -> None:
        # Camera manager
        self._camera.stream_opened.connect(self._on_stream_opened)
        self._camera.stream_error.connect(self._on_stream_error)
        self._camera.stats_updated.connect(self._on_stats_updated)
        self._camera.control_applied.connect(self._on_control_applied)

        # Preview worker
        self._preview_worker.preview_ready.connect(self._on_preview_ready)

        # Camera UI controls
        self._btn_refresh_cam.clicked.connect(lambda: self._refresh_cameras(auto_start=True))
        self._combo_camera.currentIndexChanged.connect(self._on_camera_selected)
        self._chk_autofocus.toggled.connect(self._on_autofocus_toggled)
        self._slider_focus.valueChanged.connect(self._on_focus_slider_changed)
        self._chk_autoexp.toggled.connect(self._on_autoexp_toggled)
        self._slider_exp.valueChanged.connect(self._on_exp_slider_changed)

        # Canvas & Mode controls
        self._btn_freeze.toggled.connect(self._on_freeze_toggled)
        self._btn_reset_corners.clicked.connect(self._on_reset_corners)
        self._btn_fit_view.clicked.connect(self._canvas.fit_to_view)
        self._canvas.manualOverrideChanged.connect(self._on_manual_override_changed)

        self._radio_single.toggled.connect(self._on_scan_mode_changed)
        self._radio_spread.toggled.connect(self._on_scan_mode_changed)
        self._spin_gutter_trim.valueChanged.connect(self._canvas.set_gutter_trim_px)
        self._combo_enhancement.currentIndexChanged.connect(self._on_enhancement_changed)
        self._chk_filter_preview.toggled.connect(self._on_filter_preview_toggled)

        # Capture & Session actions
        self._btn_capture.clicked.connect(self._on_capture_clicked)
        self._btn_undo.clicked.connect(self._on_undo_clicked)
        self._btn_remove.clicked.connect(self._on_remove_selected_clicked)
        self._btn_export_pdf.clicked.connect(self._on_export_pdf_clicked)

        # Filmstrip
        self._filmstrip.model().rowsMoved.connect(self._on_filmstrip_rows_moved)
        self._filmstrip.itemDoubleClicked.connect(lambda _: self._on_inspect_page())
        self._btn_move_left.clicked.connect(lambda: self._move_selected_page(-1))
        self._btn_move_right.clicked.connect(lambda: self._move_selected_page(1))
        self._btn_inspect_page.clicked.connect(self._on_inspect_page)
        self._btn_clear_session.clicked.connect(self._on_clear_session)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._on_capture_clicked)
        QShortcut(QKeySequence("F"), self, lambda: self._btn_freeze.toggle())
        QShortcut(QKeySequence("P"), self, lambda: self._chk_filter_preview.toggle())
        QShortcut(QKeySequence("R"), self, self._on_reset_corners)
        QShortcut(QKeySequence("0"), self, self._canvas.fit_to_view)
        QShortcut(QKeySequence("Ctrl+Z"), self, self._on_undo_clicked)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, self._on_remove_selected_clicked)
        QShortcut(QKeySequence("Ctrl+E"), self, self._on_export_pdf_clicked)

    # ------------------------------------------------------------------
    # Camera lifecycle & UVC controls
    # ------------------------------------------------------------------
    def _refresh_cameras(self, auto_start: bool = False) -> None:
        prev_idx = self._combo_camera.currentData()
        self._combo_camera.blockSignals(True)
        self._combo_camera.clear()
        self._devices = self._camera.list_devices()
        for dev in self._devices:
            self._combo_camera.addItem(dev.name, dev.index)
        self._combo_camera.blockSignals(False)

        if not self._devices:
            self._badge_stream.setText("No USB UVC Camera Detected")
            self._camera.stop_camera()
            self._canvas.clear_frame()
            self._set_uvc_controls_enabled(False, False, False, False)
            self._status_bar.showMessage(
                "No USB UVC cameras found. Connect a 4K webcam and click Refresh."
            )
            return

        target_combo_idx = 0
        if prev_idx is not None:
            found = self._combo_camera.findData(prev_idx)
            if found >= 0:
                target_combo_idx = found
        self._combo_camera.blockSignals(True)
        self._combo_camera.setCurrentIndex(target_combo_idx)
        self._combo_camera.blockSignals(False)
        if auto_start:
            self._start_selected_camera()

    def _on_camera_selected(self, combo_idx: int) -> None:
        if combo_idx >= 0:
            self._start_selected_camera()

    def _start_selected_camera(self) -> None:
        dev_idx = self._combo_camera.currentData()
        if dev_idx is None:
            return
        match = next((d for d in self._devices if d.index == dev_idx), None)
        if match is None:
            return

        if self._btn_freeze.isChecked():
            self._btn_freeze.setChecked(False)
        self._preview_worker.reset_smoother()
        self._canvas.reset_manual_override()
        self._badge_stream.setText(f"Opening {match.name}...")
        self._camera.start_camera(match)

    def _set_uvc_controls_enabled(
        self,
        af_supported: bool,
        focus_supported: bool,
        ae_supported: bool,
        exp_supported: bool,
    ) -> None:
        self._chk_autofocus.setEnabled(af_supported)
        self._slider_focus.setEnabled(focus_supported)
        self._chk_autoexp.setEnabled(ae_supported)
        self._slider_exp.setEnabled(exp_supported)

    def _on_stream_opened(self, caps: CameraCapabilities) -> None:
        self._syncing_uvc_ui = True
        try:
            self._set_uvc_controls_enabled(
                caps.supports_autofocus,
                caps.supports_focus,
                caps.supports_auto_exposure,
                caps.supports_exposure,
            )
            self._chk_autofocus.setChecked(caps.autofocus_enabled)
            f_min, f_max = int(caps.focus_range[0]), int(caps.focus_range[1])
            self._slider_focus.setRange(f_min, f_max)
            self._slider_focus.setValue(int(round(caps.focus_value)))
            self._lbl_focus_val.setText(str(int(round(caps.focus_value))))

            self._chk_autoexp.setChecked(caps.auto_exposure_enabled)
            e_min, e_max = int(caps.exposure_range[0]), int(caps.exposure_range[1])
            self._slider_exp.setRange(e_min, e_max)
            self._slider_exp.setValue(int(round(caps.exposure_value)))
            self._lbl_exp_val.setText(str(int(round(caps.exposure_value))))

            self._badge_stream.setText(
                f"{caps.negotiated_width}×{caps.negotiated_height} "
                f"{caps.negotiated_fourcc} ({caps.backend_name})"
            )
            self._status_bar.showMessage(
                f"Streaming {caps.device_name} at "
                f"{caps.negotiated_width}×{caps.negotiated_height} {caps.negotiated_fourcc}."
            )
        finally:
            self._syncing_uvc_ui = False

    def _on_stream_error(self, message: str) -> None:
        self._badge_stream.setText("Stream Error")
        self._status_bar.showMessage(message)
        QMessageBox.warning(self, "Camera Stream Warning", message)

    def _on_stats_updated(
        self, fps: float, width: int, height: int, fourcc: str
    ) -> None:
        self._badge_stream.setText(f"{width}×{height} {fourcc} | {fps:.1f} FPS")

    def _on_control_applied(self, control: str, value: object) -> None:
        self._syncing_uvc_ui = True
        try:
            if control == "autofocus":
                self._chk_autofocus.setChecked(bool(value))
            elif control == "focus":
                iv = int(round(float(value)))
                self._slider_focus.setValue(iv)
                self._lbl_focus_val.setText(str(iv))
            elif control == "auto_exposure":
                self._chk_autoexp.setChecked(bool(value))
            elif control == "exposure":
                iv = int(round(float(value)))
                self._slider_exp.setValue(iv)
                self._lbl_exp_val.setText(str(iv))
        finally:
            self._syncing_uvc_ui = False

    def _on_autofocus_toggled(self, checked: bool) -> None:
        if not self._syncing_uvc_ui:
            self._camera.set_autofocus(checked)

    def _on_focus_slider_changed(self, val: int) -> None:
        self._lbl_focus_val.setText(str(val))
        if not self._syncing_uvc_ui:
            self._camera.set_focus(float(val))

    def _on_autoexp_toggled(self, checked: bool) -> None:
        if not self._syncing_uvc_ui:
            self._camera.set_auto_exposure(checked)

    def _on_exp_slider_changed(self, val: int) -> None:
        self._lbl_exp_val.setText(str(val))
        if not self._syncing_uvc_ui:
            self._camera.set_exposure(float(val))

    # ------------------------------------------------------------------
    # Live Preview, Freeze, & Manual Corner/Split Controls
    # ------------------------------------------------------------------
    def _on_preview_ready(
        self,
        qimg: QImage,
        orig_w: int,
        orig_h: int,
        corners: np.ndarray,
        detected: bool,
        confidence: float,
        auto_split_ratio: object,
        is_filtered: bool,
    ) -> None:
        if self._frozen_frame_bgr is not None:
            return

        split_val = float(auto_split_ratio) if auto_split_ratio is not None else None
        if not self._canvas.manual_corners_active:
            self._last_live_corners = np.array(corners, dtype=np.float32, copy=True)

        if is_filtered:
            full_rect_corners = np.array(
                [[0, 0], [orig_w - 1, 0], [orig_w - 1, orig_h - 1], [0, orig_h - 1]],
                dtype=np.float32,
            )
            self._canvas.update_frame(
                qimage=qimg,
                scene_width=orig_w,
                scene_height=orig_h,
                corners=full_rect_corners,
                detected=True,
                auto_split_ratio=split_val,
            )
            self._canvas.set_quad_overlay_visible(False)
            self._badge_detect.setText(
                f"Filter Preview: {self._current_enhancement_mode().value}"
            )
            return

        self._canvas.update_frame(
            qimage=qimg,
            scene_width=orig_w,
            scene_height=orig_h,
            corners=corners,
            detected=detected,
            auto_split_ratio=split_val,
        )
        self._canvas.set_quad_overlay_visible(True)

        if self._canvas.manual_corners_active:
            self._badge_detect.setText("Manual Corners Locked")
        elif detected:
            self._badge_detect.setText(f"A3 Locked ({int(round(confidence * 100))}%)")
        else:
            self._badge_detect.setText("Searching for A3 Register...")

    def _on_enhancement_changed(self) -> None:
        mode = self._current_enhancement_mode()
        self._preview_worker.set_enhancement_mode(mode)
        if self._frozen_frame_bgr is not None and self._chk_filter_preview.isChecked():
            self._render_frozen_view()

    def _on_filter_preview_toggled(self, enabled: bool) -> None:
        self._preview_worker.set_filter_preview(enabled)
        if self._frozen_frame_bgr is not None:
            self._render_frozen_view()
        elif not enabled:
            self._canvas.set_quad_overlay_visible(True)

    def _render_frozen_view(self) -> None:
        if self._frozen_frame_bgr is None:
            return
        fh, fw = self._frozen_frame_bgr.shape[:2]
        if self._chk_filter_preview.isChecked():
            corners = (
                self._frozen_raw_corners
                if self._frozen_raw_corners is not None
                else detect_document_corners(
                    self._frozen_frame_bgr,
                    scan_mode=self._current_scan_mode(),
                    preview_max_dim=960,
                    refine_full_res=True,
                ).corners
            )
            warped = warp_document(self._frozen_frame_bgr, corners)
            enhanced = to_display_bgr(
                enhance_document(warped, self._current_enhancement_mode())
            )
            ew, eh = enhanced.shape[1], enhanced.shape[0]
            qimg = bgr_to_qimage(enhanced, max_width=1920)
            full_rect = np.array(
                [[0, 0], [ew - 1, 0], [ew - 1, eh - 1], [0, eh - 1]],
                dtype=np.float32,
            )
            self._canvas.update_frame(
                qimage=qimg,
                scene_width=ew,
                scene_height=eh,
                corners=full_rect,
                detected=True,
                auto_split_ratio=None,
            )
            self._canvas.set_quad_overlay_visible(False)
        else:
            det = detect_document_corners(
                self._frozen_frame_bgr,
                scan_mode=self._current_scan_mode(),
                preview_max_dim=960,
                refine_full_res=True,
            )
            full_qimg = bgr_to_qimage(self._frozen_frame_bgr, max_width=None)
            active_corners = (
                self._canvas.corners
                if self._canvas.manual_corners_active
                else det.corners
            )
            self._canvas.update_frame(
                qimage=full_qimg,
                scene_width=fw,
                scene_height=fh,
                corners=active_corners,
                detected=det.detected,
                auto_split_ratio=None,
            )
            self._canvas.set_quad_overlay_visible(True)

    def _on_freeze_toggled(self, frozen: bool) -> None:
        if frozen:
            packet = self._camera.grab_latest_frame(require_fresh=False)
            if packet is None:
                self._btn_freeze.setChecked(False)
                self._status_bar.showMessage("No camera frame available to freeze.")
                return

            self._frozen_frame_bgr = np.array(packet.frame_bgr, copy=True)
            self._preview_worker.set_paused(True)

            fh, fw = self._frozen_frame_bgr.shape[:2]
            det = detect_document_corners(
                self._frozen_frame_bgr,
                scan_mode=self._current_scan_mode(),
                preview_max_dim=960,
                refine_full_res=True,
            )
            if self._canvas.manual_corners_active and not self._chk_filter_preview.isChecked():
                self._frozen_raw_corners = self._canvas.corners
            elif self._canvas.manual_corners_active and self._last_live_corners is not None:
                self._frozen_raw_corners = self._last_live_corners.copy()
            else:
                self._frozen_raw_corners = det.corners.copy()

            self._render_frozen_view()

            self._badge_live.setText("FROZEN ADJUST")
            self._badge_live.setStyleSheet(
                "background-color: #D97706; color: #FFFFFF; font-weight: 700; "
                "padding: 3px 10px; border-radius: 5px;"
            )
            self._btn_capture.setText("Save Adjusted Page (Space)")
            self._status_bar.showMessage(
                "Frame frozen at full 4K resolution. Drag corners or book split line, then press Space."
            )
        else:
            self._frozen_frame_bgr = None
            self._frozen_raw_corners = None
            self._preview_worker.set_paused(False)
            self._badge_live.setText("LIVE")
            self._badge_live.setStyleSheet("")
            self._btn_capture.setText("Capture Page (Space)")
            self._status_bar.showMessage("Resumed live 30 FPS preview.")

    def _on_reset_corners(self) -> None:
        self._canvas.reset_manual_override()
        self._preview_worker.reset_smoother()
        if self._frozen_frame_bgr is not None:
            fh, fw = self._frozen_frame_bgr.shape[:2]
            det = detect_document_corners(
                self._frozen_frame_bgr,
                scan_mode=self._current_scan_mode(),
                preview_max_dim=960,
                refine_full_res=True,
            )
            self._canvas.set_corners(det.corners, det.detected, from_user=False)
        self._status_bar.showMessage("Reset to automatic A3 boundary & spine detection.")

    def _on_manual_override_changed(self, is_manual: bool) -> None:
        if is_manual:
            self._badge_detect.setText("Manual Corners Locked")

    def _current_scan_mode(self) -> ScanMode:
        return (
            ScanMode.OPEN_SPREAD
            if self._radio_spread.isChecked()
            else ScanMode.SINGLE_A3
        )

    def _current_enhancement_mode(self) -> EnhancementMode:
        data = self._combo_enhancement.currentData()
        return data if isinstance(data, EnhancementMode) else EnhancementMode.ARCHIVAL_COLOR

    def _on_scan_mode_changed(self) -> None:
        mode = self._current_scan_mode()
        is_spread = mode == ScanMode.OPEN_SPREAD
        self._spin_gutter_trim.setEnabled(is_spread)
        self._canvas.set_scan_mode(mode)
        self._preview_worker.set_scan_mode(mode)

    # ------------------------------------------------------------------
    # Capture, Session Management, & PDF Export
    # ------------------------------------------------------------------
    def _on_capture_clicked(self) -> None:
        if self._frozen_frame_bgr is not None:
            frame_bgr = self._frozen_frame_bgr
        else:
            packet = self._camera.grab_latest_frame(require_fresh=False)
            if packet is None:
                self._status_bar.showMessage("Cannot capture: no live frame available.")
                return
            frame_bgr = packet.frame_bgr

        if self._chk_filter_preview.isChecked():
            corners = (
                self._frozen_raw_corners
                if self._frozen_raw_corners is not None
                else (
                    self._last_live_corners
                    if self._last_live_corners is not None
                    else self._canvas.corners
                )
            )
            manual_corners = self._frozen_raw_corners is not None and self._canvas.manual_corners_active
        else:
            corners = self._canvas.corners
            manual_corners = self._canvas.manual_corners_active
        split_ratio = self._canvas.split_ratio
        manual_split = self._canvas.manual_split_active
        scan_mode = self._current_scan_mode()
        enh_mode = self._current_enhancement_mode()
        trim_px = int(self._spin_gutter_trim.value())

        # Unfreeze immediately so operator sees live feed again while processing runs
        if self._btn_freeze.isChecked():
            self._btn_freeze.setChecked(False)

        self._status_bar.showMessage("Processing 4K scan in background...")
        worker = CaptureProcessingThread(
            frame_bgr=frame_bgr,
            corners=corners,
            manual_corners=manual_corners,
            scan_mode=scan_mode,
            enhancement_mode=enh_mode,
            split_ratio=split_ratio,
            manual_split=manual_split,
            gutter_trim_px=trim_px,
            session_manager=self._session,
            parent=self,
        )
        self._active_workers.add(worker)
        worker.capture_succeeded.connect(self._on_capture_succeeded)
        worker.capture_failed.connect(self._on_capture_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()

    def _cleanup_worker(self, worker: QThread) -> None:
        self._active_workers.discard(worker)
        worker.deleteLater()

    def _on_capture_succeeded(self, pages: list[SessionPage]) -> None:
        self._reload_filmstrip()
        if self._filmstrip.count() > 0:
            last_item = self._filmstrip.item(self._filmstrip.count() - 1)
            self._filmstrip.setCurrentItem(last_item)
            self._filmstrip.scrollToItem(last_item)
        added_desc = ", ".join(f"Page {p.seq_order} ({p.page_side})" for p in pages)
        self._status_bar.showMessage(f"Saved {added_desc}.")

    def _on_capture_failed(self, err: str) -> None:
        self._status_bar.showMessage(f"Capture failed: {err}")
        QMessageBox.critical(self, "Capture Processing Error", err)

    def _reload_filmstrip(self) -> None:
        pages = self._session.list_pages()
        self._filmstrip.blockSignals(True)
        self._filmstrip.clear()
        for p in pages:
            side_tag = (
                "L" if p.page_side == "left" else ("R" if p.page_side == "right" else "A3")
            )
            label = f"Page {p.seq_order} [{side_tag}]"
            item = QListWidgetItem(QIcon(str(p.thumb_path)), label)
            item.setData(Qt.ItemDataRole.UserRole, p.page_id)
            item.setToolTip(
                f"Page {p.seq_order} ({p.page_side}) — {p.width_px}×{p.height_px} px\n"
                f"Filter: {p.enhancement_mode.value}"
            )
            self._filmstrip.addItem(item)
        self._filmstrip.blockSignals(False)

        n = len(pages)
        self._lbl_session_count.setText(
            f"{n} page{'s' if n != 1 else ''} in session"
        )
        has_pages = n > 0
        self._btn_export_pdf.setEnabled(has_pages)
        self._btn_undo.setEnabled(has_pages)
        self._btn_remove.setEnabled(has_pages)
        self._btn_clear_session.setEnabled(has_pages)

    def _selected_page_id(self) -> str | None:
        item = self._filmstrip.currentItem()
        if item is None:
            return None
        val = item.data(Qt.ItemDataRole.UserRole)
        return str(val) if val is not None else None

    def _on_filmstrip_rows_moved(self, *args) -> None:
        _ = args
        ordered_ids: list[str] = []
        for idx in range(self._filmstrip.count()):
            pid = self._filmstrip.item(idx).data(Qt.ItemDataRole.UserRole)
            if pid is not None:
                ordered_ids.append(str(pid))
        self._session.reorder_pages(ordered_ids)
        self._reload_filmstrip()
        self._status_bar.showMessage("Updated page sequence order.")

    def _move_selected_page(self, delta: int) -> None:
        pid = self._selected_page_id()
        if pid is None:
            return
        if self._session.move_page(pid, delta):
            self._reload_filmstrip()
            for idx in range(self._filmstrip.count()):
                if self._filmstrip.item(idx).data(Qt.ItemDataRole.UserRole) == pid:
                    self._filmstrip.setCurrentRow(idx)
                    break

    def _on_undo_clicked(self) -> None:
        removed = self._session.undo_last_capture()
        if removed:
            self._reload_filmstrip()
            self._status_bar.showMessage(
                f"Undid last capture ({len(removed)} page(s) removed)."
            )
        else:
            self._status_bar.showMessage("Nothing to undo.")

    def _on_remove_selected_clicked(self) -> None:
        pid = self._selected_page_id()
        if pid is None:
            self._status_bar.showMessage("Select a page in the filmstrip to remove.")
            return
        if self._session.remove_page(pid):
            self._reload_filmstrip()
            self._status_bar.showMessage("Removed selected page.")

    def _on_inspect_page(self) -> None:
        pid = self._selected_page_id()
        if pid is None:
            return
        page = next((p for p in self._session.list_pages() if p.page_id == pid), None)
        if page is None:
            return
        dlg = PagePreviewDialog(page, self)
        dlg.exec()

    def _on_clear_session(self) -> None:
        reply = QMessageBox.question(
            self,
            "Clear Active Session",
            "Remove all captured pages from the current session?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._session.clear_session()
            self._reload_filmstrip()
            self._status_bar.showMessage("Session cleared.")

    def _on_export_pdf_clicked(self) -> None:
        pages = self._session.list_pages()
        if not pages:
            QMessageBox.information(
                self, "No Pages", "Capture at least one register page before exporting."
            )
            return

        default_dir = str(Path.home() / "Documents")
        default_name = f"Register_Scan_{time.strftime('%Y%m%d_%H%M%S')}.pdf"
        selected_file, _ = QFileDialog.getSaveFileName(
            self,
            "Export Lossless Multipage PDF",
            str(Path(default_dir) / default_name),
            "PDF Documents (*.pdf)",
        )
        if not selected_file:
            return

        out_path = Path(selected_file)
        if out_path.suffix.lower() != ".pdf":
            out_path = out_path.with_suffix(".pdf")

        page_size: PhysicalPageSize = self._combo_page_size.currentData()
        self._btn_export_pdf.setEnabled(False)
        self._export_progress.setRange(0, len(pages))
        self._export_progress.setValue(0)
        self._export_progress.setVisible(True)
        self._status_bar.showMessage(f"Exporting {len(pages)} pages to PDF...")

        worker = PdfExportThread(
            page_paths=[p.file_path for p in pages],
            output_path=out_path,
            page_size=page_size,
            orientation=PageOrientation.AUTO,
            parent=self,
        )
        self._active_workers.add(worker)
        worker.progress.connect(self._on_export_progress)
        worker.completed.connect(self._on_export_completed)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()

    def _on_export_progress(self, done: int, total: int) -> None:
        self._export_progress.setRange(0, total)
        self._export_progress.setValue(done)

    def _on_export_completed(self, result: PdfExportResult) -> None:
        self._export_progress.setVisible(False)
        self._btn_export_pdf.setEnabled(True)
        size_mb = result.file_size_bytes / (1024.0 * 1024.0)
        msg = (
            f"Exported {result.page_count} page(s) at 1:1 {result.page_size.value} "
            f"({result.dpi} DPI lossless).\n\n"
            f"Output: {result.output_path}\nSize: {size_mb:.2f} MB"
        )
        self._status_bar.showMessage(f"PDF exported: {result.output_path}")

        box = QMessageBox(self)
        box.setWindowTitle("PDF Export Complete")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(msg)
        open_btn = box.addButton("Open Containing Folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() == open_btn:
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(result.output_path.parent))
            )

    def _on_export_failed(self, err: str) -> None:
        self._export_progress.setVisible(False)
        self._btn_export_pdf.setEnabled(True)
        self._status_bar.showMessage(f"PDF export failed: {err}")
        QMessageBox.critical(self, "PDF Export Error", err)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._preview_worker.request_stop()
        self._preview_worker.wait(2000)
        self._camera.stop_camera()
        for w in list(self._active_workers):
            w.wait(4000)
        self._session.close()
        super().closeEvent(event)
