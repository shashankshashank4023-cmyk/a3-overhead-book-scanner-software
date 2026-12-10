"""Automated pytest verification suite for the A3 Physical Register Digitizer."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from camera_manager import FramePacket, LatestFrameSlot, decode_fourcc
from pdf_builder import (
    PageOrientation,
    PhysicalPageSize,
    build_multipage_pdf,
    mm_to_pt,
)
from session_manager import SessionManager
from vision_processor import (
    EnhancementMode,
    ScanMode,
    detect_book_spine,
    detect_document_corners,
    enhance_document,
    normalize_illumination,
    order_quad_points,
    split_spread,
    warp_document,
)


def _create_synthetic_a3_scene(
    canvas_w: int = 1920,
    canvas_h: int = 1080,
    desk_bgr: tuple[int, int, int] = (55, 72, 92),
    paper_bgr: tuple[int, int, int] = (238, 240, 242),
    angle_deg: float = 5.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a synthetic overhead A3 register with ruled lines & desk clutter."""
    scene = np.full((canvas_h, canvas_w, 3), desk_bgr, dtype=np.uint8)

    # Subtle desk texture noise
    rng = np.random.default_rng(42)
    noise = rng.integers(-6, 7, size=(canvas_h, canvas_w, 3), dtype=np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Desk clutter outside the register (pen, ruler, coaster)
    cv2.rectangle(scene, (40, 90), (145, 760), (140, 145, 150), -1)
    cv2.circle(scene, (1760, 210), 75, (110, 85, 70), -1)
    cv2.line(scene, (1690, 620), (1850, 910), (30, 30, 180), 14)

    # Create A3 landscape sheet (aspect ratio 1.414)
    doc_w, doc_h = 1160, 820
    sheet = np.full((doc_h, doc_w, 3), paper_bgr, dtype=np.uint8)

    # Draw dense internal ledger rulings & handwritten strokes
    for y in range(70, doc_h - 40, 38):
        cv2.line(sheet, (35, y), (doc_w - 35, y), (110, 120, 130), 2)
    for x in (130, 380, 660, 920):
        cv2.line(sheet, (x, 55), (x, doc_h - 40), (90, 100, 110), 2)
    cv2.putText(
        sheet,
        "SERVICE REGISTER A3 - FOLIO 104",
        (240, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (30, 35, 45),
        2,
    )
    # Corner calibration crosses inside margin
    for cx, cy in ((30, 30), (doc_w - 30, 30), (doc_w - 30, doc_h - 30), (30, doc_h - 30)):
        cv2.circle(sheet, (cx, cy), 8, (180, 40, 40), -1)

    # Perspective / rotation placement onto overhead desk
    src = np.array(
        [[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]],
        dtype=np.float32,
    )
    center = np.array([canvas_w * 0.50, canvas_h * 0.51], dtype=np.float32)
    rad = np.radians(angle_deg)
    rot = np.array(
        [[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]],
        dtype=np.float32,
    )
    half_pts = np.array(
        [
            [-doc_w * 0.50, -doc_h * 0.48],
            [doc_w * 0.49, -doc_h * 0.50],
            [doc_w * 0.51, doc_h * 0.49],
            [-doc_w * 0.48, doc_h * 0.50],
        ],
        dtype=np.float32,
    )
    gt_corners = order_quad_points((half_pts @ rot.T) + center)

    M = cv2.getPerspectiveTransform(src, gt_corners)
    warped_sheet = cv2.warpPerspective(sheet, M, (canvas_w, canvas_h))
    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(gt_corners).astype(np.int32), 255)
    scene[mask > 0] = warped_sheet[mask > 0]

    return scene, gt_corners


def test_a3_corner_detection_with_desk_clutter_and_gridlines() -> None:
    scene, gt_corners = _create_synthetic_a3_scene(angle_deg=6.0)
    det = detect_document_corners(
        scene, scan_mode=ScanMode.SINGLE_A3, preview_max_dim=960, refine_full_res=True
    )
    assert det.detected is True
    assert det.confidence >= 0.45
    max_err_px = float(np.max(np.linalg.norm(det.corners - gt_corners, axis=1)))
    assert max_err_px < 18.0, f"Corner localization error too high: {max_err_px:.2f}px"


def test_a3_low_contrast_cream_on_beige_desk() -> None:
    # Low luminance contrast between cream paper and beige desk, separated by LAB chroma
    scene, gt_corners = _create_synthetic_a3_scene(
        desk_bgr=(155, 185, 212),
        paper_bgr=(224, 224, 222),
        angle_deg=-4.0,
    )
    det = detect_document_corners(
        scene, scan_mode=ScanMode.SINGLE_A3, preview_max_dim=960, refine_full_res=True
    )
    assert det.detected is True
    max_err_px = float(np.max(np.linalg.norm(det.corners - gt_corners, axis=1)))
    assert max_err_px < 24.0


def test_warp_document_flattens_skew() -> None:
    scene, gt_corners = _create_synthetic_a3_scene(angle_deg=8.0)
    warped = warp_document(scene, gt_corners)
    wh, ww = warped.shape[:2]
    aspect = float(max(ww, wh)) / float(min(ww, wh))
    assert 1.30 <= aspect <= 1.52


def test_lab_illumination_flattening_preserves_ink() -> None:
    h, w = 900, 1280
    clean = np.full((h, w, 3), (242, 242, 240), dtype=np.uint8)
    # Blue ink text & red stamp
    cv2.putText(
        clean, "ENTRY #4092 VERIFIED", (160, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (170, 50, 20), 3
    )
    cv2.circle(clean, (960, 620), 65, (30, 30, 200), 5)

    # Apply severe radial overhead lamp hotspot + corner shadow gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist_center = np.hypot((xx - w * 0.42) / (w * 0.65), (yy - h * 0.38) / (h * 0.65))
    illum = np.clip(1.12 - 0.58 * (dist_center**1.6), 0.42, 1.15)
    uneven = np.clip(clean.astype(np.float32) * illum[:, :, None], 0, 255).astype(np.uint8)

    # Measure blank paper uniformity before vs after
    before_l = cv2.cvtColor(uneven, cv2.COLOR_BGR2LAB)[:, :, 0]
    flattened = normalize_illumination(uneven)
    after_l = cv2.cvtColor(flattened, cv2.COLOR_BGR2LAB)[:, :, 0]

    # Sample background patch corners (away from text/stamp)
    before_patches = [
        float(np.mean(before_l[40:120, 40:120])),
        float(np.mean(before_l[40:120, w - 120 : w - 40])),
        float(np.mean(before_l[h - 120 : h - 40, 40:120])),
        float(np.mean(before_l[h - 120 : h - 40, w - 120 : w - 40])),
        float(np.mean(before_l[400:480, 500:580])),
    ]
    after_patches = [
        float(np.mean(after_l[40:120, 40:120])),
        float(np.mean(after_l[40:120, w - 120 : w - 40])),
        float(np.mean(after_l[h - 120 : h - 40, 40:120])),
        float(np.mean(after_l[h - 120 : h - 40, w - 120 : w - 40])),
        float(np.mean(after_l[400:480, 500:580])),
    ]
    assert np.std(after_patches) < np.std(before_patches) * 0.30
    assert np.std(after_patches) < 8.0

    # Ensure red stamp remains strongly chromatic (high R - B difference)
    stamp_roi = flattened[555:565, 955:965]
    assert float(np.mean(stamp_roi[:, :, 2]) - np.mean(stamp_roi[:, :, 0])) > 50.0


def test_enhancement_modes_color_gray_bw() -> None:
    img = np.full((600, 840, 3), 235, dtype=np.uint8)
    cv2.putText(img, "LEDGER 2026", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (25, 25, 25), 4)

    color_out = enhance_document(img, EnhancementMode.ARCHIVAL_COLOR)
    assert color_out.ndim == 3 and color_out.shape == img.shape

    gray_out = enhance_document(img, EnhancementMode.CLEAN_GRAYSCALE)
    assert gray_out.ndim == 2 and gray_out.shape == (600, 840)

    bw_out = enhance_document(img, EnhancementMode.HIGH_CONTRAST_BW)
    assert bw_out.ndim == 2 and bw_out.shape == (600, 840)
    assert set(np.unique(bw_out).tolist()).issubset({0, 255})
    # Ink present, majority clean white paper
    assert np.sum(bw_out == 0) > 500
    assert np.mean(bw_out == 255) > 0.85


def test_book_spine_detection_and_split() -> None:
    h, w = 1200, 1700
    spread = np.full((h, w, 3), 238, dtype=np.uint8)

    # Ruled lines across both pages
    for y in range(80, h - 60, 45):
        cv2.line(spread, (40, y), (w - 40, y), (160, 165, 170), 2)

    # Realistic binding shadow gutter around ratio 0.485
    true_ratio = 0.485
    cx = int(round(w * true_ratio))
    xs = np.arange(w, dtype=np.float32)
    shadow = 1.0 - 0.58 * np.exp(-((xs - cx) ** 2) / (18.0**2))
    spread = np.clip(spread.astype(np.float32) * shadow[None, :, None], 0, 255).astype(
        np.uint8
    )

    res = detect_book_spine(spread)
    assert abs(res.split_ratio - true_ratio) < 0.015
    assert res.confidence > 0.25

    trim = 24
    left_pg, right_pg = split_spread(spread, split_ratio=res.split_ratio, gutter_trim_px=trim)
    assert left_pg.shape[0] == h and right_pg.shape[0] == h
    assert left_pg.shape[1] + right_pg.shape[1] == w - (2 * trim)
    # Inner edges after trim should be bright paper, not dark binding crease
    assert float(np.mean(left_pg[:, -10:])) > 195.0
    assert float(np.mean(right_pg[:, :10])) > 195.0


def test_session_persistence_undo_reorder_remove(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    sm = SessionManager(session_dir)

    img1 = np.full((300, 420, 3), 230, dtype=np.uint8)
    img2 = np.full((420, 300), 240, dtype=np.uint8)
    img3 = np.full((420, 300), 255, dtype=np.uint8)

    p1 = sm.add_capture_pages(
        [(img1, "single")], ScanMode.SINGLE_A3, EnhancementMode.ARCHIVAL_COLOR
    )
    assert len(p1) == 1

    p23 = sm.add_capture_pages(
        [(img2, "left"), (img3, "right")],
        ScanMode.OPEN_SPREAD,
        EnhancementMode.CLEAN_GRAYSCALE,
    )
    assert len(p23) == 2
    sm.close()

    # Simulate crash recovery by reopening SessionManager on the same folder
    recovered = SessionManager(session_dir)
    pages = recovered.list_pages()
    assert len(pages) == 3
    assert [p.seq_order for p in pages] == [1, 2, 3]
    assert [p.page_side for p in pages] == ["single", "left", "right"]

    # Reorder page 3 before page 2
    assert recovered.move_page(pages[2].page_id, -1) is True
    reordered = recovered.list_pages()
    assert [p.page_id for p in reordered] == [
        pages[0].page_id,
        pages[2].page_id,
        pages[1].page_id,
    ]

    # Undo last capture removes the entire spread group (2 pages)
    removed_ids = recovered.undo_last_capture()
    assert len(removed_ids) == 2
    remaining = recovered.list_pages()
    assert len(remaining) == 1
    assert remaining[0].page_id == pages[0].page_id

    # Remove remaining page
    assert recovered.remove_page(remaining[0].page_id) is True
    assert recovered.list_pages() == []
    recovered.close()


def test_multipage_pdf_physical_scale_and_lossless_streams(tmp_path: Path) -> None:
    p_color = np.full((1200, 1700, 3), 240, dtype=np.uint8)
    p_gray = np.full((1700, 1200), 235, dtype=np.uint8)
    p_bw = np.full((1700, 1200), 255, dtype=np.uint8)
    p_bw[200:260, 200:900] = 0

    out_a3 = tmp_path / "register_a3.pdf"
    res_a3 = build_multipage_pdf(
        [p_color, p_gray, p_bw],
        out_a3,
        page_size=PhysicalPageSize.A3,
        orientation=PageOrientation.AUTO,
    )
    assert res_a3.page_count == 3
    assert out_a3.is_file()

    with pymupdf.open(str(out_a3)) as doc:
        assert doc.page_count == 3
        # Page 0 is landscape A3 (420 x 297 mm)
        r0 = doc[0].rect
        assert abs(r0.width - mm_to_pt(420.0)) < 0.6
        assert abs(r0.height - mm_to_pt(297.0)) < 0.6

        # Page 1 & 2 are portrait A3 (297 x 420 mm)
        for idx in (1, 2):
            r = doc[idx].rect
            assert abs(r.width - mm_to_pt(297.0)) < 0.6
            assert abs(r.height - mm_to_pt(420.0)) < 0.6

        # Verify embedded images are 300 DPI lossless FlateDecode (never DCTDecode)
        for idx in range(3):
            imgs = doc[idx].get_images(full=True)
            assert len(imgs) == 1
            xref = imgs[0][0]
            info = doc.extract_image(xref)
            assert info["ext"] == "png" or "dct" not in str(doc.xref_object(xref)).lower()
            if idx == 0:
                assert (info["width"], info["height"]) == (4961, 3508)
            else:
                assert (info["width"], info["height"]) == (3508, 4961)

    # Also verify A4 physical dimensions
    out_a4 = tmp_path / "register_a4.pdf"
    build_multipage_pdf([p_gray], out_a4, page_size=PhysicalPageSize.A4)
    with pymupdf.open(str(out_a4)) as doc_a4:
        r = doc_a4[0].rect
        assert abs(r.width - mm_to_pt(210.0)) < 0.6
        assert abs(r.height - mm_to_pt(297.0)) < 0.6


def test_latest_frame_slot_and_fourcc_decode() -> None:
    assert decode_fourcc(cv2.VideoWriter_fourcc(*"MJPG")) == "MJPG"

    slot = LatestFrameSlot()
    assert slot.get_latest() is None
    f1 = FramePacket(1, 100, np.zeros((4, 4, 3), dtype=np.uint8))
    f2 = FramePacket(2, 200, np.ones((4, 4, 3), dtype=np.uint8))
    slot.publish(f1)
    slot.publish(f2)
    latest = slot.get_latest()
    assert latest is not None and latest.frame_id == 2


def test_qt_interactive_canvas_offscreen() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from interactive_canvas import InteractiveDocumentCanvas

    app = QApplication.instance() or QApplication([])
    assert app is not None

    canvas = InteractiveDocumentCanvas()
    qimg = QImage(640, 360, QImage.Format.Format_BGR888)
    qimg.fill(200)
    corners = np.array([[50, 40], [590, 40], [590, 320], [50, 320]], dtype=np.float32)

    canvas.set_scan_mode(ScanMode.OPEN_SPREAD)
    canvas.update_frame(qimg, 3840, 2160, corners=corners, detected=True, auto_split_ratio=0.49)
    assert abs(canvas.split_ratio - 0.49) < 1e-4

    canvas.set_split_ratio(0.53, from_user=True)
    assert canvas.manual_split_active is True
    assert abs(canvas.split_ratio - 0.53) < 1e-4

    canvas.reset_manual_override()
    assert canvas.manual_corners_active is False
    assert canvas.manual_split_active is False


def test_uvc_device_enumeration_safe() -> None:
    from camera_manager import enumerate_uvc_devices

    devices = enumerate_uvc_devices(max_probe=2)
    assert isinstance(devices, list)


def test_main_window_end_to_end_offscreen(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    sm = SessionManager(tmp_path / "ui_session")
    win = MainWindow(session_manager=sm, auto_start_camera=False)
    try:
        # Inject synthetic 4K-aspect frame directly into camera slot and trigger capture
        scene, _ = _create_synthetic_a3_scene(angle_deg=2.5)
        win._camera.latest_slot.publish(
            FramePacket(frame_id=999, timestamp_ns=123456, frame_bgr=scene)
        )
        win._radio_spread.setChecked(True)
        win._on_freeze_toggled(True)
        assert win._frozen_frame_bgr is not None
        win._on_capture_clicked()
        # Wait briefly for background CaptureProcessingThread
        for worker in list(win._active_workers):
            worker.wait(5000)
        app.processEvents()

        pages = sm.list_pages()
        assert len(pages) == 2
        assert [p.page_side for p in pages] == ["left", "right"]
        assert win._filmstrip.count() == 2
    finally:
        win.close()

