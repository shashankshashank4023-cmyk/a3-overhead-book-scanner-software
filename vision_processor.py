"""Computer vision pipeline for A3 physical service register digitization.

Implements:
- Multi-stage A3 register boundary detection (LAB luminance + morphological closing
  to suppress internal ledger gridlines + border-chroma segmentation + convex
  quadrilateral scoring tuned to A3/spread aspect ratios).
- Sub-pixel 4-point corner refinement and perspective homography dewarping.
- Flat-field illumination normalization in CIE LAB color space to eliminate uneven
  overhead lamp hotspots, shadows, and radial vignetting without washing out ink.
- Selectable archival enhancement modes: Archival Color, Clean Grayscale, and
  vectorized Sauvola High-Contrast B&W binarization.
- Open-book center binding gutter detection via luminance valley projection and
  clean two-page spread splitting with configurable gutter shadow trim.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


class ScanMode(str, Enum):
    """Physical register layout mode."""

    SINGLE_A3 = "single_a3"
    OPEN_SPREAD = "open_spread"


class EnhancementMode(str, Enum):
    """Output image enhancement pipeline mode."""

    ARCHIVAL_COLOR = "archival_color"
    CLEAN_GRAYSCALE = "clean_grayscale"
    HIGH_CONTRAST_BW = "high_contrast_bw"


@dataclass(frozen=True, slots=True)
class DocumentDetectionResult:
    """Result of A3 / open-spread boundary detection."""

    corners: np.ndarray  # shape (4, 2), float32 ordered [TL, TR, BR, BL]
    detected: bool
    confidence: float
    aspect_ratio: float


@dataclass(frozen=True, slots=True)
class SpineDetectionResult:
    """Result of vertical book binding gutter detection."""

    split_ratio: float  # normalized [0.0, 1.0] horizontal position
    split_x: int
    confidence: float


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points deterministically as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts_f = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = np.mean(pts_f, axis=0)

    # Sort clockwise in image coordinates (y increases downward)
    angles = np.arctan2(pts_f[:, 1] - cy, pts_f[:, 0] - cx)
    cw_pts = pts_f[np.argsort(angles)]

    # Anchor Top-Left as the vertex with minimum (x + y)
    tl_idx = int(np.argmin(cw_pts[:, 0] + cw_pts[:, 1]))
    ordered = np.roll(cw_pts, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def default_fallback_corners(width: int, height: int, margin: float = 0.08) -> np.ndarray:
    """Return a centered fallback quadrilateral inside the image frame."""
    x0 = width * margin
    x1 = width * (1.0 - margin)
    y0 = height * margin
    y1 = height * (1.0 - margin)
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        dtype=np.float32,
    )


def _quad_interior_angles(quad: np.ndarray) -> np.ndarray:
    """Compute the 4 interior angles (degrees) of an ordered quad."""
    angles = np.empty(4, dtype=np.float32)
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            angles[i] = 0.0
        else:
            cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
            angles[i] = float(np.degrees(np.arccos(cos_a)))
    return angles


def _quad_aspect_ratio(quad: np.ndarray) -> float:
    """Estimate document aspect ratio (>= 1.0) from average opposite edge lengths."""
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))
    w_avg = 0.5 * (w_top + w_bot)
    h_avg = 0.5 * (h_left + h_right)
    short_side = max(min(w_avg, h_avg), 1e-3)
    long_side = max(w_avg, h_avg)
    return long_side / short_side


def _edge_gradient_support(grad_mag: np.ndarray, quad: np.ndarray) -> float:
    """Measure average gradient energy along the 4 sides of a candidate quad."""
    h, w = grad_mag.shape[:2]
    samples_per_edge = 24
    vals: list[float] = []
    for i in range(4):
        p0 = quad[i]
        p1 = quad[(i + 1) % 4]
        ts = np.linspace(0.08, 0.92, samples_per_edge, dtype=np.float32)
        xs = np.clip(np.round(p0[0] + ts * (p1[0] - p0[0])).astype(int), 1, w - 2)
        ys = np.clip(np.round(p0[1] + ts * (p1[1] - p0[1])).astype(int), 1, h - 2)
        # Take local 3x3 max around sample to tolerate 1-pixel edge localization shift
        for x, y in zip(xs, ys):
            vals.append(float(np.max(grad_mag[y - 1 : y + 2, x - 1 : x + 2])))
    if not vals:
        return 0.0
    mean_grad = float(np.mean(vals))
    return float(np.clip(mean_grad / 80.0, 0.0, 1.0))


def _score_candidate_quad(
    quad: np.ndarray,
    frame_w: int,
    frame_h: int,
    grad_mag: np.ndarray,
    l_channel: np.ndarray,
) -> tuple[float, float]:
    """Score a candidate 4-point convex quad for A3 register likelihood."""
    ordered = order_quad_points(quad)
    area = float(cv2.contourArea(ordered))
    frame_area = float(frame_w * frame_h)
    area_frac = area / max(frame_area, 1.0)

    if area_frac < 0.10 or area_frac > 0.97:
        return 0.0, 1.0

    # Reject near-full-frame image border artifacts unless strongly supported
    margin_px = max(3.0, 0.008 * min(frame_w, frame_h))
    on_border = np.sum(
        (ordered[:, 0] <= margin_px)
        | (ordered[:, 0] >= frame_w - 1 - margin_px)
        | (ordered[:, 1] <= margin_px)
        | (ordered[:, 1] >= frame_h - 1 - margin_px)
    )
    border_penalty = 0.65 if on_border >= 4 else (0.85 if on_border == 3 else 1.0)

    angles = _quad_interior_angles(ordered)
    if np.any(angles < 52.0) or np.any(angles > 128.0):
        return 0.0, 1.0

    angle_err = float(np.mean((angles - 90.0) ** 2))
    angle_score = float(np.exp(-angle_err / (18.0**2)))

    ar = _quad_aspect_ratio(ordered)
    if ar > 2.25:
        return 0.0, ar
    # A3 / open-spread paper has aspect ratio ~ sqrt(2) = 1.414
    ar_score = float(np.exp(-((ar - 1.4142) ** 2) / (0.42**2)))

    # Area preference: typical overhead framing fills 30% - 88% of 16:9 4K frame
    area_score = float(np.clip((area_frac - 0.08) / 0.48, 0.0, 1.0))

    edge_score = _edge_gradient_support(grad_mag, ordered)

    # Paper interior is normally brighter than outer desk border
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(ordered).astype(np.int32), 255)
    inside_l = float(cv2.mean(l_channel, mask=mask)[0])
    outside_l = float(cv2.mean(l_channel, mask=cv2.bitwise_not(mask))[0])
    contrast_score = float(np.clip((inside_l - outside_l + 25.0) / 90.0, 0.1, 1.0))

    total = (
        (
            0.30 * angle_score
            + 0.25 * ar_score
            + 0.20 * area_score
            + 0.15 * edge_score
            + 0.10 * contrast_score
        )
        * border_penalty
    )
    return total, ar


def _extract_candidate_quads(
    binary_or_edge: np.ndarray, frame_area: float
) -> list[np.ndarray]:
    """Find candidate 4-vertex convex quadrilaterals from a binary or edge map."""
    contours, _ = cv2.findContours(
        binary_or_edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates: list[np.ndarray] = []

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.08 * frame_area:
            continue

        hull = cv2.convexHull(cnt)
        peri = float(cv2.arcLength(hull, True))
        if peri < 40.0:
            continue

        found_exact = False
        for eps in (0.015, 0.025, 0.04, 0.06, 0.08):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                candidates.append(approx.reshape(4, 2).astype(np.float32))
                found_exact = True
                break

        if not found_exact:
            # Fallback for rounded corners or curved book edges: minAreaRect
            rect = cv2.minAreaRect(hull)
            box = cv2.boxPoints(rect)
            box_area = float(cv2.contourArea(box))
            hull_area = float(cv2.contourArea(hull))
            if box_area > 0 and (hull_area / box_area) >= 0.80:
                candidates.append(box.astype(np.float32))

    return candidates


def _refine_corners_subpixel(
    frame_bgr: np.ndarray, corners: np.ndarray
) -> np.ndarray:
    """Refine corner positions to sub-pixel precision on full-resolution frames.

    Fits robust edge lines along local normal windows of each of the 4 quad
    sides and intersects adjacent lines, falling back to original coordinates
    if any fitted corner diverges beyond a tight trust radius.
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)

    ordered = order_quad_points(corners)
    search_radius = max(10, int(round(min(w, h) * 0.015)))
    lines: list[tuple[float, float, float, float]] = []

    for i in range(4):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % 4]
        edge_vec = p1 - p0
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len < 30.0:
            return ordered
        tangent = edge_vec / edge_len
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)

        edge_pts: list[list[float]] = []
        for t in np.linspace(0.12, 0.88, 32, dtype=np.float32):
            base = p0 + t * edge_vec
            best_score = -1.0
            best_pt: np.ndarray | None = None
            for offset in range(-search_radius, search_radius + 1):
                cand = base + float(offset) * normal
                cx = int(round(cand[0]))
                cy = int(round(cand[1]))
                if 1 <= cx < w - 1 and 1 <= cy < h - 1:
                    score = float(gmag[cy, cx])
                    if score > best_score:
                        best_score = score
                        best_pt = cand
            if best_pt is not None and best_score > 12.0:
                edge_pts.append([float(best_pt[0]), float(best_pt[1])])

        if len(edge_pts) < 10:
            return ordered

        pts_arr = np.asarray(edge_pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        lines.append((float(vx), float(vy), float(x0), float(y0)))

    refined = np.empty((4, 2), dtype=np.float32)
    max_shift = min(w, h) * 0.025
    for i in range(4):
        # Corner i is the intersection of edge (i - 1) and edge i
        vx1, vy1, x1, y1 = lines[(i - 1) % 4]
        vx2, vy2, x2, y2 = lines[i]
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-6:
            return ordered
        dx = x2 - x1
        dy = y2 - y1
        t1 = (dx * (-vy2) - dy * (-vx2)) / det
        ix = x1 + t1 * vx1
        iy = y1 + t1 * vy1
        if np.hypot(ix - ordered[i, 0], iy - ordered[i, 1]) > max_shift:
            refined[i] = ordered[i]
        else:
            refined[i] = [np.clip(ix, 0.0, w - 1.0), np.clip(iy, 0.0, h - 1.0)]

    return order_quad_points(refined)


def detect_document_corners(
    frame_bgr: np.ndarray,
    scan_mode: ScanMode = ScanMode.SINGLE_A3,
    preview_max_dim: int = 960,
    refine_full_res: bool = False,
) -> DocumentDetectionResult:
    """Detect the 4 outer corner coordinates of an A3 register in BGR frames.

    Handles low-contrast desk backgrounds, glossy highlights, and internal ruled
    ledger lines via LAB luminance extraction, morphological closing, border-chroma
    distance segmentation, and A3-aspect-tuned convex quadrilateral scoring.
    """
    _ = scan_mode  # Reserved for mode-specific priors; both A3 & spread share ~1.41 ratio
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    orig_h, orig_w = frame_bgr.shape[:2]
    max_dim = max(orig_w, orig_h)
    scale = min(1.0, float(preview_max_dim) / float(max_dim))

    if scale < 1.0:
        sw = max(64, int(round(orig_w * scale)))
        sh = max(64, int(round(orig_h * scale)))
        work = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = orig_w, orig_h
        work = frame_bgr

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # Boost subtle edges under uneven overhead lamps
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)

    # Suppress dark internal ruled gridlines, printed boxes, and ink
    close_k = max(9, int(round(min(sw, sh) * 0.022)) | 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    l_closed = cv2.morphologyEx(l_clahe, cv2.MORPH_CLOSE, close_kernel)
    l_smooth = cv2.bilateralFilter(l_closed, d=7, sigmaColor=35, sigmaSpace=35)

    # Gradient magnitude for candidate edge support scoring
    gx = cv2.Sobel(l_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    # Strategy A: Adaptive Canny on morphologically-closed L channel
    med_l = float(np.median(l_smooth))
    low_t = max(15, int(0.45 * med_l))
    high_t = max(low_t + 30, int(1.15 * med_l))
    edges_canny = cv2.Canny(l_smooth, low_t, high_t)
    edges_canny = cv2.dilate(edges_canny, np.ones((3, 3), np.uint8), iterations=1)

    # Strategy B: Otsu luminance mask on closed L (bright register on darker desk)
    _, mask_otsu = cv2.threshold(
        l_smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mask_otsu = cv2.morphologyEx(mask_otsu, cv2.MORPH_CLOSE, close_kernel)

    # Strategy C: Border-background LAB distance map (works on low-luminance-contrast desks)
    border_pad = max(4, int(round(min(sw, sh) * 0.04)))
    border_pixels_l = np.concatenate(
        [
            l_chan[:border_pad, :].ravel(),
            l_chan[-border_pad:, :].ravel(),
            l_chan[:, :border_pad].ravel(),
            l_chan[:, -border_pad:].ravel(),
        ]
    )
    border_pixels_a = np.concatenate(
        [
            a_chan[:border_pad, :].ravel(),
            a_chan[-border_pad:, :].ravel(),
            a_chan[:, :border_pad].ravel(),
            a_chan[:, -border_pad:].ravel(),
        ]
    )
    border_pixels_b = np.concatenate(
        [
            b_chan[:border_pad, :].ravel(),
            b_chan[-border_pad:, :].ravel(),
            b_chan[:, :border_pad].ravel(),
            b_chan[:, -border_pad:].ravel(),
        ]
    )
    bg_l = float(np.median(border_pixels_l))
    bg_a = float(np.median(border_pixels_a))
    bg_b = float(np.median(border_pixels_b))

    dist = np.sqrt(
        (l_closed.astype(np.float32) - bg_l) ** 2
        + 1.6 * (a_chan.astype(np.float32) - bg_a) ** 2
        + 1.6 * (b_chan.astype(np.float32) - bg_b) ** 2
    )
    dist_u8 = np.clip(dist * (255.0 / max(float(np.max(dist)), 1.0)), 0, 255).astype(
        np.uint8
    )
    _, mask_chroma = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_chroma = cv2.morphologyEx(mask_chroma, cv2.MORPH_CLOSE, close_kernel)

    frame_area = float(sw * sh)
    candidates: list[np.ndarray] = []
    for source_map in (edges_canny, mask_otsu, mask_chroma):
        candidates.extend(_extract_candidate_quads(source_map, frame_area))

    best_score = 0.0
    best_ar = 1.4142
    best_quad: np.ndarray | None = None

    for cand in candidates:
        score, ar = _score_candidate_quad(cand, sw, sh, grad_mag, l_chan)
        if score > best_score:
            best_score = score
            best_ar = ar
            best_quad = cand

    if best_quad is None or best_score < 0.25:
        fallback = default_fallback_corners(orig_w, orig_h)
        return DocumentDetectionResult(
            corners=fallback,
            detected=False,
            confidence=float(best_score),
            aspect_ratio=_quad_aspect_ratio(fallback),
        )

    # Scale back to original frame coordinates
    inv_sx = float(orig_w) / float(sw)
    inv_sy = float(orig_h) / float(sh)
    full_corners = order_quad_points(best_quad)
    full_corners[:, 0] *= inv_sx
    full_corners[:, 1] *= inv_sy

    if refine_full_res and scale < 0.95:
        full_corners = _refine_corners_subpixel(frame_bgr, full_corners)

    return DocumentDetectionResult(
        corners=full_corners,
        detected=True,
        confidence=float(np.clip(best_score, 0.0, 1.0)),
        aspect_ratio=float(best_ar),
    )


def warp_document(
    frame_bgr: np.ndarray,
    corners: np.ndarray,
    output_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Apply 4-point sub-pixel perspective transformation to flatten the register."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    src = order_quad_points(corners)

    if output_size is not None:
        out_w, out_h = int(output_size[0]), int(output_size[1])
    else:
        w_top = float(np.linalg.norm(src[1] - src[0]))
        w_bot = float(np.linalg.norm(src[2] - src[3]))
        h_left = float(np.linalg.norm(src[3] - src[0]))
        h_right = float(np.linalg.norm(src[2] - src[1]))
        out_w = max(64, int(round(max(w_top, w_bot))))
        out_h = max(64, int(round(max(h_left, h_right))))

    dst = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )

    homography = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        frame_bgr,
        homography,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def normalize_illumination(image_bgr: np.ndarray) -> np.ndarray:
    """Flatten uneven overhead lighting and vignetting in CIE LAB color space.

    Estimates the smooth paper illumination surface via downscaled morphological
    dilation + Gaussian smoothing so dark ink, ledger rulings, and colored rubber
    stamps are excluded from the background model, then performs flat-field
    luminance division and subtle paper-cast stabilization.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_u8, a_u8, b_u8 = cv2.split(lab)

    # Estimate illumination surface on downscaled thumbnail for high-speed 4K execution
    target_thumb_w = 320
    scale = min(1.0, float(target_thumb_w) / float(max(w, h)))
    tw = max(32, int(round(w * scale)))
    th = max(32, int(round(h * scale)))

    l_small = cv2.resize(l_u8, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

    k_size = max(9, int(round(max(tw, th) * 0.04)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    # Morphological closing removes dark ink/rulings while preserving true slope of shadows
    closed = cv2.morphologyEx(l_small, cv2.MORPH_CLOSE, kernel)
    sigma = float(k_size) * 0.45
    bg_small = cv2.GaussianBlur(closed, (0, 0), sigmaX=sigma, sigmaY=sigma)

    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    bg_full = np.maximum(bg_full, 16.0)

    # Target natural bright paper luminance without clipping ink or highlights
    target_paper_l = float(np.clip(np.percentile(bg_small, 92), 218.0, 244.0))
    l_float = l_u8.astype(np.float32)
    l_norm = np.clip((l_float / bg_full) * target_paper_l, 0.0, 255.0)

    # Gently remove uneven lamp color-temperature cast on paper pixels while preventing
    # colored ink or rubber stamps from bleeding into the background chroma estimate.
    a_small = cv2.resize(a_u8, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    b_small = cv2.resize(b_u8, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

    paper_chroma_mask = (
        (l_small >= 0.85 * closed)
        & (np.abs(a_small - 128.0) < 18.0)
        & (np.abs(b_small - 128.0) < 18.0)
    )
    if np.any(paper_chroma_mask):
        med_a = float(np.median(a_small[paper_chroma_mask]))
        med_b = float(np.median(b_small[paper_chroma_mask]))
        a_paper = np.where(paper_chroma_mask, a_small, med_a)
        b_paper = np.where(paper_chroma_mask, b_small, med_b)
    else:
        med_a = float(np.median(a_small))
        med_b = float(np.median(b_small))
        a_paper = a_small
        b_paper = b_small

    chroma_sigma = max(sigma * 1.4, 6.0)
    bg_a_small = cv2.GaussianBlur(a_paper, (0, 0), sigmaX=chroma_sigma, sigmaY=chroma_sigma)
    bg_b_small = cv2.GaussianBlur(b_paper, (0, 0), sigmaX=chroma_sigma, sigmaY=chroma_sigma)
    bg_a = cv2.resize(bg_a_small, (w, h), interpolation=cv2.INTER_CUBIC)
    bg_b = cv2.resize(bg_b_small, (w, h), interpolation=cv2.INTER_CUBIC)

    paper_weight = np.clip((l_float / bg_full - 0.78) / 0.20, 0.0, 1.0)
    a_norm = np.clip(a_u8.astype(np.float32) - (bg_a - med_a) * paper_weight, 0.0, 255.0)
    b_norm = np.clip(b_u8.astype(np.float32) - (bg_b - med_b) * paper_weight, 0.0, 255.0)

    lab_norm = cv2.merge(
        [
            l_norm.astype(np.uint8),
            a_norm.astype(np.uint8),
            b_norm.astype(np.uint8),
        ]
    )
    return cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR)


def sauvola_binarize(gray: np.ndarray, k: float = 0.22, window_size: int | None = None) -> np.ndarray:
    """Vectorized Sauvola adaptive local thresholding using O(1) box filters.

    Produces crisp ledger ink and stamps while eliminating paper-grain speckles
    in blank margins.
    """
    h, w = gray.shape[:2]
    if window_size is None:
        window_size = max(25, (min(h, w) // 45) | 1)
    if window_size % 2 == 0:
        window_size += 1

    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(
        gray_f, cv2.CV_32F, (window_size, window_size), borderType=cv2.BORDER_REFLECT101
    )
    sq_mean = cv2.boxFilter(
        gray_f * gray_f,
        cv2.CV_32F,
        (window_size, window_size),
        borderType=cv2.BORDER_REFLECT101,
    )
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(variance)

    thresh = mean * (1.0 + k * ((std / 128.0) - 1.0))

    # Suppress noise specks on uniform bright paper patches
    is_foreground = (gray_f <= thresh) & ~((gray_f > 215.0) & (std < 6.5))
    out = np.where(is_foreground, 0, 255).astype(np.uint8)
    return out


def enhance_document(image_bgr: np.ndarray, mode: EnhancementMode) -> np.ndarray:
    """Apply flat-field illumination normalization and selected archival filter.

    Returns:
        - ARCHIVAL_COLOR: 3-channel BGR uint8
        - CLEAN_GRAYSCALE: 1-channel Grayscale uint8
        - HIGH_CONTRAST_BW: 1-channel binary (0/255) uint8
    """
    normalized = normalize_illumination(image_bgr)

    if mode == EnhancementMode.ARCHIVAL_COLOR:
        blurred = cv2.GaussianBlur(normalized, (0, 0), sigmaX=1.15)
        sharpened = cv2.addWeighted(normalized, 1.32, blurred, -0.32, 0.0)
        return sharpened

    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    if mode == EnhancementMode.CLEAN_GRAYSCALE:
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=18, sigmaSpace=18)
        white_pt = max(float(np.percentile(denoised, 98.5)), 180.0)
        black_pt = min(float(np.percentile(denoised, 0.5)), 40.0)
        stretched = np.clip(
            (denoised.astype(np.float32) - black_pt) * (252.0 / max(white_pt - black_pt, 1.0)),
            0.0,
            255.0,
        )
        return stretched.astype(np.uint8)

    if mode == EnhancementMode.HIGH_CONTRAST_BW:
        denoised = cv2.GaussianBlur(gray, (3, 3), 0.6)
        return sauvola_binarize(denoised, k=0.22)

    raise ValueError(f"Unsupported enhancement mode: {mode}")


def to_display_bgr(image: np.ndarray) -> np.ndarray:
    """Convert any single-channel or 3-channel processed document image to BGR."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def detect_book_spine(
    spread_bgr: np.ndarray,
    search_band: tuple[float, float] = (0.35, 0.65),
) -> SpineDetectionResult:
    """Detect the vertical center binding gutter in an open two-page spread.

    Uses column-wise median luminance valley projection across the central band
    weighted by a smooth central Gaussian prior so horizontal ledger lines do not
    trigger false valleys.
    """
    if spread_bgr is None or spread_bgr.size == 0:
        raise ValueError("Input spread image is empty.")

    h, w = spread_bgr.shape[:2]
    gray = (
        cv2.cvtColor(spread_bgr, cv2.COLOR_BGR2GRAY)
        if spread_bgr.ndim == 3
        else spread_bgr
    )

    y0 = int(round(h * 0.12))
    y1 = max(y0 + 8, int(round(h * 0.88)))
    x0 = max(1, int(round(w * search_band[0])))
    x1 = min(w - 1, int(round(w * search_band[1])))
    if x1 <= x0 + 4:
        return SpineDetectionResult(split_ratio=0.5, split_x=w // 2, confidence=0.0)

    band = gray[y0:y1, x0:x1].astype(np.float32)
    # Column median suppresses horizontal ruled ledger lines and scattered ink
    col_profile = np.median(band, axis=0)

    # Smooth profile to focus on physical binding shadow width
    k_small = max(5, int(round(w * 0.012)) | 1)
    k_wide = max(31, int(round(w * 0.09)) | 1)
    smooth_col = cv2.GaussianBlur(
        col_profile.reshape(1, -1), (k_small, 1), 0
    ).ravel()
    baseline = cv2.GaussianBlur(
        col_profile.reshape(1, -1), (k_wide, 1), 0
    ).ravel()

    valley = np.maximum(baseline - smooth_col, 0.0)

    # Gaussian prior favoring center binding around x = 0.50 * w
    xs = np.arange(x0, x1, dtype=np.float32)
    center_prior = np.exp(-((xs - (0.5 * w)) ** 2) / ((0.13 * w) ** 2))
    weighted_valley = valley * center_prior

    best_idx = int(np.argmax(weighted_valley))
    peak_val = float(weighted_valley[best_idx])
    med_valley = float(np.median(valley)) + 1e-3
    confidence = float(np.clip((peak_val - med_valley) / 28.0, 0.0, 1.0))

    if peak_val < 2.0:
        return SpineDetectionResult(split_ratio=0.5, split_x=w // 2, confidence=0.0)

    split_x = x0 + best_idx
    return SpineDetectionResult(
        split_ratio=float(split_x) / float(w),
        split_x=split_x,
        confidence=confidence,
    )


def split_spread(
    spread_img: np.ndarray,
    split_ratio: float = 0.5,
    gutter_trim_px: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an open two-page spread into independent Left and Right page images."""
    if spread_img is None or spread_img.size == 0:
        raise ValueError("Input spread image is empty.")

    w = spread_img.shape[1]
    clamped_ratio = float(np.clip(split_ratio, 0.15, 0.85))
    split_x = int(round(w * clamped_ratio))
    trim = max(0, int(gutter_trim_px))

    left_end = max(8, split_x - trim)
    right_start = min(w - 8, split_x + trim)
    if right_start <= left_end:
        left_end = max(8, split_x)
        right_start = min(w - 8, split_x)

    left_page = spread_img[:, :left_end].copy()
    right_page = spread_img[:, right_start:].copy()
    return left_page, right_page


class CornerSmoother:
    """Exponential moving average smoother with outlier rejection for live preview."""

    def __init__(self, alpha: float = 0.35, max_jump_frac: float = 0.12) -> None:
        self._alpha = float(np.clip(alpha, 0.05, 1.0))
        self._max_jump_frac = float(max_jump_frac)
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def update(
        self, corners: np.ndarray, detected: bool, frame_w: int, frame_h: int
    ) -> np.ndarray:
        ordered = order_quad_points(corners)
        if not detected:
            return self._state if self._state is not None else ordered

        if self._state is None:
            self._state = ordered
            return ordered

        diag = float(np.hypot(frame_w, frame_h))
        max_disp = float(np.max(np.linalg.norm(ordered - self._state, axis=1)))
        if max_disp > self._max_jump_frac * diag:
            # Significant physical page move: snap cleanly instead of trailing
            self._state = ordered
        else:
            self._state = (
                self._alpha * ordered + (1.0 - self._alpha) * self._state
            ).astype(np.float32)
        return self._state.copy()
