"""Physical-scale (A3 / A4 at 300 DPI) lossless multipage PDF generator.

Uses img2pdf for zero-recompression FlateDecode stream embedding mapped to exact
ISO 216 physical dimensions (A3: 297 x 420 mm, A4: 210 x 297 mm) so digitized
service registers print at true 1:1 physical scale without JPEG artifacts.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Sequence

import cv2
import img2pdf
import numpy as np
from PIL import Image

MM_PER_INCH = 25.4
PT_PER_INCH = 72.0
TARGET_DPI = 300


class PhysicalPageSize(str, Enum):
    """ISO 216 physical output sheet sizes."""

    A3 = "A3"
    A4 = "A4"

    @property
    def dimensions_mm(self) -> tuple[float, float]:
        """Return (short_side_mm, long_side_mm)."""
        if self == PhysicalPageSize.A3:
            return (297.0, 420.0)
        return (210.0, 297.0)


class PageOrientation(str, Enum):
    """Page orientation selection for PDF export."""

    AUTO = "auto"
    PORTRAIT = "portrait"
    LANDSCAPE = "landscape"


@dataclass(frozen=True, slots=True)
class PdfExportResult:
    """Summary returned after building a multipage PDF."""

    output_path: Path
    page_count: int
    page_size: PhysicalPageSize
    dpi: int
    file_size_bytes: int


def mm_to_px(mm: float, dpi: int = TARGET_DPI) -> int:
    """Convert millimeters to integer pixels at the given DPI."""
    return int(round((mm / MM_PER_INCH) * float(dpi)))


def mm_to_pt(mm: float) -> float:
    """Convert millimeters to PDF points (1/72 inch)."""
    return (mm / MM_PER_INCH) * PT_PER_INCH


def resolve_page_dimensions_mm(
    img_width: int,
    img_height: int,
    page_size: PhysicalPageSize,
    orientation: PageOrientation = PageOrientation.AUTO,
) -> tuple[float, float]:
    """Return (width_mm, height_mm) honoring image orientation when AUTO."""
    short_mm, long_mm = page_size.dimensions_mm
    if orientation == PageOrientation.LANDSCAPE:
        return (long_mm, short_mm)
    if orientation == PageOrientation.PORTRAIT:
        return (short_mm, long_mm)
    # AUTO: match scanned sheet aspect
    if img_width > img_height:
        return (long_mm, short_mm)
    return (short_mm, long_mm)


def _load_image_array(source: Path | str | np.ndarray) -> np.ndarray:
    """Load an image from disk path or validate an in-memory NumPy array."""
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Cannot export an empty NumPy array to PDF.")
        return source

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Page image not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise ValueError(f"Failed to decode page image: {path}")
    return img


def _encode_lossless_300dpi_png(
    image: np.ndarray,
    width_mm: float,
    height_mm: float,
    dpi: int = TARGET_DPI,
) -> bytes:
    """Fit image onto exact 300 DPI physical canvas and encode as lossless PNG."""
    target_w = max(1, mm_to_px(width_mm, dpi))
    target_h = max(1, mm_to_px(height_mm, dpi))

    src_h, src_w = image.shape[:2]
    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    fit_w = max(1, int(round(src_w * scale)))
    fit_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (fit_w, fit_h), interpolation=interp)

    # Detect binary (0/255) 1-channel scans for compact 1-bit PNG embedding
    is_binary = False
    if resized.ndim == 2:
        unique_vals = np.unique(resized)
        is_binary = len(unique_vals) <= 2 and set(unique_vals.tolist()).issubset(
            {0, 255}
        )

    if resized.ndim == 2:
        canvas = np.full((target_h, target_w), 255, dtype=np.uint8)
        y_off = (target_h - fit_h) // 2
        x_off = (target_w - fit_w) // 2
        canvas[y_off : y_off + fit_h, x_off : x_off + fit_w] = resized
        if is_binary:
            # Re-threshold cleanly after interpolation so 1-bit stays sharp
            _, canvas = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
            pil_img = Image.fromarray(canvas, mode="L").convert("1")
        else:
            pil_img = Image.fromarray(canvas, mode="L")
    else:
        bgr = resized[:, :, :3] if resized.shape[2] == 4 else resized
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        y_off = (target_h - fit_h) // 2
        x_off = (target_w - fit_w) // 2
        canvas[y_off : y_off + fit_h, x_off : x_off + fit_w] = rgb
        pil_img = Image.fromarray(canvas, mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", dpi=(dpi, dpi), optimize=False, compress_level=3)
    return buf.getvalue()


def build_multipage_pdf(
    page_sources: Sequence[Path | str | np.ndarray],
    output_pdf_path: Path | str,
    page_size: PhysicalPageSize = PhysicalPageSize.A3,
    orientation: PageOrientation = PageOrientation.AUTO,
    dpi: int = TARGET_DPI,
    title: str = "A3 Physical Service Register Digitization",
    progress_callback: Callable[[int, int], None] | None = None,
) -> PdfExportResult:
    """Embed ordered lossless PNG streams into a 1:1 physical-scale multipage PDF.

    Each page is fitted without aspect distortion onto an exact 300 DPI canvas
    (A3: 3508x4961 px / 297x420 mm, A4: 2480x3508 px / 210x297 mm) and written
    via img2pdf with explicit per-page MediaBox dimensions in PDF points.
    """
    if not page_sources:
        raise ValueError("At least one page is required to build a PDF.")

    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoded_pages: list[bytes] = []
    page_sizes_pt: list[tuple[float, float]] = []
    total = len(page_sources)

    for idx, src in enumerate(page_sources, start=1):
        img = _load_image_array(src)
        h, w = img.shape[:2]
        w_mm, h_mm = resolve_page_dimensions_mm(w, h, page_size, orientation)
        png_bytes = _encode_lossless_300dpi_png(img, w_mm, h_mm, dpi=dpi)
        encoded_pages.append(png_bytes)
        page_sizes_pt.append((mm_to_pt(w_mm), mm_to_pt(h_mm)))
        if progress_callback is not None:
            progress_callback(idx, total)

    # Custom img2pdf layout callback matching per-page portrait/landscape MediaBox
    page_iter = iter(page_sizes_pt)

    def _per_page_layout(
        imgwidthpx: float,
        imgheightpx: float,
        ndpi: tuple[float, float],
    ) -> tuple[float, float, float, float]:
        _ = (imgwidthpx, imgheightpx, ndpi)
        w_pt, h_pt = next(page_iter)
        return (w_pt, h_pt, w_pt, h_pt)

    pdf_bytes = img2pdf.convert(
        encoded_pages,
        layout_fun=_per_page_layout,
        title=title,
        creator="A3 Overhead Book Scanner Software",
        producer="img2pdf lossless stream embedder",
    )

    # Atomic write via temporary sibling file so partial exports never corrupt target
    tmp_path = out_path.with_suffix(".pdf.tmp")
    tmp_path.write_bytes(pdf_bytes)
    tmp_path.replace(out_path)

    return PdfExportResult(
        output_path=out_path,
        page_count=total,
        page_size=page_size,
        dpi=dpi,
        file_size_bytes=out_path.stat().st_size,
    )
