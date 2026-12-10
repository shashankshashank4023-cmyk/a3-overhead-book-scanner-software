# A3 Physical Service Register Digitizer (4K UVC Desktop Workstation)

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![Qt 6 / PySide6](https://img.shields.io/badge/GUI-PySide6%20%2F%20Qt%206-41CD52)
![OpenCV](https://img.shields.io/badge/CV-OpenCV%204.10%2B-5C3EE8)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A production-ready Windows 10/11 PySide6 desktop application for digitizing physical A3 service registers and open two-page ledger spreads using an overhead-mounted 4K USB UVC webcam.

![Workstation GUI Preview](docs/gui_preview.png)

### Key Capabilities
- **4K MJPG UVC Hardware Pipeline**: Dynamic DirectShow enumeration (`pygrabber`), `MJPG` FOURCC negotiation before `3840×2160 @ 30fps`, single-owner UVC focus/exposure thread dispatch, and lock-free `LatestFrameSlot`.
- **Automatic A3 Boundary & Spine Detection**: Multi-stage CIE LAB + morphological closing + border-chroma segmentation, Huber sub-pixel corner refinement, and luminance-valley book gutter detection.
- **Interactive Precision Canvas**: Draggable 4-corner handles with a live `3.5×` zoomed magnifier loupe, horizontal center book-split line with gutter shadow trim preview, and `Live Filter Preview (P)`.
- **Archival Flat-Field Illumination & Filters**: Downscaled LAB background surface normalization preserving ink/stamps, **Archival Color**, **Clean Grayscale**, and vectorized **Sauvola Adaptive B&W**.
- **Crash-Safe Session & 1:1 Physical PDF Export**: WAL-mode SQLite + lossless PNG storage with drag-reorderable filmstrip, group-aware Undo, and `300 DPI` lossless `img2pdf` export mapped to exact `A3` (`297×420 mm`) or `A4` (`210×297 mm`) MediaBox dimensions.

---

## 1. Repository Structure

| File | Responsibility |
| :--- | :--- |
| `main.py` | Application entry point, High-DPI policy, logging setup, and Qt event loop startup. |
| `camera_manager.py` | Dynamic Windows DirectShow UVC enumeration (`pygrabber`), 4K MJPG FOURCC negotiation, dedicated capture `QThread`, lock-free `LatestFrameSlot`, and single-owner UVC property dispatch. |
| `vision_processor.py` | Multi-stage A3 boundary detection, sub-pixel corner refinement, 4-point homography warp, CIE LAB flat-field illumination normalization, Sauvola adaptive B&W / Grayscale / Archival Color enhancement, and luminance-valley book spine detection & splitting. |
| `session_manager.py` | Crash-safe WAL-mode SQLite + lossless PNG intermediate page storage with sequential ordering, drag/button reordering, group-aware Undo, and page deletion. |
| `pdf_builder.py` | Lossless `img2pdf` stream embedding mapped to exact 1:1 physical ISO 216 dimensions (`A3: 297 × 420 mm`, `A4: 210 × 297 mm`) at `300 DPI`. |
| `interactive_canvas.py` | Hardware-accelerated `QGraphicsView` canvas with detected boundary polygon, 4 constant-screen-size draggable corner handles with a live `3.5×` zoomed precision loupe, and draggable center book-split guide. |
| `main_window.py` | Ergonomic operator workstation GUI with live telemetry HUD, UVC hardware sliders, Single/Spread mode toggles, background `QThread` capture/export workers, and bottom thumbnail filmstrip. |
| `test_suite.py` | Automated `pytest` verification suite covering corner accuracy, illumination flattening, enhancement modes, book spread splitting, crash recovery, PDF MediaBox/stream checks, and Qt canvas behavior. |
| `requirements.txt` | Strictly pinned minimum versions for Windows 10/11 runtime, testing, and PyInstaller packaging. |

---

## 2. Architecture Overview

### A. Zero-Freeze Threading & Lock-Free Buffering

To guarantee a smooth 30 FPS live preview while processing 4K (`3840 × 2160`) frames on background workers:

1. **Hardware Capture Thread (`CameraCaptureThread`)**:
   - Owns `cv2.VideoCapture` exclusively.
   - Publishes immutable `FramePacket` objects into `LatestFrameSlot`, backed by CPython's atomic `collections.deque(maxlen=1)`. The capture loop never acquires Python locks held by UI or CV threads.
   - Drains UVC hardware control updates (`autofocus`, `focus`, `auto_exposure`, `exposure`) from a `queue.SimpleQueue` on every iteration so `IAMCameraControl` / `IAMVideoProcAmp` COM calls never collide cross-thread with `cap.read()`.
2. **Preview & Detection Thread (`PreviewPipelineWorker`)**:
   - Polls `LatestFrameSlot` at ~32 Hz, skips duplicate `frame_id`s, runs downscaled (`768px`) A3 boundary detection + `CornerSmoother` EMA stabilization (plus downscaled book-spine estimation in Open Spread mode), and emits a lightweight `QImage` (`Format_BGR888`, capped at `1920px` width for live display while mapping into `3840 × 2160` scene coordinates).
   - Pauses cleanly when the operator clicks **Freeze & Adjust (`F`)**, which loads the native 4K frame (`1:1` scene pixels) for pixel-exact corner/split placement under the `3.5×` zoomed loupe.
3. **Background Capture & PDF Workers (`CaptureProcessingThread`, `PdfExportThread`)**:
   - Pressing `Space` clones the latest 4K frame and runs full-resolution corner refinement, 4-point perspective warp, flat-field illumination flattening, enhancement filtering, spine splitting, and lossless PNG + SQLite WAL persistence completely off the UI thread.

### B. USB UVC 4K MJPG Negotiation & Driver Quirks

Many 4K USB webcams default to uncompressed `YUY2` when resolution is requested first, capping USB 3.0 UVC bandwidth to ~5–10 FPS or dropping to 1080p. `CameraCaptureThread._negotiate_4k_mjpg` prevents this by:
1. Setting `CAP_PROP_BUFFERSIZE = 1` to eliminate stale driver buffer lag.
2. Setting `CAP_PROP_FOURCC = cv2.VideoWriter_fourcc(*"MJPG")` **prior** to `CAP_PROP_FRAME_WIDTH = 3840`, `CAP_PROP_FRAME_HEIGHT = 2160`, and `CAP_PROP_FPS = 30`.
3. Falling back automatically from `CAP_DSHOW` to `CAP_MSMF` if DirectShow cannot negotiate 4K on a given camera driver.
4. Probing driver auto-exposure flag conventions (`1.0 / 0.0` vs `0.75 / 0.25` vs `3.0 / 1.0`) and disabling unsupported UI sliders automatically.

### C. Computer Vision Math

1. **Multi-Stage A3 Boundary Detection (`detect_document_corners`)**:
   - Converts preview frame to **CIE LAB**, applies **CLAHE** to `L` for shadow resilience, and applies **morphological closing** (`MORPH_CLOSE`, elliptical kernel ~`2.2%` of short edge) to erase dark internal ledger gridlines, printed column borders, and handwriting while keeping the paper plateau intact.
   - Combines three complementary segmentation maps: adaptive Canny edges on closed `L`, Otsu luminance mask, and a **border-background LAB Euclidean distance map** (separating cream/ivory paper from beige/wood desks even when luminance contrast is low).
   - Scores convex quadrilateral candidates using interior angle rectangularity ($\approx 90^\circ$), A3/spread aspect ratio ($\approx \sqrt{2} \approx 1.414$), area fraction, edge gradient support, and interior-vs-exterior luminance contrast.
   - On full-res capture, `_refine_corners_subpixel` samples local edge normals along each side, fits Huber-weighted lines (`cv2.fitLine`), and intersects adjacent sides within a tight trust radius.
2. **Flat-Field Illumination Normalization (`normalize_illumination`)**:
   - Estimates the smooth paper illumination envelope $B(x, y)$ on a downscaled `L` channel via morphological dilation + Gaussian smoothing (excluding dark ink/stamps from the background surface), then divides $L_{\text{norm}} = \text{clip}((L / B) \cdot L_{\text{target}}, 0, 255)$ while stabilizing uneven lamp color-temperature drift in `A`/`B` channels only on background paper weights.
3. **Enhancement Modes (`enhance_document`)**:
   - **Archival Color**: Illumination-balanced color + subtle unsharp masking.
   - **Clean Grayscale**: Luminance normalization + edge-preserving bilateral denoising + percentile contrast stretch.
   - **High-Contrast B&W**: Vectorized $O(1)$ box-filter **Sauvola adaptive thresholding** ($T = \mu \cdot [1 + k(\sigma / 128 - 1)]$) with blank-margin speckle suppression.
4. **Open-Book Spine Gutter Detection (`detect_book_spine` & `split_spread`)**:
   - Computes column-wise median luminance across the vertical middle `[12%, 88%]` of the warped spread (median rejects horizontal ruled lines), detects the valley depth against a wide Gaussian envelope weighted by a central Gaussian prior, and splits cleanly with configurable `gutter_trim_px`.

---

## 3. Running from Source (Windows 10/11)

```powershell
# Using uv (recommended) or python -m venv
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt

# Launch workstation GUI
python main.py

# Run automated verification suite
pytest -v test_suite.py
```

---

## 4. Windows 10/11 Standalone Packaging (`PyInstaller`)

Run inside the activated `.venv` on Windows 10/11 to produce a self-contained `.exe` bundle:

```powershell
pyinstaller `
  --noconfirm `
  --clean `
  --windowed `
  --onefile `
  --name "A3RegisterScanner" `
  --collect-submodules pygrabber `
  --collect-submodules comtypes `
  --hidden-import img2pdf `
  --hidden-import pymupdf `
  main.py
```

The standalone executable will be generated at `dist\A3RegisterScanner.exe`.

> **Packaging Tip:** For fastest cold-start times on workstation PCs, omit `--onefile` (using `--onedir` default) and zip or wrap `dist\A3RegisterScanner\` with Inno Setup.
