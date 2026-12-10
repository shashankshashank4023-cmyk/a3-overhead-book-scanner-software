"""Crash-safe SQLite + lossless PNG session manager for scanned register pages.

Persists every captured page immediately to disk as a lossless PNG along with a
filmstrip thumbnail, tracked in a WAL-mode SQLite database so sudden restarts
or crashes preserve the ordered digitization session.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from vision_processor import EnhancementMode, ScanMode, to_display_bgr


def default_session_root() -> Path:
    """Return the default per-user local application data directory for sessions."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data) / "A3RegisterScanner" / "sessions"
    else:
        base = Path.home() / ".a3_register_scanner" / "sessions"
    return base / "active_session"


@dataclass(frozen=True, slots=True)
class SessionPage:
    """Metadata for a single persisted page in the active digitization session."""

    page_id: str
    capture_group_id: str
    seq_order: int
    file_path: Path
    thumb_path: Path
    scan_mode: ScanMode
    enhancement_mode: EnhancementMode
    page_side: str  # "single" | "left" | "right"
    width_px: int
    height_px: int
    created_at: str


class SessionManager:
    """Crash-safe SQLite + lossless PNG store for sequential register pages."""

    THUMB_MAX_HEIGHT = 220

    def __init__(self, session_dir: Path | str | None = None) -> None:
        self.session_dir = (
            Path(session_dir) if session_dir is not None else default_session_root()
        )
        self.pages_dir = self.session_dir / "pages"
        self.thumbs_dir = self.session_dir / "thumbs"
        self.db_path = self.session_dir / "session.db"

        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level="DEFERRED",
        )
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        """Initialize WAL-mode SQLite schema for crash-safe persistence."""
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pages (
                    page_id TEXT PRIMARY KEY,
                    capture_group_id TEXT NOT NULL,
                    seq_order INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    thumb_path TEXT NOT NULL,
                    scan_mode TEXT NOT NULL,
                    enhancement_mode TEXT NOT NULL,
                    page_side TEXT NOT NULL,
                    width_px INTEGER NOT NULL,
                    height_px INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS capture_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    capture_group_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        self._conn.close()

    def _write_page_files(
        self, page_id: str, image: np.ndarray
    ) -> tuple[Path, Path, int, int]:
        """Write lossless PNG and filmstrip thumbnail atomically."""
        h, w = image.shape[:2]
        page_path = self.pages_dir / f"{page_id}.png"
        thumb_path = self.thumbs_dir / f"{page_id}_thumb.png"

        tmp_page = self.pages_dir / f".tmp_{page_id}.png"
        ok = cv2.imwrite(
            str(tmp_page), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )
        if not ok:
            raise OSError(f"Failed to write lossless page PNG: {page_path}")
        # Write via temp path with .png suffix already recognized by OpenCV imwrite
        tmp_page.replace(page_path)

        display_bgr = to_display_bgr(image)
        scale = min(1.0, float(self.THUMB_MAX_HEIGHT) / float(max(h, 1)))
        tw = max(16, int(round(w * scale)))
        th = max(16, int(round(h * scale)))
        thumb = cv2.resize(display_bgr, (tw, th), interpolation=cv2.INTER_AREA)

        tmp_thumb = self.thumbs_dir / f".tmp_{page_id}_thumb.png"
        ok_t = cv2.imwrite(str(tmp_thumb), thumb, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok_t:
            raise OSError(f"Failed to write thumbnail PNG: {thumb_path}")
        tmp_thumb.replace(thumb_path)

        return page_path, thumb_path, w, h

    def list_pages(self) -> list[SessionPage]:
        """Return all active pages in sequential order."""
        rows = self._conn.execute(
            """
            SELECT page_id, capture_group_id, seq_order, file_path, thumb_path,
                   scan_mode, enhancement_mode, page_side, width_px, height_px,
                   created_at
            FROM pages
            ORDER BY seq_order ASC;
            """
        ).fetchall()

        pages: list[SessionPage] = []
        for row in rows:
            file_p = Path(row["file_path"])
            thumb_p = Path(row["thumb_path"])
            if not file_p.is_file():
                continue
            pages.append(
                SessionPage(
                    page_id=str(row["page_id"]),
                    capture_group_id=str(row["capture_group_id"]),
                    seq_order=int(row["seq_order"]),
                    file_path=file_p,
                    thumb_path=thumb_p,
                    scan_mode=ScanMode(str(row["scan_mode"])),
                    enhancement_mode=EnhancementMode(str(row["enhancement_mode"])),
                    page_side=str(row["page_side"]),
                    width_px=int(row["width_px"]),
                    height_px=int(row["height_px"]),
                    created_at=str(row["created_at"]),
                )
            )
        return pages

    def _next_seq_order(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq_order), 0) AS max_seq FROM pages;"
        ).fetchone()
        return int(row["max_seq"]) + 1

    def add_capture_pages(
        self,
        images_with_sides: Sequence[tuple[np.ndarray, str]],
        scan_mode: ScanMode,
        enhancement_mode: EnhancementMode,
    ) -> list[SessionPage]:
        """Persist 1 (Single A3) or 2 (Left + Right Spread) pages in one capture group."""
        if not images_with_sides:
            raise ValueError("No page images provided.")

        group_id = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        next_seq = self._next_seq_order()

        created_pages: list[SessionPage] = []
        for idx, (img, side) in enumerate(images_with_sides):
            page_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
            file_p, thumb_p, w, h = self._write_page_files(page_id, img)
            created_pages.append(
                SessionPage(
                    page_id=page_id,
                    capture_group_id=group_id,
                    seq_order=next_seq + idx,
                    file_path=file_p,
                    thumb_path=thumb_p,
                    scan_mode=scan_mode,
                    enhancement_mode=enhancement_mode,
                    page_side=side,
                    width_px=w,
                    height_px=h,
                    created_at=now_iso,
                )
            )

        with self._conn:
            for p in created_pages:
                self._conn.execute(
                    """
                    INSERT INTO pages (
                        page_id, capture_group_id, seq_order, file_path, thumb_path,
                        scan_mode, enhancement_mode, page_side, width_px, height_px,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        p.page_id,
                        p.capture_group_id,
                        p.seq_order,
                        str(p.file_path),
                        str(p.thumb_path),
                        p.scan_mode.value,
                        p.enhancement_mode.value,
                        p.page_side,
                        p.width_px,
                        p.height_px,
                        p.created_at,
                    ),
                )
            self._conn.execute(
                "INSERT INTO capture_history (capture_group_id, created_at) VALUES (?, ?);",
                (group_id, now_iso),
            )

        return created_pages

    def _resequence_unlocked(self) -> None:
        """Re-assign sequential 1..N order to remaining pages."""
        rows = self._conn.execute(
            "SELECT page_id FROM pages ORDER BY seq_order ASC;"
        ).fetchall()
        for seq, row in enumerate(rows, start=1):
            self._conn.execute(
                "UPDATE pages SET seq_order = ? WHERE page_id = ?;",
                (seq, row["page_id"]),
            )

    def _delete_files_safe(self, paths: Sequence[Path]) -> None:
        for p in paths:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    def undo_last_capture(self) -> list[str]:
        """Remove all pages belonging to the most recent capture group."""
        hist_row = self._conn.execute(
            """
            SELECT history_id, capture_group_id
            FROM capture_history
            ORDER BY history_id DESC
            LIMIT 1;
            """
        ).fetchone()
        if hist_row is None:
            return []

        history_id = int(hist_row["history_id"])
        group_id = str(hist_row["capture_group_id"])

        page_rows = self._conn.execute(
            "SELECT page_id, file_path, thumb_path FROM pages WHERE capture_group_id = ?;",
            (group_id,),
        ).fetchall()
        removed_ids = [str(r["page_id"]) for r in page_rows]
        files_to_delete = [
            Path(p)
            for r in page_rows
            for p in (str(r["file_path"]), str(r["thumb_path"]))
        ]

        with self._conn:
            self._conn.execute(
                "DELETE FROM pages WHERE capture_group_id = ?;", (group_id,)
            )
            self._conn.execute(
                "DELETE FROM capture_history WHERE history_id = ?;", (history_id,)
            )
            self._resequence_unlocked()

        self._delete_files_safe(files_to_delete)
        return removed_ids

    def remove_page(self, page_id: str) -> bool:
        """Remove a specific page by ID and re-sequence remaining pages."""
        row = self._conn.execute(
            "SELECT file_path, thumb_path FROM pages WHERE page_id = ?;", (page_id,)
        ).fetchone()
        if row is None:
            return False

        files_to_delete = [Path(str(row["file_path"])), Path(str(row["thumb_path"]))]
        with self._conn:
            self._conn.execute("DELETE FROM pages WHERE page_id = ?;", (page_id,))
            self._resequence_unlocked()

        self._delete_files_safe(files_to_delete)
        return True

    def reorder_pages(self, ordered_page_ids: Sequence[str]) -> None:
        """Persist an explicit page ordering from the UI filmstrip."""
        existing = {p.page_id for p in self.list_pages()}
        filtered = [pid for pid in ordered_page_ids if pid in existing]
        missing = [p.page_id for p in self.list_pages() if p.page_id not in filtered]
        final_order = filtered + missing

        with self._conn:
            for seq, pid in enumerate(final_order, start=1):
                self._conn.execute(
                    "UPDATE pages SET seq_order = ? WHERE page_id = ?;",
                    (seq, pid),
                )

    def move_page(self, page_id: str, delta: int) -> bool:
        """Shift a page earlier (delta < 0) or later (delta > 0) in sequence."""
        pages = self.list_pages()
        ids = [p.page_id for p in pages]
        if page_id not in ids:
            return False
        idx = ids.index(page_id)
        new_idx = max(0, min(len(ids) - 1, idx + delta))
        if new_idx == idx:
            return False
        ids.insert(new_idx, ids.pop(idx))
        self.reorder_pages(ids)
        return True

    def clear_session(self) -> None:
        """Delete all pages and history from the active session."""
        rows = self._conn.execute(
            "SELECT file_path, thumb_path FROM pages;"
        ).fetchall()
        files = [
            Path(p)
            for r in rows
            for p in (str(r["file_path"]), str(r["thumb_path"]))
        ]
        with self._conn:
            self._conn.execute("DELETE FROM pages;")
            self._conn.execute("DELETE FROM capture_history;")
        self._delete_files_safe(files)
