"""Interactive Qt 6 QGraphicsView canvas for A3 corner & book-spine adjustment.

Features:
- Smooth display of live 30 FPS camera frames or frozen full-res 4K frames.
- Detected A3 boundary quadrilateral overlay with automatic vs. manual state.
- 4 draggable corner handles (ItemIgnoresTransformations for crisp sizing at 4K)
  with a live 3.5x zoomed magnifier loupe + precision crosshair during drag.
- Interactive vertical book-binding split guide with gutter-trim band for
  Open Two-Page Spread Mode, draggable horizontally before or after capture.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsObject,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QStyleOptionGraphicsItem,
    QWidget,
)

from vision_processor import ScanMode, default_fallback_corners, order_quad_points


class CornerHandleItem(QGraphicsObject):
    """Draggable corner vertex handle rendered at constant screen-space size."""

    moved = Signal(int, QPointF)
    drag_started = Signal(int, QPointF)
    drag_finished = Signal(int)

    def __init__(self, index: int, parent: QGraphicsItem | None = None) -> None:
        super().__init__(parent)
        self.index = index
        self._hovered = False
        self._dragging = False
        self._bounds = QRectF(0, 0, 1920, 1080)

        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setZValue(30)

    def set_scene_bounds(self, width: float, height: float) -> None:
        self._bounds = QRectF(0.0, 0.0, max(1.0, width - 1.0), max(1.0, height - 1.0))

    def boundingRect(self) -> QRectF:
        return QRectF(-16.0, -16.0, 32.0, 32.0)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addEllipse(QRectF(-15.0, -15.0, 30.0, 30.0))
        return path

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        _ = (option, widget)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._dragging:
            fill = QColor(255, 179, 0, 220)
            ring = QColor(255, 255, 255, 255)
        elif self._hovered:
            fill = QColor(0, 229, 255, 220)
            ring = QColor(255, 255, 255, 255)
        else:
            fill = QColor(15, 23, 42, 200)
            ring = QColor(0, 229, 255, 240)

        painter.setPen(QPen(ring, 2.2))
        painter.setBrush(QBrush(fill))
        painter.drawEllipse(QPointF(0.0, 0.0), 8.5, 8.5)

        # Inner crosshair dot
        painter.setPen(QPen(QColor(255, 255, 255), 1.4))
        painter.drawLine(QPointF(-4.0, 0.0), QPointF(4.0, 0.0))
        painter.drawLine(QPointF(0.0, -4.0), QPointF(0.0, 4.0))

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.update()
            self.drag_started.emit(self.index, self.pos())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging:
            sp = event.scenePos()
            clamped = QPointF(
                max(self._bounds.left(), min(self._bounds.right(), sp.x())),
                max(self._bounds.top(), min(self._bounds.bottom(), sp.y())),
            )
            self.setPos(clamped)
            self.moved.emit(self.index, clamped)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()
            self.drag_finished.emit(self.index)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class SplitHandleItem(QGraphicsObject):
    """Draggable center-gutter grab handle for Open Two-Page Spread Mode."""

    dragged_to_scene = Signal(QPointF)

    def __init__(self, parent: QGraphicsItem | None = None) -> None:
        super().__init__(parent)
        self._hovered = False
        self._dragging = False
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setZValue(32)

    def boundingRect(self) -> QRectF:
        return QRectF(-16.0, -22.0, 32.0, 44.0)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        _ = (option, widget)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bg = QColor(255, 179, 0, 235) if (self._dragging or self._hovered) else QColor(14, 165, 233, 225)
        painter.setPen(QPen(QColor(255, 255, 255), 1.8))
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(QRectF(-11.0, -17.0, 22.0, 34.0), 6.0, 6.0)

        # Vertical grip bars
        painter.setPen(QPen(QColor(15, 23, 42), 1.8))
        painter.drawLine(QPointF(-3.0, -8.0), QPointF(-3.0, 8.0))
        painter.drawLine(QPointF(3.0, -8.0), QPointF(3.0, 8.0))

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging:
            self.dragged_to_scene.emit(event.scenePos())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class InteractiveDocumentCanvas(QGraphicsView):
    """QGraphicsView workspace rendering camera frames, A3 corners, loupe, and book split."""

    cornersChanged = Signal(object)  # np.ndarray (4, 2) float32
    manualOverrideChanged = Signal(bool)
    splitRatioChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QBrush(QColor("#0F1216")))

        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setZValue(0)
        self._scene.addItem(self._pixmap_item)

        self._quad_poly = QGraphicsPolygonItem()
        self._quad_poly.setZValue(10)
        self._scene.addItem(self._quad_poly)

        # Open-book spine split overlay items
        self._trim_band_poly = QGraphicsPolygonItem()
        self._trim_band_poly.setZValue(14)
        self._trim_band_poly.setPen(QPen(Qt.PenStyle.NoPen))
        self._trim_band_poly.setBrush(QBrush(QColor(245, 158, 11, 55)))
        self._scene.addItem(self._trim_band_poly)

        self._split_line = QGraphicsLineItem()
        self._split_line.setZValue(15)
        split_pen = QPen(QColor(255, 193, 7), 2.5, Qt.PenStyle.DashLine)
        split_pen.setCosmetic(True)
        self._split_line.setPen(split_pen)
        self._scene.addItem(self._split_line)

        self._split_handle = SplitHandleItem()
        self._split_handle.dragged_to_scene.connect(self._on_split_handle_dragged)
        self._scene.addItem(self._split_handle)

        # Four corner handles
        self._handles: list[CornerHandleItem] = []
        for idx in range(4):
            h = CornerHandleItem(idx)
            h.drag_started.connect(self._on_handle_drag_started)
            h.moved.connect(self._on_handle_moved)
            h.drag_finished.connect(self._on_handle_drag_finished)
            self._scene.addItem(h)
            self._handles.append(h)

        # State
        self._frame_w = 1920
        self._frame_h = 1080
        self._current_qimage: QImage | None = None
        self._corners = default_fallback_corners(self._frame_w, self._frame_h)
        self._detected = False
        self._manual_corners = False
        self._scan_mode = ScanMode.SINGLE_A3
        self._split_ratio = 0.5
        self._manual_split = False
        self._gutter_trim_px = 12
        self._user_zoomed = False
        self._has_frame = False

        # Zoomed precision loupe state
        self._loupe_active = False
        self._loupe_corner_idx = 0
        self._loupe_scene_pos = QPointF(0.0, 0.0)

        self._update_overlay_visibility(False)
        self._refresh_geometry()

    @property
    def corners(self) -> np.ndarray:
        return self._corners.copy()

    @property
    def manual_corners_active(self) -> bool:
        return self._manual_corners

    @property
    def split_ratio(self) -> float:
        return self._split_ratio

    @property
    def manual_split_active(self) -> bool:
        return self._manual_split

    def set_scan_mode(self, mode: ScanMode) -> None:
        self._scan_mode = mode
        if mode == ScanMode.SINGLE_A3:
            self._manual_split = False
        self._refresh_geometry()

    def set_gutter_trim_px(self, trim_px: int) -> None:
        self._gutter_trim_px = max(0, int(trim_px))
        self._refresh_geometry()

    def set_quad_overlay_visible(self, visible: bool) -> None:
        """Show or hide the 4-corner perspective polygon (e.g. during warped filter preview)."""
        self._quad_poly.setVisible(visible and self._has_frame)
        for h in self._handles:
            h.setVisible(visible and self._has_frame)

    def reset_manual_override(self) -> None:
        """Clear manual corner and split overrides so auto-detection resumes."""
        was_manual = self._manual_corners
        self._manual_corners = False
        self._manual_split = False
        if was_manual:
            self.manualOverrideChanged.emit(False)
        self._refresh_geometry()

    def set_split_ratio(self, ratio: float, from_user: bool = False) -> None:
        clamped = float(max(0.15, min(0.85, ratio)))
        if from_user:
            self._manual_split = True
        self._split_ratio = clamped
        self._refresh_geometry()
        if from_user:
            self.splitRatioChanged.emit(self._split_ratio)

    def set_corners(self, corners: np.ndarray, detected: bool, from_user: bool = False) -> None:
        self._corners = order_quad_points(corners)
        self._detected = detected
        if from_user and not self._manual_corners:
            self._manual_corners = True
            self.manualOverrideChanged.emit(True)
        self._refresh_geometry()

    def update_frame(
        self,
        qimage: QImage,
        scene_width: int,
        scene_height: int,
        corners: np.ndarray | None = None,
        detected: bool = False,
        auto_split_ratio: float | None = None,
    ) -> None:
        """Update displayed frame and optional auto-detected overlays."""
        size_changed = (
            not self._has_frame
            or scene_width != self._frame_w
            or scene_height != self._frame_h
        )
        self._frame_w = max(1, scene_width)
        self._frame_h = max(1, scene_height)
        self._current_qimage = qimage

        pixmap = QPixmap.fromImage(qimage)
        self._pixmap_item.setPixmap(pixmap)
        # Scale display pixmap to match native camera scene coordinate space
        sx = float(self._frame_w) / float(max(1, qimage.width()))
        sy = float(self._frame_h) / float(max(1, qimage.height()))
        self._pixmap_item.setTransform(QTransform.fromScale(sx, sy))

        self._scene.setSceneRect(0.0, 0.0, float(self._frame_w), float(self._frame_h))
        for h in self._handles:
            h.set_scene_bounds(float(self._frame_w), float(self._frame_h))

        if not self._has_frame:
            self._has_frame = True
            self._update_overlay_visibility(True)

        if corners is not None and not self._manual_corners:
            self._corners = order_quad_points(corners)
            self._detected = detected

        if (
            auto_split_ratio is not None
            and self._scan_mode == ScanMode.OPEN_SPREAD
            and not self._manual_split
        ):
            self._split_ratio = float(max(0.15, min(0.85, auto_split_ratio)))

        self._refresh_geometry()

        if size_changed and not self._user_zoomed:
            self.fit_to_view()

    def clear_frame(self) -> None:
        """Reset canvas when no camera stream is active."""
        self._has_frame = False
        self._current_qimage = None
        self._pixmap_item.setPixmap(QPixmap())
        self._update_overlay_visibility(False)

    def fit_to_view(self) -> None:
        """Reset zoom and fit the active frame cleanly inside the viewport."""
        self._user_zoomed = False
        if self._has_frame:
            self.fitInView(
                QRectF(0.0, 0.0, float(self._frame_w), float(self._frame_h)),
                Qt.AspectRatioMode.KeepAspectRatio,
            )

    def _update_overlay_visibility(self, visible: bool) -> None:
        self._quad_poly.setVisible(visible)
        for h in self._handles:
            h.setVisible(visible)
        show_split = visible and (self._scan_mode == ScanMode.OPEN_SPREAD)
        self._split_line.setVisible(show_split)
        self._split_handle.setVisible(show_split)
        self._trim_band_poly.setVisible(show_split and self._gutter_trim_px > 0)

    def _refresh_geometry(self) -> None:
        """Synchronize polygon, corner handles, and book-split guide geometry."""
        if not self._has_frame:
            return

        poly = QPolygonF([QPointF(float(x), float(y)) for x, y in self._corners])
        self._quad_poly.setPolygon(poly)

        if self._manual_corners:
            stroke = QColor(255, 179, 0, 240)
            fill = QColor(255, 179, 0, 26)
            style = Qt.PenStyle.SolidLine
        elif self._detected:
            stroke = QColor(0, 229, 255, 240)
            fill = QColor(0, 229, 255, 24)
            style = Qt.PenStyle.SolidLine
        else:
            stroke = QColor(148, 163, 184, 190)
            fill = QColor(148, 163, 184, 14)
            style = Qt.PenStyle.DashLine

        pen = QPen(stroke, 2.5, style)
        pen.setCosmetic(True)
        self._quad_poly.setPen(pen)
        self._quad_poly.setBrush(QBrush(fill))

        for idx, handle in enumerate(self._handles):
            handle.setPos(float(self._corners[idx, 0]), float(self._corners[idx, 1]))

        show_split = self._scan_mode == ScanMode.OPEN_SPREAD
        self._split_line.setVisible(show_split)
        self._split_handle.setVisible(show_split)
        self._trim_band_poly.setVisible(show_split and self._gutter_trim_px > 0)

        if show_split:
            tl, tr, br, bl = self._corners
            p_top = tl + self._split_ratio * (tr - tl)
            p_bot = bl + self._split_ratio * (br - bl)
            self._split_line.setLine(
                float(p_top[0]), float(p_top[1]), float(p_bot[0]), float(p_bot[1])
            )
            mid = 0.5 * (p_top + p_bot)
            self._split_handle.setPos(float(mid[0]), float(mid[1]))

            if self._gutter_trim_px > 0:
                # Project gutter trim width along top and bottom quad edges
                top_vec = tr - tl
                top_len = max(float(np.linalg.norm(top_vec)), 1.0)
                bot_vec = br - bl
                bot_len = max(float(np.linalg.norm(bot_vec)), 1.0)

                dt = (float(self._gutter_trim_px) / top_len) * top_vec
                db = (float(self._gutter_trim_px) / bot_len) * bot_vec

                band_poly = QPolygonF(
                    [
                        QPointF(float(p_top[0] - dt[0]), float(p_top[1] - dt[1])),
                        QPointF(float(p_top[0] + dt[0]), float(p_top[1] + dt[1])),
                        QPointF(float(p_bot[0] + db[0]), float(p_bot[1] + db[1])),
                        QPointF(float(p_bot[0] - db[0]), float(p_bot[1] - db[1])),
                    ]
                )
                self._trim_band_poly.setPolygon(band_poly)

    def _on_handle_drag_started(self, index: int, scene_pos: QPointF) -> None:
        self._loupe_active = True
        self._loupe_corner_idx = index
        self._loupe_scene_pos = scene_pos
        if not self._manual_corners:
            self._manual_corners = True
            self.manualOverrideChanged.emit(True)
        self.viewport().update()

    def _on_handle_moved(self, index: int, scene_pos: QPointF) -> None:
        self._corners[index, 0] = float(scene_pos.x())
        self._corners[index, 1] = float(scene_pos.y())
        self._loupe_scene_pos = scene_pos
        self._refresh_geometry()
        self.cornersChanged.emit(self._corners.copy())
        self.viewport().update()

    def _on_handle_drag_finished(self, index: int) -> None:
        _ = index
        self._loupe_active = False
        self._corners = order_quad_points(self._corners)
        self._refresh_geometry()
        self.cornersChanged.emit(self._corners.copy())
        self.viewport().update()

    def _on_split_handle_dragged(self, scene_pos: QPointF) -> None:
        tl, tr, br, bl = self._corners
        mid_left = 0.5 * (tl + bl)
        mid_right = 0.5 * (tr + br)
        axis = mid_right - mid_left
        axis_len_sq = float(np.dot(axis, axis))
        if axis_len_sq < 1.0:
            return
        pt = np.array([float(scene_pos.x()), float(scene_pos.y())], dtype=np.float32)
        ratio = float(np.dot(pt - mid_left, axis) / axis_len_sq)
        self.set_split_ratio(ratio, from_user=True)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        """Render the 3.5x precision magnifier loupe when dragging a corner handle."""
        super().drawForeground(painter, rect)
        if not self._loupe_active or self._current_qimage is None:
            return

        vp = self.viewport()
        vw, vh = vp.width(), vp.height()
        loupe_size = 164
        margin = 16

        # Place loupe opposite the cursor's side so it never obscures the corner
        cursor_vp = self.mapFromScene(self._loupe_scene_pos)
        if cursor_vp.x() > vw * 0.5:
            lx = margin
        else:
            lx = max(margin, vw - loupe_size - margin)
        ly = margin

        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Map scene coordinate to underlying QImage pixel coordinate
        img_w = self._current_qimage.width()
        img_h = self._current_qimage.height()
        ix = (self._loupe_scene_pos.x() / float(max(1, self._frame_w))) * img_w
        iy = (self._loupe_scene_pos.y() / float(max(1, self._frame_h))) * img_h

        zoom = 3.5
        half_crop = (loupe_size / (2.0 * zoom))
        src_rect = QRectF(
            ix - half_crop,
            iy - half_crop,
            2.0 * half_crop,
            2.0 * half_crop,
        )
        dst_rect = QRectF(float(lx), float(ly), float(loupe_size), float(loupe_size))

        # Clip to rounded loupe frame
        clip_path = QPainterPath()
        clip_path.addRoundedRect(dst_rect, 12.0, 12.0)
        painter.setClipPath(clip_path)
        painter.fillRect(dst_rect, QColor("#0B0E14"))
        painter.drawImage(dst_rect, self._current_qimage, src_rect)

        # Precision crosshair inside loupe
        cx = lx + loupe_size / 2.0
        cy = ly + loupe_size / 2.0
        painter.setPen(QPen(QColor(0, 229, 255, 220), 1.2))
        painter.drawLine(QPointF(lx, cy), QPointF(lx + loupe_size, cy))
        painter.drawLine(QPointF(cx, ly), QPointF(cx, ly + loupe_size))
        painter.setPen(QPen(QColor(255, 179, 0, 255), 1.6))
        painter.drawEllipse(QPointF(cx, cy), 6.0, 6.0)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(255, 179, 0), 2.2))
        painter.drawRoundedRect(dst_rect, 12.0, 12.0)

        # Coordinate readout pill
        labels = ("TL", "TR", "BR", "BL")
        coord_text = (
            f"{labels[self._loupe_corner_idx]} "
            f"({int(round(self._loupe_scene_pos.x()))}, "
            f"{int(round(self._loupe_scene_pos.y()))})"
        )
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        label_rect = QRectF(float(lx), float(ly + loupe_size + 4), float(loupe_size), 22.0)
        painter.fillRect(label_rect, QColor(15, 23, 42, 220))
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, coord_text)
        painter.restore()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._has_frame:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self._user_zoomed = True
        self.scale(factor, factor)
        event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._has_frame and not self._user_zoomed:
            self.fit_to_view()
