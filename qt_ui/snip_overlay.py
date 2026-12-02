"""Native PySide6 desktop snip-box region selector and in-place text translation overlay.

Provides:
- Multi-monitor DPI-aware freeze-frame capture & rubber-band selection (SnipSelectorOverlay)
- In-place translated text overlay pinned over the exact selected region (DesktopSpatialResultOverlay)
  with bilingual hover tooltip, original/translated toggle, copy-all, drag/pin (up to 3), and Esc close
- DesktopSnipManager coordinating selection, background OCR+translation, and overlay lifecycle
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, QObject, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QPushButton, QWidget

from desktop_snip import translate_desktop_snip

MAX_PINNED_SNIPS = 3
TOOLBAR_HEIGHT = 34
TOOLBAR_GAP = 6


def _qpixmap_to_pil(pixmap: QPixmap) -> Image.Image:
    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    width, height = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    raw = bytes(ptr[: width * height * 4])
    return Image.frombytes("RGBA", (width, height), raw, "raw", "RGBA").convert("RGB")


@dataclass
class ScreenCapture:
    """Single-screen native-DPI frozen screenshot."""

    screen: object
    geometry: QRect
    pixmap: QPixmap
    dpr: float

    def crop_pil(self, local_rect: QRect) -> Image.Image:
        """Crop exact physical pixels for a screen-local logical rect."""
        sel = local_rect.normalized()
        scale_x = self.pixmap.width() / max(1.0, float(self.geometry.width()))
        scale_y = self.pixmap.height() / max(1.0, float(self.geometry.height()))
        x = max(0, min(self.pixmap.width() - 1, int(round(sel.x() * scale_x))))
        y = max(0, min(self.pixmap.height() - 1, int(round(sel.y() * scale_y))))
        w = max(1, min(self.pixmap.width() - x, int(round(sel.width() * scale_x))))
        h = max(1, min(self.pixmap.height() - y, int(round(sel.height() * scale_y))))
        return _qpixmap_to_pil(self.pixmap.copy(x, y, w, h))


@dataclass
class VirtualDesktopCapture:
    """Frozen multi-monitor screenshot indexed by screen geometry."""

    virtual_rect: QRect
    canvas: QPixmap
    screen_shots: list[tuple[QRect, QPixmap, float]]
    per_screen: list[ScreenCapture]

    def crop_pil(self, logical_rect: QRect) -> Image.Image:
        """Crop exact pixels for a logical desktop rect across 1+ monitors."""
        sel = logical_rect.normalized()
        for sc in self.per_screen:
            if sc.geometry.contains(sel):
                return sc.crop_pil(sel.translated(-sc.geometry.topLeft()))
        for geo, shot, dpr in self.screen_shots:
            if geo.contains(sel):
                x = max(0, int(round((sel.x() - geo.x()) * dpr)))
                y = max(0, int(round((sel.y() - geo.y()) * dpr)))
                w = max(1, min(shot.width() - x, int(round(sel.width() * dpr))))
                h = max(1, min(shot.height() - y, int(round(sel.height() * dpr))))
                return _qpixmap_to_pil(shot.copy(x, y, w, h))

        rel = sel.translated(-self.virtual_rect.topLeft())
        x = max(0, min(self.canvas.width() - 1, rel.x()))
        y = max(0, min(self.canvas.height() - 1, rel.y()))
        w = max(1, min(self.canvas.width() - x, rel.width()))
        h = max(1, min(self.canvas.height() - y, rel.height()))
        return _qpixmap_to_pil(self.canvas.copy(x, y, w, h))


def capture_virtual_desktop() -> Optional[VirtualDesktopCapture]:
    """Grab all connected monitors into per-screen native-DPI captures."""
    screens = QGuiApplication.screens()
    if not screens:
        return None
    virtual_rect = QRect()
    shots: list[tuple[QRect, QPixmap, float]] = []
    per_screen: list[ScreenCapture] = []
    for screen in screens:
        geo = screen.geometry()
        virtual_rect = virtual_rect.united(geo)
        shot = screen.grabWindow(0)
        dpr = float(shot.devicePixelRatio() or screen.devicePixelRatio() or 1.0)
        shots.append((geo, shot, dpr))
        per_screen.append(ScreenCapture(screen=screen, geometry=geo, pixmap=shot, dpr=dpr))

    canvas = QPixmap(max(1, virtual_rect.width()), max(1, virtual_rect.height()))
    canvas.fill(QColor(10, 14, 20))
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    for geo, shot, _dpr in shots:
        target = QRect(geo.x() - virtual_rect.x(), geo.y() - virtual_rect.y(), geo.width(), geo.height())
        painter.drawPixmap(target, shot)
    painter.end()
    return VirtualDesktopCapture(
        virtual_rect=virtual_rect,
        canvas=canvas,
        screen_shots=shots,
        per_screen=per_screen,
    )


class SnipSelectorOverlay(QWidget):
    """Per-screen native-DPI fullscreen freeze-frame rubber-band selection overlay."""

    region_selected = Signal(QRect, object)  # (logical global QRect, PIL.Image)
    cancelled = Signal()

    def __init__(self, screen_capture: ScreenCapture, *, show_hint: bool = True):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self._capture = screen_capture
        self._show_hint = show_hint
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._dragging = False

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(screen_capture.geometry)

    def show_on_screen(self) -> None:
        """Bind explicitly to target QScreen before showing so mixed-DPI monitors never clip."""
        geo = self._capture.geometry
        self.setGeometry(geo)
        self.winId()
        handle = self.windowHandle()
        if handle is not None and self._capture.screen is not None:
            try:
                handle.setScreen(self._capture.screen)
            except Exception:
                pass
        self.setGeometry(geo)
        self.show()
        # Re-apply exact screen geometry after show() to override any Windows WM_DPICHANGED clamp
        if self.geometry() != geo:
            self.setGeometry(geo)

    def _selection_local_rect(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(self.rect(), self._capture.pixmap)

        sel = self._selection_local_rect()
        scrim = QColor(8, 12, 18, 138)
        if not sel.isNull() and sel.width() > 1 and sel.height() > 1:
            outer = QPainterPath()
            outer.addRect(QRectF(self.rect()))
            inner = QPainterPath()
            inner.addRect(QRectF(sel))
            painter.fillPath(outer.subtracted(inner), scrim)

            painter.setPen(QPen(QColor(52, 211, 153), 2))
            painter.drawRect(sel)

            # Dimension badge above or inside selection box
            dim_text = f"{sel.width()} × {sel.height()}"
            font = QFont("Microsoft YaHei UI", 10, QFont.Weight.DemiBold)
            painter.setFont(font)
            fm = QFontMetrics(font)
            tw = fm.horizontalAdvance(dim_text) + 18
            th = fm.height() + 8
            bx = max(8, min(self.width() - tw - 8, sel.left()))
            by = sel.top() - th - 8 if sel.top() >= th + 12 else sel.top() + 8
            badge_rect = QRectF(bx, by, tw, th)
            painter.setBrush(QColor(13, 18, 26, 232))
            painter.setPen(QPen(QColor(52, 211, 153, 190), 1))
            painter.drawRoundedRect(badge_rect, 6, 6)
            painter.setPen(QColor(248, 250, 252))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, dim_text)
        else:
            painter.fillRect(self.rect(), scrim)
            if self._show_hint:
                hint = "拖拽左键框选要翻译的区域  ·  右键或 Esc 取消"
                font = QFont("Microsoft YaHei UI", 11, QFont.Weight.DemiBold)
                painter.setFont(font)
                fm = QFontMetrics(font)
                tw = fm.horizontalAdvance(hint) + 34
                th = fm.height() + 18
                center = self.rect().center()
                pill = QRectF(center.x() - tw / 2, max(28, center.y() - 180), tw, th)
                painter.setBrush(QColor(13, 18, 26, 230))
                painter.setPen(QPen(QColor(255, 255, 255, 42), 1))
                painter.drawRoundedRect(pill, th / 2, th / 2)
                painter.setPen(QColor(248, 250, 252))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, hint)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        self._current = event.position().toPoint()
        local_sel = self._selection_local_rect()
        if local_sel.width() < 8 or local_sel.height() < 8:
            self.cancelled.emit()
            return
        global_sel = local_sel.translated(self._capture.geometry.topLeft())
        cropped = self._capture.crop_pil(local_sel)
        self.region_selected.emit(global_sel, cropped)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            return
        super().keyPressEvent(event)


def _fit_font_size(text: str, rect: QRectF, family: str = "Microsoft YaHei UI") -> tuple[QFont, int]:
    """Compute crisp bold font size fitting text neatly inside rect."""
    max_w = max(12.0, rect.width() - 10.0)
    max_h = max(12.0, rect.height() - 6.0)
    size = max(9, min(38, int(round(max_h * 0.56))))
    while size > 9:
        font = QFont(family, size, QFont.Weight.DemiBold)
        fm = QFontMetrics(font)
        bound = fm.boundingRect(QRect(0, 0, int(max_w), 10000), Qt.TextFlag.TextWordWrap, text)
        if bound.height() <= max_h and bound.width() <= max_w + 4:
            return font, size
        size -= 1
    return QFont(family, 9, QFont.Weight.DemiBold), 9


class DesktopBilingualTooltip(QWidget):
    """Input-transparent detail window owned by its result overlay."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._sections = []
        self._badge_font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)

    def show_for(self, block: dict, anchor: QRect) -> None:
        screen = QGuiApplication.screenAt(anchor.center()) or self.screen()
        area = screen.availableGeometry()
        pad = 14
        flags = Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextWrapAnywhere
        self._sections = []
        width = min(440, area.width())
        body_width = max(1, width - 2 * pad)
        content_width = 64
        y = pad
        for field, label, color, weight in (
            ("original", "原文", "#38BDF8", QFont.Weight.Normal),
            ("translated", "译文", "#34D399", QFont.Weight.DemiBold),
        ):
            font = QFont("Microsoft YaHei UI", 11, weight)
            metrics = QFontMetrics(font)
            text = str(block.get(field) or "—")
            bounds = metrics.boundingRect(QRect(0, 0, body_width, 10000), flags, text)
            badge_height = QFontMetrics(self._badge_font).height() + 4
            max_height = max(metrics.height(), (area.height() - 2 * pad - 32) // 2 - badge_height)
            height = min(max_height, bounds.height())
            self._sections.append((label, color, y, badge_height, text, font, height, flags))
            content_width = max(content_width, bounds.width())
            y += badge_height + 5 + height + 16
        self.resize(min(width, content_width + 2 * pad), min(area.height(), y - 16 + pad))
        x = anchor.center().x() - self.width() // 2
        above = anchor.top() - area.top()
        below = area.bottom() - anchor.bottom()
        y = (anchor.top() - 8 - self.height() if above >= self.height() + 8 or above > below
             else anchor.bottom() + 8)
        self.move(max(area.left(), min(x, area.right() + 1 - self.width())),
                  max(area.top(), min(y, area.bottom() + 1 - self.height())))
        self.update()
        self.show()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(52, 211, 153, 175), 1.25))
        painter.setBrush(QColor(13, 18, 26, 245))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 12, 12)
        for index, (label, color, y, badge_height, text, font, height, flags) in enumerate(self._sections):
            if index:
                painter.setPen(QColor("#3D4A5B"))
                painter.drawLine(14, y - 8, self.width() - 14, y - 8)
            painter.setFont(self._badge_font)
            badge = QRect(14, y, QFontMetrics(self._badge_font).horizontalAdvance(label) + 16, badge_height)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(badge, badge_height / 2, badge_height / 2)
            painter.setPen(QColor("#0D121A"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)
            painter.setFont(font)
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(QRect(14, badge.bottom() + 6, self.width() - 28, height), flags, text)
        painter.end()


class DesktopSpatialResultOverlay(QWidget):
    """Transparent always-on-top overlay rendering translated text blocks directly over source text."""

    closed = Signal(object)

    def __init__(self, region_rect: QRect):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMouseTracking(True)

        self._tooltip = DesktopBilingualTooltip(self)
        self._region_size = region_rect.size()
        self._blocks: list[dict] = []
        self._status_text: str = "识别翻译中…"
        self._is_error: bool = False
        self._show_original: bool = False
        self._hover_index: Optional[int] = None
        self._drag_offset: Optional[QPoint] = None
        self._copied_timer = QTimer(self)
        self._copied_timer.setSingleShot(True)
        self._copied_timer.timeout.connect(self._reset_copy_label)

        # Leave a clean strip above the selection box for the compact floating toolbar
        toolbar_top = region_rect.top() >= TOOLBAR_HEIGHT + TOOLBAR_GAP + 4
        self._toolbar_on_top = toolbar_top
        total_w = max(region_rect.width(), 220)
        total_h = region_rect.height() + TOOLBAR_HEIGHT + TOOLBAR_GAP
        win_x = region_rect.left()
        win_y = region_rect.top() - (TOOLBAR_HEIGHT + TOOLBAR_GAP) if toolbar_top else region_rect.top()
        self._content_offset_y = (TOOLBAR_HEIGHT + TOOLBAR_GAP) if toolbar_top else 0
        self.setGeometry(win_x, win_y, total_w, total_h)

        self._build_toolbar()

    def _build_toolbar(self) -> None:
        self._toolbar = QFrame(self)
        self._toolbar.setObjectName("snipToolbar")
        layout = QHBoxLayout(self._toolbar)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(4)

        self._btn_toggle = QPushButton("原文", self._toolbar)
        self._btn_toggle.setObjectName("snipBtn")
        self._btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_toggle.clicked.connect(self.toggle_original)

        self._btn_copy = QPushButton("复制", self._toolbar)
        self._btn_copy.setObjectName("snipBtn")
        self._btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_copy.clicked.connect(self.copy_all_text)

        self._btn_close = QPushButton("×", self._toolbar)
        self._btn_close.setObjectName("snipCloseBtn")
        self._btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close.clicked.connect(self.close)

        layout.addWidget(self._btn_toggle)
        layout.addWidget(self._btn_copy)
        layout.addWidget(self._btn_close)

        self._toolbar.setStyleSheet("""
            #snipToolbar {
                background: rgba(13, 18, 26, 232);
                border: 1px solid rgba(255, 255, 255, 38);
                border-radius: 14px;
            }
            #snipBtn, #snipCloseBtn {
                background: transparent;
                color: #E2E8F0;
                border: none;
                border-radius: 9px;
                padding: 3px 9px;
                font-family: "Microsoft YaHei UI";
                font-size: 12px;
                font-weight: 600;
            }
            #snipBtn:hover {
                background: rgba(52, 211, 153, 46);
                color: #F8FAFC;
            }
            #snipCloseBtn:hover {
                background: rgba(248, 113, 113, 60);
                color: #FFFFFF;
            }
        """)
        self._toolbar.adjustSize()
        ty = 0 if self._toolbar_on_top else self._region_size.height() + TOOLBAR_GAP
        tx = max(0, min(self.width() - self._toolbar.width(), self._region_size.width() - self._toolbar.width()))
        self._toolbar.move(tx, ty)

    @property
    def blocks(self) -> list[dict]:
        return list(self._blocks)

    @property
    def show_original(self) -> bool:
        return self._show_original

    def set_result(self, payload: dict) -> None:
        self._clear_hover()
        if not payload or not payload.get("success"):
            self._blocks = []
            self._is_error = True
            self._status_text = str((payload or {}).get("message") or "截屏翻译失败")
        else:
            self._blocks = list(payload.get("blocks") or [])
            self._is_error = False
            self._status_text = "" if self._blocks else "未识别到文本"
        self.update()

    def toggle_original(self) -> None:
        self._show_original = not self._show_original
        self._btn_toggle.setText("译文" if self._show_original else "原文")
        self.update()

    def copy_all_text(self) -> str:
        field = "original" if self._show_original else "translated"
        text = "\n".join(str(b.get(field) or "").strip() for b in self._blocks if b.get(field))
        if text:
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(text)
            self._btn_copy.setText("已复制")
            self._copied_timer.start(1400)
        return text

    def _reset_copy_label(self) -> None:
        self._btn_copy.setText("复制")

    def _content_rect(self) -> QRectF:
        return QRectF(0, self._content_offset_y, self._region_size.width(), self._region_size.height())

    def _block_rect(self, block: dict) -> QRectF:
        quad = block.get("quad") or [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        xs = [float(p[0]) for p in quad]
        ys = [float(p[1]) for p in quad]
        cw = float(self._region_size.width())
        ch = float(self._region_size.height())
        x0 = max(0.0, min(cw - 16.0, min(xs) * cw))
        y0 = max(0.0, min(ch - 16.0, min(ys) * ch))
        x1 = max(x0 + 20.0, min(cw, max(xs) * cw))
        y1 = max(y0 + 18.0, min(ch, max(ys) * ch))
        return QRectF(x0, self._content_offset_y + y0, x1 - x0, y1 - y0)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        content = self._content_rect()
        # Subtle emerald frame marking the active translated region
        painter.setPen(QPen(QColor(52, 211, 153, 150), 1.5))
        painter.setBrush(QColor(13, 18, 26, 26))
        painter.drawRoundedRect(content.adjusted(1, 1, -1, -1), 10, 10)

        if self._status_text:
            font = QFont("Microsoft YaHei UI", 11, QFont.Weight.DemiBold)
            painter.setFont(font)
            fm = QFontMetrics(font)
            tw = min(content.width() - 16, fm.horizontalAdvance(self._status_text) + 32)
            th = fm.height() + 18
            pill = QRectF(
                content.center().x() - tw / 2,
                content.center().y() - th / 2,
                tw,
                th,
            )
            painter.setBrush(QColor(13, 18, 26, 232))
            border = QColor(248, 113, 113, 210) if self._is_error else QColor(52, 211, 153, 190)
            painter.setPen(QPen(border, 1.5))
            painter.drawRoundedRect(pill, 12, 12)
            painter.setPen(QColor(254, 226, 226) if self._is_error else QColor(248, 250, 252))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._status_text)
            painter.end()
            return

        # Draw each translated block directly over its corresponding source box
        for idx, block in enumerate(self._blocks):
            rect = self._block_rect(block)
            hovered = idx == self._hover_index
            text = str(block.get("original" if self._show_original else "translated") or "").strip()
            if not text:
                continue
            bg = QColor(21, 28, 40, 240) if hovered else QColor(13, 18, 26, 224)
            border = QColor("#34D399") if hovered else QColor("#3D4A5B")
            radius = min(10.0, rect.height() * 0.28)
            painter.setBrush(bg)
            painter.setPen(QPen(border, 2.0 if hovered else 1.2))
            painter.drawRoundedRect(rect, radius, radius)

            font, _ = _fit_font_size(text, rect)
            painter.setFont(font)
            painter.setPen(QColor(248, 250, 252))
            painter.drawText(
                rect.adjusted(5, 2, -5, -2),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                text,
            )

        painter.end()

    def _clear_hover(self) -> None:
        self._tooltip.hide()
        if self._hover_index is not None:
            self._hover_index = None
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            return
        pos = event.position()
        hovered = None
        for idx, block in enumerate(self._blocks):
            if self._block_rect(block).adjusted(-4, -4, 4, 4).contains(pos):
                hovered = idx
                break
        if hovered != self._hover_index:
            self._hover_index = hovered
            if hovered is None:
                self._tooltip.hide()
            else:
                block = self._blocks[hovered]
                anchor = self._block_rect(block).toAlignedRect()
                anchor.moveTopLeft(self.mapToGlobal(anchor.topLeft()))
                self._tooltip.show_for(block, anchor)
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._clear_hover()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._clear_hover()
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.RightButton:
            self.close()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, _event) -> None:  # noqa: N802
        self.close()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._clear_hover()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._clear_hover()
        self.closed.emit(self)
        super().closeEvent(event)


class DesktopSnipManager(QObject):
    """Coordinates desktop snip selection, background OCR+translation, and pinned result overlays."""

    _result_ready = Signal(object, dict)

    def __init__(self, runtime_provider: Callable[[], object], parent: Optional[QObject] = None):
        super().__init__(parent)
        self._runtime_provider = runtime_provider
        self._selectors: list[SnipSelectorOverlay] = []
        self._selector: Optional[SnipSelectorOverlay] = None
        self._overlays: list[DesktopSpatialResultOverlay] = []
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="desktop-snip")
        self._result_ready.connect(self._apply_result)

    def _close_selectors(self) -> None:
        selectors = list(self._selectors)
        self._selectors.clear()
        self._selector = None
        for sel in selectors:
            try:
                sel.close()
            except Exception:
                pass

    def trigger_snip(self) -> bool:
        if self._selectors:
            for sel in self._selectors:
                sel.raise_()
            if self._selector is not None:
                self._selector.activateWindow()
            return True
        capture = capture_virtual_desktop()
        if capture is None or not capture.per_screen:
            return False
        cursor_pos = QCursor.pos()
        active_selector: Optional[SnipSelectorOverlay] = None
        for sc in capture.per_screen:
            is_cursor_screen = sc.geometry.contains(cursor_pos)
            selector = SnipSelectorOverlay(sc, show_hint=is_cursor_screen or len(capture.per_screen) == 1)
            selector.region_selected.connect(self._on_region_selected)
            selector.cancelled.connect(self._on_selector_closed)
            self._selectors.append(selector)
            selector.show_on_screen()
            selector.raise_()
            if is_cursor_screen or active_selector is None:
                active_selector = selector
        self._selector = active_selector
        if active_selector is not None:
            active_selector.raise_()
            active_selector.activateWindow()
        return True

    def _on_selector_closed(self, *_args) -> None:
        self._close_selectors()

    def _on_region_selected(self, region_rect: QRect, pil_image: Image.Image) -> None:
        self._close_selectors()
        while len(self._overlays) >= MAX_PINNED_SNIPS:
            oldest = self._overlays.pop(0)
            try:
                oldest.close()
            except Exception:
                pass
        overlay = DesktopSpatialResultOverlay(region_rect)
        overlay.closed.connect(self._on_overlay_closed)
        self._overlays.append(overlay)
        overlay.show()
        overlay.raise_()

        def _work():
            runtime = self._runtime_provider()
            payload = translate_desktop_snip(pil_image, runtime)
            self._result_ready.emit(overlay, payload)

        self._executor.submit(_work)

    def _apply_result(self, overlay: DesktopSpatialResultOverlay, payload: dict) -> None:
        if overlay in self._overlays:
            overlay.set_result(payload)

    def _on_overlay_closed(self, overlay: DesktopSpatialResultOverlay) -> None:
        if overlay in self._overlays:
            self._overlays.remove(overlay)

    def close_all(self) -> None:
        self._close_selectors()
        for overlay in list(self._overlays):
            try:
                overlay.close()
            except Exception:
                pass
        self._overlays.clear()
        self._executor.shutdown(wait=False)
