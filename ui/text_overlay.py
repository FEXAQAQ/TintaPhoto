"""The texts drawn over the photo (PLAN.md 2.14 TX-13, TX-16, 3.19).

In the text mode a text can be selected, dragged and turned by its handle;
while the photo is edited the texts are only shown, so a click on one goes
to whatever tool is in hand.

Like the watermark this is not a widget: the canvas hands it its painter
and its mouse events, in the canvas's own coordinates, with the rectangle
the photo is drawn in. Where a text goes is worked out by
:mod:`core.text_layers` on the photo's full size frame - the layout the
export uses - and only scaled onto the screen here.

Each text's picture is drawn by the controller in the background. It is
placed by the text as it is now and turned by how far the text has turned
since it was drawn, so a drag or a turn never waits for a new picture.
"""

from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from app.controller import TextPicture, TextPictures
from core import text_layers
from core.text_layers import TextLayer
from ui import theme

#: Room between a text and the outline drawn round it, in screen pixels.
_OUTLINE_GAP = theme.SPACE_XS


class TextOverlay(QObject):
    """The texts on the photo, the selected one's outline, handle and guides."""

    #: The text now selected, by its index, or -1 for none.
    selected_changed = Signal(int)
    #: A text was moved or turned: its index, the text now, and whether the
    #: hand has come off (only then is it worth a step of the history).
    changed = Signal(int, object, bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active = False
        self._shown = False
        self._layers: tuple[TextLayer, ...] = ()
        self._pictures: list[tuple[TextPicture, QImage] | None] = []
        self._frame: tuple[int, int] = (0, 0)
        self._selected = -1
        self._hovered = -1
        #: What the press took hold of: "move" or "turn", and where.
        self._hold: str | None = None
        self._grab = QPointF()
        self._turn_from = 0.0
        self._snapped = (False, False)

    # -- what it shows ---------------------------------------------------

    @property
    def active(self) -> bool:
        """Return whether the texts can be handled: the text mode is open."""
        return self._active

    @property
    def visible(self) -> bool:
        """Return whether the texts are drawn over the photo."""
        return self._active or self._shown

    @property
    def dragging(self) -> bool:
        """Return whether a text is held."""
        return self._hold is not None

    @property
    def selected(self) -> int:
        """Return the selected text's index, or -1."""
        return self._selected

    @property
    def layers(self) -> tuple[TextLayer, ...]:
        """Return the texts as they are placed now."""
        return self._layers

    def set_active(self, active: bool) -> None:
        """Start or stop letting the texts be handled."""
        self._active = active
        self._hold = None
        self._hovered = -1
        if not active:
            self._selected = -1

    def set_shown(self, shown: bool) -> None:
        """Show the texts without letting them be handled (TX-16)."""
        self._shown = shown

    def set_frame(self, frame: tuple[int, int]) -> None:
        """Say how large the photo on screen is at full size."""
        self._frame = frame

    def set_layers(self, layers: tuple[TextLayer, ...]) -> None:
        """Take on the photo's texts; the selection stays if it still exists."""
        self._layers = tuple(layers)
        if self._selected >= len(self._layers):
            self._selected = -1
        if len(self._pictures) > len(self._layers):
            del self._pictures[len(self._layers):]

    def set_pictures(self, pictures: TextPictures) -> None:
        """Take on the texts as the controller drew them."""
        if pictures.frame != self._frame:
            return
        self._pictures = []
        for picture in pictures.pictures:
            if picture is None:
                self._pictures.append(None)
                continue
            rgba = picture.rgba
            image = QImage(
                rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0],
                QImage.Format.Format_RGBA8888_Premultiplied,
            ).copy()
            self._pictures.append((picture, image))

    def take_out(self, index: int) -> None:
        """Remove text *index* with its picture, so the others keep theirs."""
        if not 0 <= index < len(self._layers):
            return
        self._layers = self._layers[:index] + self._layers[index + 1:]
        if index < len(self._pictures):
            del self._pictures[index]
        if self._selected == index:
            self._selected = -1
        elif self._selected > index:
            self._selected -= 1
        self._hovered = -1

    def select(self, index: int) -> None:
        """Select text *index*, or none with -1, and say so."""
        index = index if 0 <= index < len(self._layers) else -1
        if index != self._selected:
            self._selected = index
            self.selected_changed.emit(index)

    # -- where things are ------------------------------------------------

    def _ratio(self, photo: QRectF) -> float:
        return photo.width() / self._frame[0] if self._frame[0] else 1.0

    def _centre(self, index: int, photo: QRectF) -> QPointF:
        x, y = text_layers.centre_point(self._layers[index], self._frame)
        ratio = self._ratio(photo)
        return QPointF(photo.x() + x * ratio, photo.y() + y * ratio)

    def _box(self, index: int, photo: QRectF) -> tuple[float, float] | None:
        """Return the text's box before turning, in screen pixels."""
        if index >= len(self._pictures) or self._pictures[index] is None:
            return None
        picture, _image = self._pictures[index]
        ratio = self._ratio(photo) / picture.scale
        return picture.box[0] * ratio, picture.box[1] * ratio

    def _local(self, index: int, point: QPointF, photo: QRectF) -> QPointF:
        """Return *point* in the text's own turned frame, its centre at 0."""
        offset = point - self._centre(index, photo)
        angle = math.radians(-self._layers[index].rotation)
        cos, sin = math.cos(angle), math.sin(angle)
        return QPointF(offset.x() * cos - offset.y() * sin, offset.x() * sin + offset.y() * cos)

    def _handle(self, index: int, photo: QRectF) -> QPointF | None:
        """Return where the turning handle of text *index* is, in its own frame."""
        box = self._box(index, photo)
        if box is None:
            return None
        radius = theme.TEXT_ROTATE_HANDLE_SIZE / 2
        return QPointF(0.0, -box[1] / 2 - _OUTLINE_GAP - theme.TEXT_ROTATE_HANDLE_GAP - radius)

    def text_at(self, point: QPointF, photo: QRectF) -> int:
        """Return the topmost text under *point*, or -1."""
        for index in range(len(self._layers) - 1, -1, -1):
            box = self._box(index, photo)
            if box is None:
                continue
            local = self._local(index, point, photo)
            if abs(local.x()) <= box[0] / 2 + _OUTLINE_GAP and abs(local.y()) <= box[1] / 2 + _OUTLINE_GAP:
                return index
        return -1

    def over_handle(self, point: QPointF, photo: QRectF) -> bool:
        """Return whether *point* is on the selected text's turning handle."""
        if not self._active or self._selected < 0:
            return False
        handle = self._handle(self._selected, photo)
        if handle is None:
            return False
        local = self._local(self._selected, point, photo)
        reach = theme.TEXT_ROTATE_HANDLE_SIZE / 2 + theme.SPACE_XS
        return math.hypot(local.x() - handle.x(), local.y() - handle.y()) <= reach

    def over(self, point: QPointF, photo: QRectF) -> bool:
        """Return whether a press at *point* would take hold of something."""
        return self._active and (self.over_handle(point, photo) or self.text_at(point, photo) >= 0)

    # -- drawing -----------------------------------------------------------

    def paint(self, painter: QPainter, photo: QRectF) -> None:
        """Draw every text, and the selected one's outline and handle."""
        if not self.visible or photo.isEmpty() or not self._frame[0]:
            return
        painter.save()
        painter.setClipRect(photo)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        ratio = self._ratio(photo)
        for index, layer in enumerate(self._layers):
            if index >= len(self._pictures) or self._pictures[index] is None:
                continue
            picture, image = self._pictures[index]
            scale = ratio / picture.scale
            painter.save()
            painter.translate(self._centre(index, photo))
            painter.rotate(layer.rotation - picture.layer.rotation)
            painter.drawImage(
                QRectF(-picture.anchor[0] * scale, -picture.anchor[1] * scale,
                       image.width() * scale, image.height() * scale),
                image,
            )
            painter.restore()
        painter.restore()
        if not self._active:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if 0 <= self._hovered != self._selected:
            self._paint_outline(painter, photo, self._hovered, Qt.PenStyle.SolidLine, False)
        if self._selected >= 0:
            self._paint_outline(painter, photo, self._selected, Qt.PenStyle.DashLine, True)
        if self._hold == "move":
            self._paint_guides(painter, photo)
        painter.restore()

    def _paint_outline(
        self, painter: QPainter, photo: QRectF, index: int, style: Qt.PenStyle, handle: bool
    ) -> None:
        box = self._box(index, photo)
        if box is None:
            return
        painter.save()
        painter.translate(self._centre(index, photo))
        painter.rotate(self._layers[index].rotation)
        pen = QPen(QColor(theme.TEXT_SECONDARY), theme.BORDER_WIDTH)
        pen.setStyle(style)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        width, height = box[0] + 2 * _OUTLINE_GAP, box[1] + 2 * _OUTLINE_GAP
        painter.drawRect(QRectF(-width / 2, -height / 2, width, height))
        if handle:
            centre = self._handle(index, photo)
            if centre is not None:
                radius = theme.TEXT_ROTATE_HANDLE_SIZE / 2
                painter.setPen(QPen(QColor(theme.TEXT_SECONDARY), theme.BORDER_WIDTH))
                painter.drawLine(QPointF(0, -height / 2), QPointF(0, centre.y() + radius))
                painter.setBrush(QColor(theme.TEXT_PRIMARY))
                painter.drawEllipse(centre, radius, radius)
        painter.restore()

    def _paint_guides(self, painter: QPainter, photo: QRectF) -> None:
        """Draw the middle lines a dragged text was pulled onto (TX-13)."""
        painter.setPen(QPen(QColor(theme.ACCENT), theme.BORDER_WIDTH))
        if self._snapped[0]:
            x = photo.center().x()
            painter.drawLine(QPointF(x, photo.top()), QPointF(x, photo.bottom()))
        if self._snapped[1]:
            y = photo.center().y()
            painter.drawLine(QPointF(photo.left(), y), QPointF(photo.right(), y))

    # -- the pointer -------------------------------------------------------

    def press(self, point: QPointF, photo: QRectF) -> bool:
        """Take hold of the handle or a text; elsewhere, let go of the selection."""
        if not self._active:
            return False
        if self.over_handle(point, photo):
            self._hold = "turn"
            centre = self._centre(self._selected, photo)
            self._turn_from = math.degrees(math.atan2(point.y() - centre.y(), point.x() - centre.x()))
            self._turn_from -= self._layers[self._selected].rotation
            return True
        index = self.text_at(point, photo)
        if index < 0:
            self.select(-1)
            return False
        self.select(index)
        self._hold = "move"
        self._grab = point - self._centre(index, photo)
        self._snapped = (False, False)
        return True

    def move(self, point: QPointF, photo: QRectF, free: bool = False, stepped: bool = False) -> bool:
        """Drag the text held, or light up the one under the pointer.

        *free* (Alt) leaves the middle lines alone; *stepped* (Shift) turns
        in steps of 15 degrees.
        """
        if self._hold is None:
            hovered = self.text_at(point, photo) if self._active else -1
            if hovered != self._hovered:
                self._hovered = hovered
                return True
            return False
        index = self._selected
        layer = self._layers[index]
        if self._hold == "turn":
            centre = self._centre(index, photo)
            angle = math.degrees(math.atan2(point.y() - centre.y(), point.x() - centre.x()))
            degrees = (angle - self._turn_from + 180.0) % 360.0 - 180.0
            if stepped:
                degrees = text_layers.snapped_rotation(degrees)
            moved = replace(layer, rotation=degrees).sane()
        else:
            ratio = self._ratio(photo)
            target = point - self._grab
            centre = ((target.x() - photo.x()) / ratio, (target.y() - photo.y()) / ratio)
            snap = 0.0 if free else text_layers.SNAP_DISTANCE / ratio
            drop = text_layers.from_drop(layer, self._frame, centre, snap)
            self._snapped = (drop.snapped_across, drop.snapped_down)
            moved = drop.layer
        self._replace(index, moved, False)
        return True

    def release(self, _point: QPointF, _photo: QRectF) -> bool:
        """Let go of the text held, which is a step of the history."""
        if self._hold is None:
            return False
        self._hold = None
        self._snapped = (False, False)
        self.changed.emit(self._selected, self._layers[self._selected], True)
        return True

    def double_click(self, point: QPointF, photo: QRectF) -> bool:
        """Turn the selected text upright again from its handle (TX-12)."""
        if not self.over_handle(point, photo):
            return False
        self._replace(self._selected, replace(self._layers[self._selected], rotation=0.0), True)
        return True

    def leave(self) -> None:
        """Nothing is under the pointer any more."""
        self._hovered = -1

    def nudge(self, steps: tuple[int, int], large: bool) -> bool:
        """Move the selected text with the arrow keys (TX-13)."""
        if not self._active or self._selected < 0:
            return False
        layer = text_layers.nudged(self._layers[self._selected], self._frame, steps, large)
        self._replace(self._selected, layer, True)
        return True

    def _replace(self, index: int, layer: TextLayer, final: bool) -> None:
        layers = list(self._layers)
        layers[index] = layer
        self._layers = tuple(layers)
        self.changed.emit(index, layer, final)
