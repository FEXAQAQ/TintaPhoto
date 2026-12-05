"""A row of colour swatches with one for a colour of the user's own (PLAN.md 3.19).

The swatches are the picture colours of :mod:`core.text_layers`; the last
square opens the colour dialog and then shows the colour chosen there. The
colour in use is ringed in the accent colour, which PLAN.md 3.4 keeps for
the current state; the others are ringed on hover and press, and every
square is drawn dimmed when the row is disabled. The arrow keys move the
choice while the row has the focus.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QColorDialog, QToolTip, QWidget

from app.i18n import tr
from core import text_layers
from ui import theme

#: The index of the square that opens the colour dialog.
_CUSTOM = len(text_layers.SWATCHES)


class ColorSwatches(QWidget):
    """The swatches, and a square for any other colour."""

    #: The ``#RRGGBB`` colour chosen.
    chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        count = _CUSTOM + 1
        self.setFixedSize(
            count * theme.SWATCH_CELL + (count - 1) * theme.SWATCH_GAP, theme.SWATCH_CELL
        )
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._colour = text_layers.SWATCH_WHITE
        #: The colour of the user's own, once one has been chosen.
        self._custom: str | None = None
        self._hovered: int | None = None
        self._pressed: int | None = None

    # -- what it shows -----------------------------------------------------

    @property
    def colour(self) -> str:
        """Return the colour that is marked."""
        return self._colour

    def set_colour(self, colour: str) -> None:
        """Mark *colour*, without saying it was chosen.

        A colour that is not one of the swatches goes on the last square.
        """
        self._colour = colour.upper()
        if self._colour not in text_layers.SWATCHES:
            self._custom = self._colour
        self.update()

    def _marked(self) -> int:
        if self._colour in text_layers.SWATCHES:
            return text_layers.SWATCHES.index(self._colour)
        return _CUSTOM

    def cell_rect(self, index: int) -> QRectF:
        """Return where square *index* is, counting from the left."""
        step = theme.SWATCH_CELL + theme.SWATCH_GAP
        return QRectF(index * step, 0, theme.SWATCH_CELL, theme.SWATCH_CELL)

    def _cell_at(self, point: QPointF) -> int | None:
        for index in range(_CUSTOM + 1):
            if self.cell_rect(index).contains(point):
                return index
        return None

    def _choose(self, index: int) -> None:
        if index == _CUSTOM:
            start = QColor(self._custom or self._colour)
            picked = QColorDialog.getColor(start, self, tr("text.colour.custom"))
            if not picked.isValid():
                return
            self._custom = picked.name().upper()
            colour = self._custom
        else:
            colour = text_layers.SWATCHES[index]
        self._colour = colour
        self.update()
        self.chosen.emit(colour)

    # -- events --------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        """Draw each square, and its ring: chosen, pressed, hovered or none."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        enabled = self.isEnabled()
        marked = self._marked()
        inset = (theme.SWATCH_CELL - theme.SWATCH_SIZE) / 2
        half = theme.BORDER_WIDTH / 2
        for index in range(_CUSTOM + 1):
            cell = self.cell_rect(index)
            ring = None
            if index == marked:
                ring = theme.ACCENT if enabled else theme.TRACK_HOVER
            elif enabled and index == self._pressed:
                ring = theme.TRACK_PRESSED
            elif enabled and index == self._hovered:
                ring = theme.TRACK_HOVER
            if ring is not None:
                painter.setPen(QPen(QColor(ring), theme.BORDER_WIDTH))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    cell.adjusted(half, half, -half, -half),
                    theme.RADIUS_CHECK_BOX,
                    theme.RADIUS_CHECK_BOX,
                )
            swatch = cell.adjusted(inset, inset, -inset, -inset)
            fill = self._fill(index)
            painter.setPen(QPen(QColor(theme.TRACK_HOVER), theme.BORDER_WIDTH))
            if fill is None:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(swatch, theme.RADIUS_SWATCH, theme.RADIUS_SWATCH)
                self._paint_plus(painter, swatch, enabled)
            else:
                colour = QColor(fill)
                if not enabled:
                    colour = QColor(theme.TRACK)
                painter.setBrush(colour)
                painter.drawRoundedRect(swatch, theme.RADIUS_SWATCH, theme.RADIUS_SWATCH)
        painter.end()

    def _fill(self, index: int) -> str | None:
        if index < _CUSTOM:
            return text_layers.SWATCHES[index]
        return self._custom

    def _paint_plus(self, painter: QPainter, rect: QRectF, enabled: bool) -> None:
        """Draw the plus on the empty square for a colour of one's own."""
        pen = QPen(QColor(theme.TEXT_SECONDARY if enabled else theme.TEXT_TERTIARY))
        pen.setWidthF(theme.ICON_STROKE_WIDTH)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        middle = rect.center()
        reach = rect.width() / 4
        painter.drawLine(QPointF(middle.x() - reach, middle.y()), QPointF(middle.x() + reach, middle.y()))
        painter.drawLine(QPointF(middle.x(), middle.y() - reach), QPointF(middle.x(), middle.y() + reach))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Ring the square under the pointer."""
        hovered = self._cell_at(event.position())
        if hovered != self._hovered:
            self._hovered = hovered
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Nothing is under the pointer any more."""
        super().leaveEvent(event)
        self._hovered = None
        self._pressed = None
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Press a square down."""
        if event.button() is Qt.MouseButton.LeftButton:
            self._pressed = self._cell_at(event.position())
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Choose the square the press started and ended on."""
        if event.button() is not Qt.MouseButton.LeftButton:
            return
        pressed, self._pressed = self._pressed, None
        self.update()
        if pressed is not None and pressed == self._cell_at(event.position()):
            self._choose(pressed)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Move the choice along the row; Enter or Space on the last square opens it."""
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = -1 if key == Qt.Key.Key_Left else 1
            index = min(_CUSTOM - 1, max(0, self._marked() + step))
            if self._marked() == _CUSTOM and step < 0:
                index = _CUSTOM - 1
            self._choose(index)
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._choose(_CUSTOM)
            event.accept()
            return
        super().keyPressEvent(event)

    def event(self, event) -> bool:
        """Name the square under the pointer as its tooltip."""
        if event.type() == event.Type.ToolTip:
            index = self._cell_at(QPointF(event.pos()))
            if index is None:
                QToolTip.hideText()
            else:
                QToolTip.showText(event.globalPos(), tr(f"text.colour.{index}"), self)
            return True
        return super().event(event)
