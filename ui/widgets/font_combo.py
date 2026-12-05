"""The text's font menu, each name set in its own font (PLAN.md 3.19).

The names are drawn as small pictures with the same font code the texts on
the photo use, rather than by handing the fonts in ``resources/fonts`` to Qt:
a font Qt knows about joins the fonts it falls back on for the interface's
own Chinese text, and changes how every label is measured. A family whose
files are missing - Microsoft JhengHei on a Windows without it - is listed
but cannot be chosen.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QModelIndex, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QStandardItemModel
from PySide6.QtWidgets import (
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from app.i18n import tr
from core import fonts
from ui import theme
from ui.widgets.combo import ComboBox


@lru_cache(maxsize=64)
def name_picture(
    family: str, text: str, size: int, colour: str, library: fonts.Library
) -> QImage | None:
    """Return *text* drawn in *family* at *size* pixels in *colour*, or ``None``."""
    face = library.face(family, False, False)
    if face is None or not text:
        return None
    font = fonts.load(face.path, size)
    left, top, right, bottom = font.getbbox(text)
    ascent, descent = font.getmetrics() if hasattr(font, "getmetrics") else (size, 0)
    width = max(1, int(right - min(0, left)) + 1)
    height = max(1, ascent + descent, int(bottom - min(0, top)))
    coverage = Image.new("L", (width, height), 0)
    ImageDraw.Draw(coverage).text((-min(0, left), 0), text, fill=255, font=font)
    alpha = np.asarray(coverage, dtype=np.float32) / 255.0
    rgb = QColor(colour)
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    for channel, value in enumerate((rgb.red(), rgb.green(), rgb.blue())):
        pixels[..., channel] = np.round(alpha * value).astype(np.uint8)
    pixels[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
    image = QImage(
        pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGBA8888_Premultiplied
    )
    return image.copy()


class _FontNameDelegate(QStyledItemDelegate):
    """Draws each family's name in its own font, over the usual row."""

    def __init__(self, combo: FontCombo) -> None:
        super().__init__(combo)
        self._combo = combo

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        """Draw the row without its text, then the picture of the name."""
        own = QStyleOptionViewItem(option)
        self.initStyleOption(own, index)
        own.text = ""
        widget = option.widget
        style = widget.style() if widget is not None else self._combo.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, own, painter, widget)
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled) and bool(
            index.flags() & Qt.ItemFlag.ItemIsEnabled
        )
        ratio = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        picture = self._combo.picture(index.row(), enabled, ratio)
        if picture is None:
            super().paint(painter, option, index)
            return
        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, own, widget)
        height = picture.height() / ratio
        top = text_rect.top() + (text_rect.height() - height) / 2
        picture.setDevicePixelRatio(ratio)
        painter.drawImage(QPointF(text_rect.left() + theme.SPACE_XS, top), picture)


class FontCombo(ComboBox):
    """A dropdown of the text fonts."""

    #: The family chosen, one of :data:`core.fonts.FAMILIES`.
    family_chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None, library: fonts.Library | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(theme.BUTTON_HEIGHT)
        self._library = library if library is not None else fonts.Library()
        for family in fonts.FAMILIES:
            self.addItem(tr(f"text.font.{family}"), family)
            if not self._library.available(family):
                model = self.model()
                if isinstance(model, QStandardItemModel):
                    model.item(self.count() - 1).setEnabled(False)
        self.setItemDelegate(_FontNameDelegate(self))
        self.currentIndexChanged.connect(self._on_index)

    @property
    def family(self) -> str:
        """Return the family shown."""
        return str(self.currentData())

    def picture(self, row: int, enabled: bool = True, ratio: float = 1.0) -> QImage | None:
        """Return the name in row *row* drawn in its own font, or ``None``."""
        if not 0 <= row < self.count():
            return None
        colour = theme.TEXT_PRIMARY if enabled else theme.TEXT_TERTIARY
        size = max(1, round(theme.FONT_SIZE_BODY * ratio))
        return name_picture(str(self.itemData(row)), self.itemText(row), size, colour, self._library)

    def set_family(self, family: str) -> None:
        """Show *family*, without saying it was chosen."""
        index = self.findData(family)
        if index < 0:
            return
        blocked = self.blockSignals(True)
        self.setCurrentIndex(index)
        self.blockSignals(blocked)

    def retranslate(self) -> None:
        """Read the names again after a language change."""
        for index in range(self.count()):
            self.setItemText(index, tr(f"text.font.{self.itemData(index)}"))

    def _on_index(self, _index: int) -> None:
        self.family_chosen.emit(self.family)
