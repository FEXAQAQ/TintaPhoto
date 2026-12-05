"""The right hand panel while text is being put on the photo (PLAN.md 3.19).

Takes the inspector's place, at the same width and in the same style, as the
watermark's panel does: a bar naming the mode, the buttons that add and
delete a text, a group for the words and the type, one each for the colour,
the outline, the shadow and the arc and turn, and an action row along the
bottom. It shows the text selected on the photo; with none selected the
groups are disabled and a line says how to select one.

The panel only says what was chosen: the window hands it to the controller,
which keeps the texts with the photo.
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QTextOption
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QVBoxLayout, QWidget

from app.i18n import tr
from core import text_layers
from core.text_layers import TextLayer
from ui import theme
from ui.watermark_panel import StyleToggle
from ui.widgets.buttons import TextButton, tooltip
from ui.widgets.color_swatches import ColorSwatches
from ui.widgets.focus import ring_on_keyboard_only
from ui.widgets.font_combo import FontCombo
from ui.widgets.group import ControlGroup
from ui.widgets.region import styled_background
from ui.widgets.scroll import scrolled
from ui.widgets.segmented import Segmented
from ui.widgets.slider_row import SliderRow, SliderSpec
from ui.widgets.text import TranslatedLabel

#: How long typing has to pause before the words count as one step that can
#: be undone (TX-14), in milliseconds.
TYPING_PAUSE_MS = 1000
#: Lines of text the field shows before it scrolls.
_FIELD_LINES = 3


def _spec(
    name: str,
    minimum: float,
    maximum: float,
    default: float,
    decimals: int = 0,
    signed: bool = False,
    suffix: str = "",
) -> SliderSpec:
    return SliderSpec(
        name=name,
        label_key=f"text.{name}",
        minimum=float(minimum),
        maximum=float(maximum),
        default=float(default),
        decimals=decimals,
        signed=signed,
        fill_from=None if signed else float(minimum),
        suffix=suffix,
    )


def slider_specs() -> dict[str, SliderSpec]:
    """Return every slider of the panel, by the layer field it sets (TX-07 to TX-12)."""
    default = TextLayer()
    return {
        "size": _spec("size", text_layers.SIZE_MIN, text_layers.SIZE_MAX, default.size,
                      text_layers.SIZE_DECIMALS),
        "line_spacing": _spec("line_spacing", text_layers.LINE_SPACING_MIN,
                              text_layers.LINE_SPACING_MAX, default.line_spacing,
                              text_layers.LINE_SPACING_DECIMALS),
        "tracking": _spec("tracking", text_layers.TRACKING_MIN, text_layers.TRACKING_MAX,
                          default.tracking, signed=True),
        "opacity": _spec("opacity", text_layers.OPACITY_MIN, text_layers.OPACITY_MAX,
                         default.opacity),
        "outline": _spec("outline", 0, text_layers.OUTLINE_MAX, default.outline),
        "shadow": _spec("shadow", 0, text_layers.SHADOW_MAX, default.shadow),
        "shadow_distance": _spec("shadow_distance", 0, text_layers.SHADOW_DISTANCE_MAX,
                                 default.shadow_distance),
        "shadow_angle": _spec("shadow_angle", 0, text_layers.SHADOW_ANGLE_MAX,
                              default.shadow_angle, suffix="°"),
        "shadow_softness": _spec("shadow_softness", 0, text_layers.SHADOW_SOFTNESS_MAX,
                                 default.shadow_softness),
        "arc": _spec("arc", -text_layers.ARC_LIMIT, text_layers.ARC_LIMIT, default.arc,
                     signed=True),
        "rotation": _spec("rotation", -text_layers.ROTATION_LIMIT, text_layers.ROTATION_LIMIT,
                          default.rotation, text_layers.ROTATION_DECIMALS, signed=True, suffix="°"),
    }


#: Which group each slider is in, in the order they are shown.
_GROUPS: dict[str, tuple[str, ...]] = {
    "type": ("size", "line_spacing", "tracking"),
    "colour": ("opacity",),
    "outline": ("outline",),
    "shadow": ("shadow", "shadow_distance", "shadow_angle", "shadow_softness"),
    "shape": ("arc", "rotation"),
}


class TextField(QPlainTextEdit):
    """The words of the selected text: several lines, at most TEXT_MAX_LENGTH."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        ring_on_keyboard_only(self)
        self.setTabChangesFocus(True)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        line = QFontMetrics(self.font()).lineSpacing()
        padding = 2 * (theme.SPACE_SM + theme.BORDER_WIDTH)
        height = _FIELD_LINES * line + padding
        self.setFixedHeight(height + (-height) % 4)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Leaving the field ends a step of typing (TX-14)."""
        super().focusOutEvent(event)
        parent = self.parent()
        while parent is not None and not isinstance(parent, TextPanel):
            parent = parent.parent()
        if parent is not None:
            parent.finish_typing()


class TextPanel(QWidget):
    """The selected text's words and look, in the inspector's place."""

    #: The selected text as the controls now describe it, and whether this
    #: is the end of a change (a release, a click, a pause in typing) that
    #: is worth a step of the history.
    layer_changed = Signal(object, bool)
    #: The "add text" button.
    add_requested = Signal()
    #: The "delete" button.
    delete_requested = Signal()
    #: Back to editing.
    leave_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        styled_background(self, "TextPanel")
        self.setFixedWidth(theme.PANEL_WIDTH)
        self._layer: TextLayer | None = None
        self._typing = False
        self._typing_timer = QTimer(self)
        self._typing_timer.setSingleShot(True)
        self._typing_timer.setInterval(TYPING_PAUSE_MS)
        self._typing_timer.timeout.connect(self.finish_typing)
        self.sliders: dict[str, SliderRow] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_title())

        content = QWidget(self)
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_buttons(content))
        self._groups = [
            self._build_type_group(content),
            self._build_colour_group(content),
            self._build_outline_group(content),
            self._build_shadow_group(content),
            self._build_shape_group(content),
        ]
        for group in self._groups:
            body.addWidget(group)
        for group in self._groups[2:]:
            group.set_open(False)
        body.addStretch(1)
        outer.addWidget(scrolled(content, "TabPage", self), 1)
        outer.addWidget(self._build_action_row())

        self.set_layer(None, 0)

    # -- building --------------------------------------------------------

    def _build_title(self) -> QWidget:
        """The bar along the top, where the tab strip is when editing."""
        bar = QWidget(self)
        styled_background(bar, "TabBar")
        bar.setFixedHeight(theme.TAB_BAR_HEIGHT)
        row = QHBoxLayout(bar)
        row.setContentsMargins(theme.PANEL_PADDING, 0, theme.PANEL_PADDING, 0)
        row.addWidget(TranslatedLabel("text.title", bar))
        row.addStretch(1)
        return bar

    def _build_buttons(self, parent: QWidget) -> QWidget:
        """Add and delete: first, since they decide what the rest is about."""
        holder = QWidget(parent)
        row = QHBoxLayout(holder)
        row.setContentsMargins(
            theme.PANEL_PADDING, theme.SPACE_MD, theme.PANEL_PADDING, theme.SPACE_MD
        )
        row.setSpacing(theme.SPACE_SM)
        self.add_button = TextButton("text.add", holder)
        self.add_button.clicked.connect(self.add_requested.emit)
        row.addWidget(self.add_button, 1)
        self.delete_button = TextButton("text.delete", holder)
        self.delete_button.setToolTip(tooltip("text.delete", "shortcut.text_delete"))
        self.delete_button.clicked.connect(self.delete_requested.emit)
        row.addWidget(self.delete_button, 1)
        return holder

    def _labelled(self, group: ControlGroup, label_key: str) -> QHBoxLayout:
        """Start a row whose name sits in the fixed column on the left."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(theme.SPACE_SM)
        label = TranslatedLabel(label_key, group)
        label.setProperty("role", "secondary")
        label.setFixedWidth(theme.DIALOG_LABEL_WIDTH)
        row.addWidget(label)
        group.add_layout(row)
        return row

    def _add_sliders(self, group: ControlGroup, names: tuple[str, ...]) -> None:
        specs = slider_specs()
        for name in names:
            slider = SliderRow(specs[name], group)
            slider.value_changed.connect(self._on_slider)
            group.add_row(slider)
            self.sliders[name] = slider

    def _build_type_group(self, parent: QWidget) -> ControlGroup:
        """The words and the type (TX-04 to TX-07)."""
        group = ControlGroup("text.group.text", parent=parent, foldable=False)
        self.text_field = TextField(group)
        self.text_field.textChanged.connect(self._on_typed)
        group.add_row(self.text_field)
        self.hint_label = TranslatedLabel("text.none_selected", group)
        self.hint_label.setProperty("role", "caption")
        self.hint_label.setWordWrap(True)
        group.add_row(self.hint_label)

        self.font_combo = FontCombo(group)
        self.font_combo.family_chosen.connect(lambda _family: self._changed(True))
        self._labelled(group, "text.font").addWidget(self.font_combo, 1)

        style = self._labelled(group, "text.style")
        self.bold_button = StyleToggle(
            "text.bold_mark", "text.bold", f"font-weight: {theme.FONT_WEIGHT_TITLE};", group
        )
        self.italic_button = StyleToggle("text.italic_mark", "text.italic", "font-style: italic;", group)
        for button in (self.bold_button, self.italic_button):
            button.clicked.connect(lambda _checked: self._changed(True))
            style.addWidget(button)
        style.addStretch(1)
        self.align_choice = Segmented(
            [(align, f"text.align.{align}") for align in text_layers.ALIGNS], group
        )
        self.align_choice.chosen.connect(lambda _value: self._changed(True))
        self._labelled(group, "text.align").addWidget(self.align_choice, 1)

        self._add_sliders(group, _GROUPS["type"])
        self.missing_label = TranslatedLabel("text.missing_glyphs", group)
        self.missing_label.setProperty("role", "caption")
        self.missing_label.setWordWrap(True)
        self.missing_label.hide()
        group.add_row(self.missing_label)
        return group

    def _build_colour_group(self, parent: QWidget) -> ControlGroup:
        """The colour and how much it covers (TX-08)."""
        group = ControlGroup("text.group.colour", parent=parent)
        self.colour_swatches = ColorSwatches(group)
        self.colour_swatches.chosen.connect(lambda _colour: self._changed(True))
        group.add_row(self.colour_swatches)
        self._add_sliders(group, _GROUPS["colour"])
        return group

    def _build_outline_group(self, parent: QWidget) -> ControlGroup:
        """The outline (TX-09)."""
        group = ControlGroup("text.group.outline", parent=parent)
        self._add_sliders(group, _GROUPS["outline"])
        self.outline_swatches = ColorSwatches(group)
        self.outline_swatches.chosen.connect(lambda _colour: self._changed(True))
        group.add_row(self.outline_swatches)
        return group

    def _build_shadow_group(self, parent: QWidget) -> ControlGroup:
        """The shadow (TX-10)."""
        group = ControlGroup("text.group.shadow", parent=parent)
        self._add_sliders(group, _GROUPS["shadow"])
        self.shadow_swatches = ColorSwatches(group)
        self.shadow_swatches.chosen.connect(lambda _colour: self._changed(True))
        group.add_row(self.shadow_swatches)
        return group

    def _build_shape_group(self, parent: QWidget) -> ControlGroup:
        """The arc and the turn (TX-11, TX-12)."""
        group = ControlGroup("text.group.shape", parent=parent)
        self._add_sliders(group, _GROUPS["shape"])
        return group

    def _build_action_row(self) -> QWidget:
        """The row along the bottom, as on every tab of the inspector."""
        row = QWidget(self)
        styled_background(row, "PanelActionRow")
        row.setFixedHeight(theme.PANEL_ACTION_ROW_HEIGHT)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(
            theme.PANEL_PADDING, theme.SPACE_SM, theme.PANEL_PADDING, theme.SPACE_SM
        )
        layout.setSpacing(theme.SPACE_SM)
        layout.addStretch(1)
        self.leave_button = TextButton("text.leave", row)
        self.leave_button.setToolTip(tooltip("text.leave", "shortcut.text"))
        self.leave_button.clicked.connect(self.leave_requested.emit)
        layout.addWidget(self.leave_button, 1)
        return row

    # -- being told things -----------------------------------------------

    @property
    def layer(self) -> TextLayer | None:
        """Return the text the controls describe, or ``None`` for none selected."""
        return self._layer

    def set_layer(self, layer: TextLayer | None, count: int) -> None:
        """Show *layer*, or that none is selected, without announcing it.

        *count* is how many texts the photo has, which decides whether
        another can be added (TX-03).
        """
        self._typing_timer.stop()
        self._typing = False
        self._layer = layer.sane() if layer is not None else None
        self.add_button.setEnabled(count < text_layers.MAX_LAYERS)
        self.delete_button.setEnabled(layer is not None)
        selected = self._layer is not None
        for group in self._groups:
            group.setEnabled(selected)
        self.text_field.setVisible(selected)
        self.hint_label.setVisible(not selected)
        shown = self._layer if self._layer is not None else TextLayer()
        if self.text_field.toPlainText() != shown.text:
            blocked = self.text_field.blockSignals(True)
            self.text_field.setPlainText(shown.text)
            self.text_field.blockSignals(blocked)
        self.font_combo.set_family(shown.font)
        self.bold_button.setChecked(shown.bold)
        self.italic_button.setChecked(shown.italic)
        self.align_choice.set_value(shown.align)
        self.colour_swatches.set_colour(shown.colour)
        self.outline_swatches.set_colour(shown.outline_colour)
        self.shadow_swatches.set_colour(shown.shadow_colour)
        for name, slider in self.sliders.items():
            slider.set_value(float(getattr(shown, name)))
        if not selected:
            self.missing_label.hide()

    def focus_text(self) -> None:
        """Put the cursor in the words, all of them selected, as a new text wants."""
        self.text_field.setFocus()
        self.text_field.selectAll()

    def set_missing_glyphs(self, missing: bool) -> None:
        """Say that a character none of the fonts has is drawn as a box."""
        self.missing_label.setVisible(missing and self._layer is not None)

    def retranslate(self) -> None:
        """Read the tooltips and the font names again (U-02)."""
        self.delete_button.setToolTip(tooltip("text.delete", "shortcut.text_delete"))
        self.leave_button.setToolTip(tooltip("text.leave", "shortcut.text"))
        self.font_combo.retranslate()

    # -- reacting --------------------------------------------------------

    def _described(self) -> TextLayer | None:
        if self._layer is None:
            return None
        values = {name: slider.value for name, slider in self.sliders.items()}
        whole = {name: round(value) for name, value in values.items()
                 if name not in ("size", "line_spacing", "rotation")}
        return replace(
            self._layer,
            text=self.text_field.toPlainText()[: text_layers.TEXT_MAX_LENGTH],
            font=self.font_combo.family,
            bold=self.bold_button.isChecked(),
            italic=self.italic_button.isChecked(),
            align=self.align_choice.value,
            colour=self.colour_swatches.colour,
            outline_colour=self.outline_swatches.colour,
            shadow_colour=self.shadow_swatches.colour,
            size=values["size"],
            line_spacing=values["line_spacing"],
            rotation=values["rotation"],
            **whole,
        ).sane()

    def _changed(self, final: bool) -> None:
        """Take on what the controls say and announce it."""
        described = self._described()
        if described is None:
            return
        self._layer = described
        self.layer_changed.emit(described, final)

    def _on_slider(self, _name: str, _value: float, dragging: bool) -> None:
        self._changed(not dragging)

    def _on_typed(self) -> None:
        """Show each character at once; the step is kept after a pause (TX-14)."""
        text = self.text_field.toPlainText()
        if len(text) > text_layers.TEXT_MAX_LENGTH:
            cursor = self.text_field.textCursor()
            blocked = self.text_field.blockSignals(True)
            self.text_field.setPlainText(text[: text_layers.TEXT_MAX_LENGTH])
            self.text_field.blockSignals(blocked)
            cursor.setPosition(text_layers.TEXT_MAX_LENGTH)
            self.text_field.setTextCursor(cursor)
        self._typing = True
        self._typing_timer.start()
        self._changed(False)

    def finish_typing(self) -> None:
        """End a step of typing: the words as they stand go into the history."""
        self._typing_timer.stop()
        if not self._typing:
            return
        self._typing = False
        self._changed(True)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Esc in the words leaves them for the photo rather than the mode."""
        if event.key() == Qt.Key.Key_Escape and self.text_field.hasFocus():
            self.finish_typing()
            self.setFocus()
            event.accept()
            return
        super().keyPressEvent(event)
