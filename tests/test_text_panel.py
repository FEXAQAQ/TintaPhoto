"""Tests for the text panel and its two new controls (PLAN.md 3.19)."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from app.i18n import tr  # noqa: E402
from core import fonts, text_layers  # noqa: E402
from core.text_layers import TextLayer  # noqa: E402
from ui import theme  # noqa: E402
from ui.text_panel import TextPanel  # noqa: E402
from ui.widgets.color_swatches import ColorSwatches  # noqa: E402
from ui.widgets.font_combo import FontCombo  # noqa: E402


@pytest.fixture
def panel(qt_app: object) -> TextPanel:
    made = TextPanel()
    made.set_layer(TextLayer(text="Hello", font="huninn", bold=True, colour="#FF0000"), 1)
    return made


def _changes(panel: TextPanel) -> list[tuple[TextLayer, bool]]:
    seen: list[tuple[TextLayer, bool]] = []
    panel.layer_changed.connect(lambda layer, final: seen.append((layer, final)))
    return seen


def test_it_shows_the_selected_text_without_announcing_it(panel: TextPanel) -> None:
    seen = _changes(panel)
    panel.set_layer(TextLayer(text="Other", size=12.0, align="right"), 2)
    assert panel.text_field.toPlainText() == "Other"
    assert panel.sliders["size"].value == 12.0
    assert panel.align_choice.value == "right"
    assert seen == []


def test_with_nothing_selected_only_adding_is_possible(qt_app: object) -> None:
    empty = TextPanel()
    empty.set_layer(None, 0)
    assert empty.add_button.isEnabled()
    assert not empty.delete_button.isEnabled()
    assert empty.text_field.isHidden() and not empty.hint_label.isHidden()
    assert not any(group.isEnabled() for group in empty._groups)
    assert empty.hint_label.text() == tr("text.none_selected")


def test_twenty_texts_is_the_most(panel: TextPanel) -> None:
    panel.set_layer(TextLayer(text="x"), text_layers.MAX_LAYERS)
    assert not panel.add_button.isEnabled()


def test_typing_shows_at_once_and_is_kept_after_a_pause(panel: TextPanel) -> None:
    seen = _changes(panel)
    panel.text_field.setPlainText("Hello there")
    assert seen[-1][0].text == "Hello there" and not seen[-1][1]
    # The rest of the text is kept as it was.
    assert seen[-1][0].font == "huninn" and seen[-1][0].bold
    panel.finish_typing()
    assert seen[-1][1]
    count = len(seen)
    panel.finish_typing()
    assert len(seen) == count


def test_the_words_are_cut_at_the_longest_a_text_may_be(panel: TextPanel) -> None:
    seen = _changes(panel)
    panel.text_field.setPlainText("x" * (text_layers.TEXT_MAX_LENGTH + 10))
    assert len(panel.text_field.toPlainText()) == text_layers.TEXT_MAX_LENGTH
    assert len(seen[-1][0].text) == text_layers.TEXT_MAX_LENGTH


def test_a_slider_dragged_is_kept_when_let_go(panel: TextPanel) -> None:
    seen = _changes(panel)
    panel.sliders["outline"].set_value(4, announce=True)
    assert seen[-1][0].outline == 4
    assert isinstance(seen[-1][0].outline, int)
    assert seen[-1][1]


def test_a_swatch_and_the_style_buttons_change_the_text(panel: TextPanel) -> None:
    seen = _changes(panel)
    panel.colour_swatches.chosen.emit(text_layers.SWATCHES[5])
    panel.italic_button.click()
    assert seen[-1][0].italic and seen[-1][1]


def test_the_buttons_ask_for_what_they_say(panel: TextPanel) -> None:
    asked: list[str] = []
    panel.add_requested.connect(lambda: asked.append("add"))
    panel.delete_requested.connect(lambda: asked.append("delete"))
    panel.leave_requested.connect(lambda: asked.append("leave"))
    panel.add_button.click()
    panel.delete_button.click()
    panel.leave_button.click()
    assert asked == ["add", "delete", "leave"]


def test_the_closed_groups_open_on_the_outline_shadow_and_shape(qt_app: object) -> None:
    made = TextPanel()
    assert [group.is_open for group in made._groups] == [True, True, False, False, False]


# -- the swatches ---------------------------------------------------------


def test_a_click_on_a_swatch_chooses_its_colour(qt_app: object) -> None:
    swatches = ColorSwatches()
    chosen: list[str] = []
    swatches.chosen.connect(chosen.append)
    centre = swatches.cell_rect(3).center().toPoint()
    QTest.mouseClick(swatches, Qt.MouseButton.LeftButton, pos=centre)
    assert chosen == [text_layers.SWATCHES[3]]
    assert swatches.colour == text_layers.SWATCHES[3]


def test_the_arrows_move_along_the_swatches(qt_app: object) -> None:
    swatches = ColorSwatches()
    chosen: list[str] = []
    swatches.chosen.connect(chosen.append)
    swatches.set_colour(text_layers.SWATCHES[0])
    QTest.keyClick(swatches, Qt.Key.Key_Right)
    QTest.keyClick(swatches, Qt.Key.Key_Left)
    QTest.keyClick(swatches, Qt.Key.Key_Left)
    assert chosen == [text_layers.SWATCHES[1], text_layers.SWATCHES[0], text_layers.SWATCHES[0]]


def test_a_colour_of_ones_own_is_marked_on_the_last_square(qt_app: object) -> None:
    swatches = ColorSwatches()
    swatches.set_colour("#123456")
    assert swatches.colour == "#123456"
    assert swatches._marked() == len(text_layers.SWATCHES)


def test_the_squares_are_laid_out_by_the_theme(qt_app: object) -> None:
    swatches = ColorSwatches()
    assert swatches.height() == theme.SWATCH_CELL
    second = swatches.cell_rect(1)
    assert second.left() == theme.SWATCH_CELL + theme.SWATCH_GAP
    assert swatches.cell_rect(0).contains(QPointF(1, 1))


# -- the font menu --------------------------------------------------------


def test_every_font_is_listed_in_its_own_typeface(qt_app: object) -> None:
    combo = FontCombo(library=fonts.Library())
    assert [combo.itemData(i) for i in range(combo.count())] == list(fonts.FAMILIES)
    for index, family in enumerate(fonts.FAMILIES):
        if family == "system":
            continue
        picture = combo.picture(index)
        assert picture is not None and not picture.isNull(), family
        assert picture.height() >= theme.FONT_SIZE_BODY


def test_the_fonts_are_not_handed_to_qt(qt_app: object) -> None:
    # A font Qt knows about would join the interface's own fallback fonts.
    from PySide6.QtGui import QFontDatabase

    FontCombo(library=fonts.Library())
    assert "Glow Sans TC" not in " ".join(QFontDatabase.families())


def test_choosing_a_font_says_so_and_setting_one_does_not(qt_app: object) -> None:
    combo = FontCombo(library=fonts.Library())
    chosen: list[str] = []
    combo.family_chosen.connect(chosen.append)
    combo.set_family("mantou")
    assert combo.family == "mantou" and chosen == []
    combo.setCurrentIndex(fonts.FAMILIES.index("chenyu"))
    assert chosen == ["chenyu"]


def test_a_missing_system_font_cannot_be_chosen(qt_app: object, tmp_path: object) -> None:
    combo = FontCombo(library=fonts.Library(system=tmp_path))  # type: ignore[arg-type]
    model = combo.model()
    index = fonts.FAMILIES.index("system")
    assert not model.item(index).isEnabled()  # type: ignore[attr-defined]
