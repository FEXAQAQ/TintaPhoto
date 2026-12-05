"""Tests for the texts handled over the photo (PLAN.md 3.19)."""

from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPointF, QRectF  # noqa: E402

from app.controller import TextPictures, _text_picture  # noqa: E402
from core import text_layers  # noqa: E402
from core.text_layers import TextLayer  # noqa: E402
from ui import theme  # noqa: E402
from ui.text_overlay import TextOverlay  # noqa: E402

#: The photo is 6000 x 4000 and drawn at a tenth of that, from (50, 20).
FRAME = (6000, 4000)
SHOWN = (600, 400)
PHOTO = QRectF(50, 20, 600, 400)
#: Where the middle of the photo is on screen.
MIDDLE = QPointF(350, 220)


def _overlay(*layers: TextLayer) -> TextOverlay:
    overlay = TextOverlay()
    overlay.set_frame(FRAME)
    overlay.set_active(True)
    overlay.set_layers(layers)
    overlay.set_pictures(
        TextPictures(FRAME, tuple(_text_picture(layer, SHOWN, FRAME) for layer in layers))
    )
    return overlay


@pytest.fixture
def overlay(qt_app: object) -> TextOverlay:
    return _overlay(TextLayer(text="TEXT"), TextLayer(text="LOW", centre=(0.5, 0.8)))


def test_a_press_on_a_text_selects_it_and_off_it_lets_go(overlay: TextOverlay) -> None:
    chosen: list[int] = []
    overlay.selected_changed.connect(chosen.append)
    assert overlay.text_at(MIDDLE, PHOTO) == 0
    assert overlay.press(MIDDLE, PHOTO)
    assert overlay.selected == 0 and overlay.dragging
    overlay.release(MIDDLE, PHOTO)
    # Off every text the press is left for panning.
    assert not overlay.press(QPointF(60, 30), PHOTO)
    assert overlay.selected == -1
    assert chosen == [0, -1]


def test_dragging_moves_on_screen_and_is_kept_when_let_go(overlay: TextOverlay) -> None:
    changes: list[tuple[int, TextLayer, bool]] = []
    overlay.changed.connect(lambda index, layer, final: changes.append((index, layer, final)))
    overlay.press(MIDDLE, PHOTO)
    overlay.move(MIDDLE + QPointF(60, 0), PHOTO, free=True)
    assert changes[-1][0] == 0 and not changes[-1][2]
    assert changes[-1][1].centre == pytest.approx((0.6, 0.5))
    overlay.release(MIDDLE + QPointF(60, 0), PHOTO)
    assert changes[-1][2]
    assert overlay.layers[0].centre == pytest.approx((0.6, 0.5))
    assert not overlay.dragging


def test_a_drag_near_the_middle_snaps_to_it_unless_alt_is_held(overlay: TextOverlay) -> None:
    overlay.press(MIDDLE, PHOTO)
    near = MIDDLE + QPointF(theme.SPACE_XS / 4, 30)
    overlay.move(near, PHOTO)
    assert overlay.layers[0].centre[0] == pytest.approx(0.5)
    overlay.move(near, PHOTO, free=True)
    assert overlay.layers[0].centre[0] != pytest.approx(0.5)


def test_the_handle_turns_the_text_and_a_double_click_stands_it_up(
    overlay: TextOverlay,
) -> None:
    overlay.select(0)
    handle = None
    for down in range(0, 120):
        point = QPointF(MIDDLE.x(), MIDDLE.y() - down)
        if overlay.over_handle(point, PHOTO):
            handle = point
            break
    assert handle is not None
    assert overlay.press(handle, PHOTO)
    # A quarter turn round the centre, clockwise on screen.
    reach = MIDDLE.y() - handle.y()
    overlay.move(QPointF(MIDDLE.x() + reach, MIDDLE.y()), PHOTO)
    assert overlay.layers[0].rotation == pytest.approx(90.0, abs=0.5)
    overlay.move(QPointF(MIDDLE.x() + reach, MIDDLE.y() + 1), PHOTO, stepped=True)
    assert overlay.layers[0].rotation % text_layers.ROTATION_SNAP_STEP == pytest.approx(0.0)
    overlay.release(QPointF(), PHOTO)
    assert overlay.layers[0].rotation == pytest.approx(90.0)
    # The handle went round with the text.
    assert overlay.double_click(QPointF(MIDDLE.x() + reach, MIDDLE.y()), PHOTO)
    assert overlay.layers[0].rotation == 0.0


def test_arrows_nudge_only_the_selected_text(overlay: TextOverlay) -> None:
    assert not overlay.nudge((1, 0), False)
    overlay.select(1)
    assert overlay.nudge((1, 0), True)
    # A step is a share of the photo's short side, the same across and down.
    step = min(FRAME) * text_layers.NUDGE_STEP_LARGE / FRAME[0]
    assert overlay.layers[1].centre[0] == pytest.approx(0.5 + step)
    assert overlay.layers[0].centre == (0.5, 0.5)


def test_shown_while_editing_they_cannot_be_handled(overlay: TextOverlay) -> None:
    overlay.set_active(False)
    overlay.set_shown(True)
    assert overlay.visible
    assert not overlay.over(MIDDLE, PHOTO)
    assert not overlay.press(MIDDLE, PHOTO)
    assert overlay.selected == -1


def test_taking_one_out_keeps_the_others_pictures(overlay: TextOverlay) -> None:
    overlay.select(1)
    overlay.take_out(0)
    assert [layer.text for layer in overlay.layers] == ["LOW"]
    assert overlay.selected == 0
    # Still drawn where it was, without waiting for a new picture.
    assert overlay.text_at(QPointF(350, 20 + 0.8 * 400), PHOTO) == 0


def test_pictures_for_another_shape_of_photo_are_ignored(overlay: TextOverlay) -> None:
    overlay.set_pictures(TextPictures((4000, 6000), ()))
    assert overlay.text_at(MIDDLE, PHOTO) == 0


def test_a_text_dragged_keeps_its_picture_until_a_new_one_comes(qt_app: object) -> None:
    overlay = _overlay(TextLayer(text="TEXT"))
    overlay.press(MIDDLE, PHOTO)
    overlay.move(MIDDLE + QPointF(0, 100), PHOTO, free=True)
    # The old picture is placed by the text as it is now.
    assert overlay.text_at(MIDDLE + QPointF(0, 100), PHOTO) == 0
    assert overlay.text_at(MIDDLE, PHOTO) == -1
    assert replace(overlay.layers[0], centre=(0.5, 0.5)) == TextLayer(text="TEXT")
