"""Text on photos: fonts, drawing, placing and laying it over (PLAN.md 2.14)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import fonts
from core import text_layers as tl

FRAME = (1200, 800)


def _centroid(alpha: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(alpha > 0.5)
    return float(xs.mean()), float(ys.mean())


def _ink_bounds(alpha: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(alpha > 0.5)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# -- fonts -------------------------------------------------------------------


def test_every_bundled_family_is_there_and_draws() -> None:
    library = fonts.Library()
    for family in fonts.FAMILIES:
        if family == fonts.SYSTEM:
            continue
        face = library.face(family, False, False)
        assert face is not None, family
        font = fonts.load(face.path, 40)
        left, top, right, bottom = font.getbbox("京A")
        assert right - left > 20 and bottom - top > 10, family


def test_broken_hinting_font_is_read_without_changing_the_file() -> None:
    path = fonts.Library().face(fonts.CHENYU, False, False).path
    before = path.read_bytes()
    assert fonts.load(path, 60).getbbox("辰宇")[2] > 30
    assert path.read_bytes() == before


def test_character_map_knows_what_each_font_has() -> None:
    library = fonts.Library()
    glow = library.face(fonts.GLOW, False, False)
    huninn = library.face(fonts.HUNINN, False, False)
    assert fonts.has_glyph(glow, "京") and fonts.has_glyph(glow, "A")
    assert fonts.has_glyph(glow, "齉")
    assert not fonts.has_glyph(huninn, "齉")


def test_unreadable_file_has_no_characters(tmp_path: Path) -> None:
    broken = tmp_path / "broken.ttf"
    broken.write_bytes(b"not a font")
    assert fonts.codepoints(broken) == frozenset()


def test_bold_uses_the_bold_face_or_thickens(tmp_path: Path) -> None:
    library = fonts.Library()
    glow = library.face(fonts.GLOW, True, False)
    assert glow.path.name.endswith("Bold.otf") and not glow.synthetic_bold
    mantou = library.face(fonts.MANTOU, True, False)
    assert mantou.synthetic_bold
    inter = library.face(fonts.INTER, False, True)
    assert inter.path.name == "Inter-Italic.ttf" and not inter.slant
    gensen = library.face(fonts.GENSEN, False, True)
    assert gensen.slant


def test_missing_characters_fall_back_and_unknown_family_is_default() -> None:
    library = fonts.Library()
    chain = library.chain(fonts.HUNINN, False, False)
    runs, missing = fonts.split_runs("今天齉A", chain)
    assert not missing
    assert [face.path.name for face, _ in runs][:2] == [chain[0].path.name, "GlowSansTC-Normal-Regular.otf"]
    assert "".join(text for _, text in runs) == "今天齉A"
    assert library.chain("nonsense", False, False)[0].path.name == "GlowSansTC-Normal-Regular.otf"


def test_character_no_font_has_is_reported() -> None:
    chain = fonts.Library().chain(fonts.GLOW, False, False)
    _runs, missing = fonts.split_runs("\U000E0100x", chain)
    assert missing


def test_missing_system_font_is_skipped(tmp_path: Path) -> None:
    library = fonts.Library(system=tmp_path)
    assert not library.available(fonts.SYSTEM)
    assert all(face.path.parent != tmp_path for face in library.chain(fonts.SYSTEM, False, False))


# -- the stored form -----------------------------------------------------------


def test_round_trip_and_ranges() -> None:
    layer = tl.TextLayer(text="京都\n2026", font=fonts.MANTOU, bold=True, size=12.3, arc=40, rotation=-30.0,
                         colour="#fdd835", centre=(0.25, 0.75))
    assert tl.TextLayer.from_dict(layer.to_dict()) == layer.sane()
    wild = tl.TextLayer.from_dict({
        "text": "x" * 900, "font": "comic", "size": 99, "line_spacing": 0.1, "tracking": -500,
        "align": "justify", "colour": "red", "opacity": 0, "outline": 50, "shadow": 300,
        "shadow_angle": 400, "arc": 1000, "rotation": 1e9, "centre": [3, -1], "bold": "yes",
    })
    assert wild is not None
    assert len(wild.text) == tl.TEXT_MAX_LENGTH
    assert wild.font == fonts.DEFAULT_FAMILY and wild.align == tl.ALIGN_CENTRE
    assert wild.size == tl.SIZE_MAX and wild.line_spacing == tl.LINE_SPACING_MIN
    assert wild.tracking == tl.TRACKING_MIN and wild.opacity == tl.OPACITY_MIN
    assert wild.outline == tl.OUTLINE_MAX and wild.shadow == tl.SHADOW_MAX
    assert wild.shadow_angle == tl.SHADOW_ANGLE_MAX and wild.arc == tl.ARC_LIMIT
    assert wild.rotation == tl.ROTATION_LIMIT and wild.centre == (1.0, 0.0)
    assert wild.colour == tl.SWATCH_WHITE and wild.bold is False


def test_list_skips_empty_and_keeps_at_most_twenty() -> None:
    items = [{"text": " "}, "nonsense", {"text": 3}] + [{"text": str(i)} for i in range(30)]
    layers = tl.layers_from_list(items)
    assert len(layers) == tl.MAX_LAYERS and layers[0].text == "0"
    assert tl.layers_from_list(None) == ()
    assert tl.layers_from_list(tl.layers_to_list(layers)) == layers


def test_style_is_carried_to_a_new_text() -> None:
    styled = tl.TextLayer(text="a", font=fonts.GENSEN, outline=5, centre=(0.1, 0.1))
    fresh = tl.TextLayer(text="b").with_style_of(styled)
    assert fresh.text == "b" and fresh.centre == (0.5, 0.5) and fresh.font == fonts.GENSEN and fresh.outline == 5


# -- drawing -------------------------------------------------------------------


def test_nothing_to_draw() -> None:
    assert tl.rasterise(tl.TextLayer(text="  \n "), FRAME) is None
    assert tl.rasterise(tl.TextLayer(text="a"), (0, 10)) is None


def test_line_height_follows_the_short_edge() -> None:
    layer = tl.TextLayer(text="京都")
    small = tl.rasterise(layer, (600, 400))
    large = tl.rasterise(layer, (1200, 800))
    portrait = tl.rasterise(layer, (800, 1200))
    assert large.box[1] == pytest.approx(2 * small.box[1], rel=0.08)
    assert portrait.box == pytest.approx(large.box, rel=0.02)
    assert large.box[1] == pytest.approx(800 * 0.08, rel=0.1)


def test_lines_stack_and_align() -> None:
    one = tl.rasterise(tl.TextLayer(text="京都"), FRAME)
    two = tl.rasterise(tl.TextLayer(text="京都\n京都"), FRAME)
    assert two.box[1] == pytest.approx(one.box[1] + 64 * 1.2, abs=3)
    lefts = {}
    for align in tl.ALIGNS:
        sprite = tl.rasterise(tl.TextLayer(text="京都京都\n京", align=align), FRAME)
        bottom_half = sprite.alpha[int(sprite.anchor[1]) + 5 :]
        lefts[align] = _ink_bounds(bottom_half)[0]
    assert lefts[tl.ALIGN_LEFT] < lefts[tl.ALIGN_CENTRE] < lefts[tl.ALIGN_RIGHT]


def test_tracking_widens() -> None:
    plain = tl.rasterise(tl.TextLayer(text="京都京都"), FRAME)
    spaced = tl.rasterise(tl.TextLayer(text="京都京都", tracking=50), FRAME)
    assert spaced.box[0] == pytest.approx(plain.box[0] + 3 * 64 * 0.5, abs=4)


def test_bold_outline_and_shadow_add_ink() -> None:
    base = tl.rasterise(tl.TextLayer(text="饅頭", font=fonts.MANTOU), FRAME)
    bold = tl.rasterise(tl.TextLayer(text="饅頭", font=fonts.MANTOU, bold=True), FRAME)
    outlined = tl.rasterise(tl.TextLayer(text="饅頭", font=fonts.MANTOU, outline=10), FRAME)
    assert bold.alpha.sum() > base.alpha.sum() * 1.05
    assert outlined.alpha.sum() > base.alpha.sum() * 1.2
    # The outline lies outside the strokes: the letters keep their colour.
    inside = base.alpha > 0.99
    offset = (np.array(outlined.anchor) - np.array(base.anchor)).round().astype(int)
    ys, xs = np.nonzero(inside)
    assert np.allclose(outlined.colour[ys + offset[1], xs + offset[0]], 1.0, atol=0.02)


def test_shadow_falls_where_the_angle_points() -> None:
    plain = tl.rasterise(tl.TextLayer(text="京", colour="#FFFFFF"), FRAME)
    for angle, sign in ((0, (1, 0)), (90, (0, 1)), (180, (-1, 0))):
        shadowed = tl.rasterise(
            tl.TextLayer(text="京", shadow=100, shadow_angle=angle, shadow_distance=40, shadow_softness=0),
            FRAME,
        )
        dark = (shadowed.alpha > 0.5) & (shadowed.colour.mean(axis=2) < 0.2 * shadowed.alpha)
        cx, cy = _centroid(dark.astype(np.float32))
        text_x, text_y = _centroid(plain.alpha)
        text_x += shadowed.anchor[0] - plain.anchor[0]
        text_y += shadowed.anchor[1] - plain.anchor[1]
        assert np.sign(round(cx - text_x, -1)) == sign[0] or sign[0] == 0
        assert np.sign(round(cy - text_y, -1)) == sign[1] or sign[1] == 0


def test_opacity_scales_everything() -> None:
    full = tl.rasterise(tl.TextLayer(text="京", shadow=50), FRAME)
    half = tl.rasterise(tl.TextLayer(text="京", shadow=50, opacity=50), FRAME)
    assert half.alpha.max() == pytest.approx(full.alpha.max() / 2, abs=0.01)


def test_rotation_turns_the_box() -> None:
    flat = tl.rasterise(tl.TextLayer(text="京都京都京都"), FRAME)
    upright = tl.rasterise(tl.TextLayer(text="京都京都京都", rotation=90), FRAME)
    assert flat.size[0] > flat.size[1] * 3
    assert upright.size[1] > upright.size[0] * 3
    assert upright.box == pytest.approx(flat.box, rel=0.01)


def test_arch_and_bowl() -> None:
    text = "京都京都京都京都"
    for arc, middle_higher in ((80, True), (-80, False)):
        sprite = tl.rasterise(tl.TextLayer(text=text, arc=arc), FRAME)
        width = sprite.size[0]
        middle = sprite.alpha[:, int(width * 0.45) : int(width * 0.55)]
        end = sprite.alpha[:, : int(width * 0.1)]
        middle_top = np.nonzero(middle.max(axis=1) > 0.5)[0].mean()
        end_top = np.nonzero(end.max(axis=1) > 0.5)[0].mean()
        assert (middle_top < end_top) == middle_higher


def test_half_circle_at_full_arc() -> None:
    sprite = tl.rasterise(tl.TextLayer(text="京都京都京都京都京都京都", arc=100), FRAME)
    # Half a circle is about twice as wide as it is high.
    x0, y0, x1, y1 = _ink_bounds(sprite.alpha)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(2.0, rel=0.35)


def test_italic_leans() -> None:
    upright = tl.rasterise(tl.TextLayer(text="饅", font=fonts.MANTOU), FRAME)
    leaning = tl.rasterise(tl.TextLayer(text="饅", font=fonts.MANTOU, italic=True), FRAME)
    top = lambda s: _centroid(s.alpha[: s.alpha.shape[0] // 3])[0] - s.anchor[0]  # noqa: E731
    bottom = lambda s: _centroid(s.alpha[2 * s.alpha.shape[0] // 3 :])[0] - s.anchor[0]  # noqa: E731
    assert top(leaning) - bottom(leaning) > top(upright) - bottom(upright) + 3


def test_screen_picture_is_premultiplied() -> None:
    sprite = tl.rasterise(tl.TextLayer(text="京", colour="#E53935", opacity=50), FRAME)
    rgba = tl.to_rgba(sprite)
    assert rgba.dtype == np.uint8 and rgba.shape[2] == 4
    assert (rgba[:, :, :3].max(axis=2) <= rgba[:, :, 3] + 1).all()


# -- placing -------------------------------------------------------------------


def test_layout_puts_the_box_centre_on_the_layer_centre() -> None:
    layer = tl.TextLayer(text="京都", centre=(0.25, 0.75))
    sprite = tl.rasterise(layer, FRAME)
    x, y = tl.layout(layer, FRAME, sprite)
    assert (x + sprite.anchor[0], y + sprite.anchor[1]) == pytest.approx((300, 600))


def test_drop_snaps_to_the_middle_and_stays_inside() -> None:
    layer = tl.TextLayer(text="a")
    drop = tl.from_drop(layer, FRAME, (605, 100), tl.SNAP_DISTANCE)
    assert drop.snapped_across and not drop.snapped_down
    assert drop.layer.centre == pytest.approx((0.5, 0.125))
    outside = tl.from_drop(layer, FRAME, (-50, 2000), tl.SNAP_DISTANCE)
    assert outside.layer.centre == (0.0, 1.0)
    free = tl.from_drop(layer, FRAME, (605, 100), 0.0)
    assert not free.snapped_across


def test_nudge_and_rotation_snap() -> None:
    layer = tl.TextLayer(text="a")
    moved = tl.nudged(layer, FRAME, (1, -1), large=False)
    assert moved.centre == pytest.approx((0.5 + 0.8 / 1200, 0.5 - 0.8 / 800))
    assert tl.nudged(layer, FRAME, (10, 0), large=True).centre[0] == pytest.approx(0.5 + 80 / 1200)
    assert tl.snapped_rotation(22.0) == 15.0 and tl.snapped_rotation(-38.0) == -45.0


# -- laying it over ------------------------------------------------------------


def _photo(dtype: type = np.uint8) -> np.ndarray:
    rng = np.random.default_rng(3)
    top = 255 if dtype == np.uint8 else 65535
    return rng.integers(0, top, size=(FRAME[1], FRAME[0], 3), dtype=dtype)


def test_compose_touches_only_covered_pixels() -> None:
    photo = _photo()
    before = photo.copy()
    layers = [tl.TextLayer(text="京都", centre=(0.3, 0.3), shadow=60),
              tl.TextLayer(text="秋", centre=(0.31, 0.32), colour="#000000", rotation=20)]
    result = tl.apply(photo, layers)
    assert np.array_equal(photo, before)
    sprites = [(layer, tl.rasterise(layer, FRAME)) for layer in layers]
    covered = np.zeros(photo.shape[:2], dtype=bool)
    for layer, sprite in sprites:
        x, y = tl.layout(layer, FRAME, sprite)
        left, top = int(round(x)), int(round(y))
        h, w = sprite.alpha.shape
        covered[top : top + h, left : left + w] |= sprite.alpha > 0
    assert np.array_equal(result[~covered], photo[~covered])
    assert not np.array_equal(result[covered], photo[covered])


def test_white_text_is_white_and_half_opacity_is_half() -> None:
    grey = np.full((FRAME[1], FRAME[0], 3), 100, dtype=np.uint8)
    solid = tl.TextLayer(text="■", font=fonts.GLOW, size=30)
    result = tl.apply(grey, [solid], dither=False)
    assert result.max() == 255
    half = tl.apply(grey, [replace(solid, opacity=50)], dither=False)
    assert half.max() == pytest.approx((100 + 255) / 2, abs=1)


def test_sixteen_bit_and_float_and_cut_off_at_the_edge() -> None:
    for photo in (_photo(np.uint16), _photo(np.uint16).astype(np.float32) / 65535.0):
        result = tl.apply(photo, [tl.TextLayer(text="京都京都京都", centre=(0.98, 0.0), size=20)])
        assert result.dtype == photo.dtype and result.shape == photo.shape
        assert not np.array_equal(result, photo)


def test_no_text_returns_the_image_itself() -> None:
    photo = _photo()
    assert tl.apply(photo, []) is photo
    assert tl.apply(photo, [tl.TextLayer(text=" ")]) is photo


def test_same_place_at_any_size() -> None:
    layer = tl.TextLayer(text="京都", centre=(0.7, 0.2), rotation=30, arc=30)
    for frame in ((600, 400), (2400, 1600)):
        sprite = tl.rasterise(layer, frame)
        x, y = tl.layout(layer, frame, sprite)
        cx, cy = _centroid(sprite.alpha)
        assert ((x + cx) / frame[0], (y + cy) / frame[1]) == pytest.approx((0.7, 0.2), abs=0.02)
        assert math.isfinite(x) and math.isfinite(y)
