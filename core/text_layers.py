"""Text laid over a photo (PLAN.md 2.14, section 6 "文字").

Each piece of text is a :class:`TextLayer` that belongs to the photo and is
stored in its parameter file. Like the watermark it is not part of the
pipeline: it is laid over the finished, encoded pixels, after the photo has
been cropped and sized, so steps 1 to 13 are untouched and a photo without
text exports to the same file as before.

Everything is measured against the frame the text lands on, so that it sits
in the same place and at the same proportion at any size:

* the height of one line is a share of the short edge;
* outline, shadow and synthetic bold are shares of that line height;
* where it sits is its box's centre, as a share of the frame's width and
  height.

A layer is drawn at the size it will be used: every run of characters is
drawn by FreeType through Pillow into a small coverage image, which one
affine warp leans (italic), turns along an arc and turns with the layer,
straight into the layer's picture. The picture holds premultiplied sRGB
colour and coverage; it is laid over the photo on its encoded values, like
the watermark, and only pixels it covers are changed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Final, Iterable

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from core import fonts

# --------------------------------------------------------------------------
# What a text can be (PLAN.md 2.14)
# --------------------------------------------------------------------------

#: How many texts one photo may carry (TX-03).
MAX_LAYERS: Final[int] = 20
#: How many characters one text may have (TX-04).
TEXT_MAX_LENGTH: Final[int] = 500

ALIGN_LEFT: Final[str] = "left"
ALIGN_CENTRE: Final[str] = "centre"
ALIGN_RIGHT: Final[str] = "right"
ALIGNS: Final[tuple[str, ...]] = (ALIGN_LEFT, ALIGN_CENTRE, ALIGN_RIGHT)
_ALIGN_SHARE: Final[dict[str, float]] = {ALIGN_LEFT: 0.0, ALIGN_CENTRE: 0.5, ALIGN_RIGHT: 1.0}

def _hex(rgb: tuple[int, int, int]) -> str:
    """Return an sRGB colour as the ``#RRGGBB`` text it is stored as."""
    return "#" + "".join(f"{channel:02X}" for channel in rgb)


#: The swatches the panel offers (TX-08), as 8 bit sRGB. These are colours
#: of the picture, not of the interface, so they live here and not in
#: ui/theme.py, written as numbers like the watermark's levels.
SWATCH_WHITE: Final[str] = _hex((255, 255, 255))
SWATCH_BLACK: Final[str] = _hex((0, 0, 0))
SWATCHES: Final[tuple[str, ...]] = (
    SWATCH_WHITE,
    SWATCH_BLACK,
    _hex((128, 128, 128)),
    _hex((229, 57, 53)),
    _hex((251, 140, 0)),
    _hex((253, 216, 53)),
    _hex((67, 160, 71)),
    _hex((30, 136, 229)),
)

#: The height of one line, in per cent of the short edge (TX-07).
SIZE_MIN: Final[float] = 1.0
SIZE_MAX: Final[float] = 40.0
SIZE_DEFAULT: Final[float] = 8.0
SIZE_DECIMALS: Final[int] = 1
#: Line spacing, in line heights (TX-07).
LINE_SPACING_MIN: Final[float] = 0.8
LINE_SPACING_MAX: Final[float] = 2.0
LINE_SPACING_DEFAULT: Final[float] = 1.2
LINE_SPACING_DECIMALS: Final[int] = 2
#: Extra room between characters, in per cent of the line height (TX-07).
TRACKING_MIN: Final[int] = -20
TRACKING_MAX: Final[int] = 100
#: Per cent (TX-08).
OPACITY_MIN: Final[int] = 10
OPACITY_MAX: Final[int] = 100
OPACITY_DEFAULT: Final[int] = 100
#: Outline width, in per cent of the line height (TX-09).
OUTLINE_MAX: Final[int] = 20
#: Shadow (TX-10): opacity in per cent, distance and softness in per cent of
#: the line height, angle in degrees clockwise from pointing right.
SHADOW_MAX: Final[int] = 100
SHADOW_DISTANCE_MAX: Final[int] = 50
SHADOW_DISTANCE_DEFAULT: Final[int] = 8
SHADOW_ANGLE_MAX: Final[int] = 359
SHADOW_ANGLE_DEFAULT: Final[int] = 45
SHADOW_SOFTNESS_MAX: Final[int] = 50
SHADOW_SOFTNESS_DEFAULT: Final[int] = 10
#: Arc (TX-11): at 100 the widest line is laid on half a circle.
ARC_LIMIT: Final[int] = 100
ARC_FULL_SWEEP: Final[float] = math.pi
#: Rotation, in degrees (TX-12).
ROTATION_LIMIT: Final[float] = 180.0
ROTATION_DECIMALS: Final[int] = 1
ROTATION_SNAP_STEP: Final[float] = 15.0

#: The stroke that thickens a family with no bold face, in per cent of the
#: line height (TX-06).
SYNTHETIC_BOLD: Final[float] = 2.5
#: How far an italic with no italic face leans, in degrees (TX-06).
SLANT_DEGREES: Final[float] = 12.0
_SLANT: Final[float] = math.tan(math.radians(SLANT_DEGREES))
#: A shadow's blur reaches about three standard deviations; softness is the
#: blur radius, taken as two of them.
_SOFTNESS_PER_SIGMA: Final[float] = 2.0
_BLUR_REACH: Final[float] = 3.0

#: How close, in screen pixels, a dragged text has to come to the frame's
#: middle to be pulled onto it (TX-13).
SNAP_DISTANCE: Final[float] = 8.0
#: How far an arrow key moves the selected text, in short edges (TX-13).
NUDGE_STEP: Final[float] = 0.001
NUDGE_STEP_LARGE: Final[float] = 0.01

#: Empty pixels around every drawn piece, so antialiasing is never cut off.
_PAD: Final[int] = 2
#: The size fonts are measured at to learn their line height.
_MEASURE_SIZE: Final[int] = 100
#: An arc's radius never comes below this share of the line height.
_MIN_RADIUS: Final[float] = 0.5

_COLOUR_PATTERN: Final[re.Pattern[str]] = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass(frozen=True)
class TextLayer:
    """One piece of text on a photo and everything about how it looks."""

    text: str = ""
    font: str = fonts.DEFAULT_FAMILY
    bold: bool = False
    italic: bool = False
    #: The height of one line, in per cent of the short edge.
    size: float = SIZE_DEFAULT
    line_spacing: float = LINE_SPACING_DEFAULT
    tracking: int = 0
    align: str = ALIGN_CENTRE
    colour: str = SWATCH_WHITE
    opacity: int = OPACITY_DEFAULT
    outline: int = 0
    outline_colour: str = SWATCH_BLACK
    shadow: int = 0
    shadow_distance: int = SHADOW_DISTANCE_DEFAULT
    shadow_angle: int = SHADOW_ANGLE_DEFAULT
    shadow_softness: int = SHADOW_SOFTNESS_DEFAULT
    shadow_colour: str = SWATCH_BLACK
    arc: int = 0
    rotation: float = 0.0
    #: The centre of its box, as a share of the frame's width and height.
    centre: tuple[float, float] = (0.5, 0.5)

    def sane(self) -> "TextLayer":
        """Return this text with every value inside its range."""
        across, down = self.centre
        return replace(
            self,
            text=str(self.text)[:TEXT_MAX_LENGTH],
            font=self.font if self.font in fonts.FAMILIES else fonts.DEFAULT_FAMILY,
            bold=bool(self.bold),
            italic=bool(self.italic),
            size=round(_clamp(_number(self.size, SIZE_DEFAULT), SIZE_MIN, SIZE_MAX), SIZE_DECIMALS),
            line_spacing=round(
                _clamp(_number(self.line_spacing, LINE_SPACING_DEFAULT), LINE_SPACING_MIN, LINE_SPACING_MAX),
                LINE_SPACING_DECIMALS,
            ),
            tracking=_whole(self.tracking, 0, TRACKING_MIN, TRACKING_MAX),
            align=self.align if self.align in ALIGNS else ALIGN_CENTRE,
            colour=_colour(self.colour, SWATCH_WHITE),
            opacity=_whole(self.opacity, OPACITY_DEFAULT, OPACITY_MIN, OPACITY_MAX),
            outline=_whole(self.outline, 0, 0, OUTLINE_MAX),
            outline_colour=_colour(self.outline_colour, SWATCH_BLACK),
            shadow=_whole(self.shadow, 0, 0, SHADOW_MAX),
            shadow_distance=_whole(self.shadow_distance, SHADOW_DISTANCE_DEFAULT, 0, SHADOW_DISTANCE_MAX),
            shadow_angle=_whole(self.shadow_angle, SHADOW_ANGLE_DEFAULT, 0, SHADOW_ANGLE_MAX),
            shadow_softness=_whole(self.shadow_softness, SHADOW_SOFTNESS_DEFAULT, 0, SHADOW_SOFTNESS_MAX),
            shadow_colour=_colour(self.shadow_colour, SWATCH_BLACK),
            arc=_whole(self.arc, 0, -ARC_LIMIT, ARC_LIMIT),
            rotation=round(
                _clamp(_number(self.rotation, 0.0), -ROTATION_LIMIT, ROTATION_LIMIT), ROTATION_DECIMALS
            ),
            centre=(
                _clamp(_number(across, 0.5), 0.0, 1.0),
                _clamp(_number(down, 0.5), 0.0, 1.0),
            ),
        )

    @property
    def is_empty(self) -> bool:
        """Return whether there is nothing to draw: only white space."""
        return not self.text.strip()

    def with_style_of(self, other: "TextLayer") -> "TextLayer":
        """Return this text and position in *other*'s style (TX-03)."""
        return replace(other, text=self.text, centre=self.centre)

    def to_dict(self) -> dict[str, Any]:
        """Return the text as JSON compatible data (PLAN.md 7.1)."""
        return {
            "text": self.text,
            "font": self.font,
            "bold": self.bold,
            "italic": self.italic,
            "size": self.size,
            "line_spacing": self.line_spacing,
            "tracking": self.tracking,
            "align": self.align,
            "colour": self.colour,
            "opacity": self.opacity,
            "outline": self.outline,
            "outline_colour": self.outline_colour,
            "shadow": self.shadow,
            "shadow_distance": self.shadow_distance,
            "shadow_angle": self.shadow_angle,
            "shadow_softness": self.shadow_softness,
            "shadow_colour": self.shadow_colour,
            "arc": self.arc,
            "rotation": self.rotation,
            "centre": [self.centre[0], self.centre[1]],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TextLayer | None":
        """Build a text from stored data, or ``None`` when it has no text."""
        if not isinstance(data, dict):
            return None
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        default = cls()
        centre = data.get("centre")
        if not (isinstance(centre, (list, tuple)) and len(centre) == 2):
            centre = default.centre
        values: dict[str, Any] = {
            name: data.get(name, getattr(default, name))
            for name in (
                "font",
                "size",
                "line_spacing",
                "tracking",
                "align",
                "colour",
                "opacity",
                "outline",
                "outline_colour",
                "shadow",
                "shadow_distance",
                "shadow_angle",
                "shadow_softness",
                "shadow_colour",
                "arc",
                "rotation",
            )
        }
        return cls(
            text=text,
            bold=data.get("bold") is True,
            italic=data.get("italic") is True,
            centre=(centre[0], centre[1]),
            **values,
        ).sane()


def layers_from_list(data: Any) -> tuple[TextLayer, ...]:
    """Return the texts stored in *data*, in order, at most MAX_LAYERS."""
    if not isinstance(data, list):
        return ()
    layers = (TextLayer.from_dict(item) for item in data)
    return tuple(layer for layer in layers if layer is not None)[:MAX_LAYERS]


def layers_to_list(layers: Iterable[TextLayer]) -> list[dict[str, Any]]:
    """Return *layers* as JSON compatible data."""
    return [layer.to_dict() for layer in layers]


def _number(value: Any, default: float) -> float:
    """Return *value* as a finite number, or *default*."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    return number if math.isfinite(number) else default


def _whole(value: Any, default: int, low: int, high: int) -> int:
    return int(_clamp(round(_number(value, default)), low, high))


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _colour(value: Any, default: str) -> str:
    if isinstance(value, str) and _COLOUR_PATTERN.match(value):
        return value.upper()
    return default


def colour_levels(colour: str) -> tuple[float, float, float]:
    """Return ``#RRGGBB`` as sRGB encoded values in 0 to 1."""
    colour = _colour(colour, SWATCH_WHITE)
    return tuple(int(colour[i : i + 2], 16) / 255.0 for i in (1, 3, 5))  # type: ignore[return-value]


# --------------------------------------------------------------------------
# Drawing (PLAN.md section 6, "文字")
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Sprite:
    """A text drawn at its size, ready to be laid over a frame.

    ``colour`` is premultiplied sRGB, ``alpha`` how much each pixel is
    covered, opacity included. ``anchor`` is where in the picture the centre
    of the text's box is, which is the point :func:`layout` puts on the
    layer's centre.
    """

    colour: NDArray[np.float32]
    alpha: NDArray[np.float32]
    anchor: tuple[float, float]
    #: The box before rotation, in pixels: the outline the selection draws.
    box: tuple[float, float]
    #: A character none of the fonts has was drawn as a box.
    missing_glyphs: bool = False

    @property
    def size(self) -> tuple[int, int]:
        """Return the width and height in pixels."""
        height, width = self.alpha.shape
        return int(width), int(height)


def to_rgba(sprite: Sprite) -> NDArray[np.uint8]:
    """Return *sprite* as premultiplied 8 bit RGBA, for the screen."""
    height, width = sprite.alpha.shape
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.rint(np.clip(sprite.colour, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgba[:, :, 3] = np.rint(np.clip(sprite.alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgba


def line_height(layer: TextLayer, frame: tuple[int, int]) -> float:
    """Return the height of one line on *frame*, in its pixels (TX-07)."""
    return min(frame) * layer.size / 100.0


@dataclass
class _Piece:
    """Characters drawn into a coverage image, and where they go in the box."""

    fill: NDArray[np.float32]
    stroke: NDArray[np.float32] | None
    #: Where the baseline's left end is in the images.
    origin: tuple[float, float]
    #: The images' pixels to the box: a 2 x 3 affine matrix.
    matrix: NDArray[np.float64] = field(default_factory=lambda: np.eye(2, 3))
    #: How far the characters move the pen along the line.
    advance: float = 0.0


def _font_size(chain: tuple[fonts.Face, ...], target: float) -> int:
    """Return the pixel size that gives the first face lines *target* high."""
    path = chain[0].path if chain else None
    probe = fonts.load(path, _MEASURE_SIZE)
    ascent, descent = _metrics(probe)
    return max(1, round(target * _MEASURE_SIZE / max(ascent + descent, 1)))


def _metrics(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> tuple[int, int]:
    getmetrics = getattr(font, "getmetrics", None)
    if getmetrics is None:
        return _MEASURE_SIZE, 0
    ascent, descent = getmetrics()
    return int(ascent), int(descent)


def _draw_piece(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    bold: int,
    outline: int,
    need_stroke: bool,
) -> _Piece:
    """Draw *text* with its baseline's left end at the returned origin."""
    reach = bold + outline
    left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=reach)
    width = int(math.ceil(right - left)) + 2 * _PAD
    height = int(math.ceil(bottom - top)) + 2 * _PAD
    origin = (float(_PAD - left), float(_PAD - top))
    size = (max(width, 1), max(height, 1))

    def coverage(stroke: int) -> NDArray[np.float32]:
        canvas = Image.new("L", size, 0)
        ImageDraw.Draw(canvas).text(
            origin, text, font=font, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255
        )
        return np.asarray(canvas, dtype=np.float32) / np.float32(255.0)

    fill = coverage(bold)
    stroke = coverage(reach) if need_stroke else None
    return _Piece(fill, stroke, origin)


def _advance(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> float:
    return float(font.getlength(text))


def _affine(*matrices: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the 2 x 3 matrix that applies *matrices* right to left."""
    result = np.eye(3)
    for matrix in matrices:
        full = np.eye(3)
        full[:2] = matrix
        result = result @ full
    return result[:2]


def _translate(x: float, y: float) -> NDArray[np.float64]:
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y]])


def _rotate(radians: float) -> NDArray[np.float64]:
    """Turn clockwise on screen, where y points down."""
    cos, sin = math.cos(radians), math.sin(radians)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0]])


def _shear() -> NDArray[np.float64]:
    """Lean right by SLANT_DEGREES about the baseline at y = 0."""
    return np.array([[1.0, -_SLANT, 0.0], [0.0, 1.0, 0.0]])


def _corners(piece: _Piece) -> NDArray[np.float64]:
    height, width = piece.fill.shape
    points = np.array([[0.0, 0.0, 1.0], [width, 0.0, 1.0], [0.0, height, 1.0], [width, height, 1.0]])
    return points @ piece.matrix.T


def rasterise(
    layer: TextLayer,
    frame: tuple[int, int],
    library: fonts.Library | None = None,
) -> Sprite | None:
    """Draw *layer* at the size it has on *frame*, or return ``None`` for nothing."""
    layer = layer.sane()
    if layer.is_empty or min(frame) <= 0:
        return None
    library = library if library is not None else fonts.Library()
    chain = library.chain(layer.font, layer.bold, layer.italic)
    target = line_height(layer, frame)
    size = _font_size(chain, target)
    bold = round(target * SYNTHETIC_BOLD / 100.0) if chain and chain[0].synthetic_bold else 0
    outline = round(target * layer.outline / 100.0)
    need_stroke = outline > 0 or layer.shadow > 0
    tracking = target * layer.tracking / 100.0
    ascent, descent = _metrics(fonts.load(chain[0].path if chain else None, size))
    step = target * layer.line_spacing

    lines: list[list[tuple[_Piece, float]]] = []
    widths: list[float] = []
    missing = False
    per_character = layer.arc != 0 or layer.tracking != 0
    for line in layer.text.split("\n"):
        runs, lacking = fonts.split_runs(line, chain)
        missing = missing or lacking
        pieces: list[tuple[_Piece, float]] = []
        x = 0.0
        for face, run in runs:
            font = fonts.load(face.path, size)
            parts = list(run) if per_character else [run]
            for part in parts:
                advance = _advance(part, font)
                if not part.isspace():
                    piece = _draw_piece(part, font, bold if face.synthetic_bold else 0, outline, need_stroke)
                    piece.matrix = _shear() if face.slant else np.eye(2, 3)
                    piece.advance = advance
                    pieces.append((piece, x))
                x += advance + (tracking if per_character else 0.0)
        width = max(0.0, x - (tracking if per_character and runs else 0.0))
        lines.append(pieces)
        widths.append(width)

    widest = max(widths) if widths else 0.0
    share = _ALIGN_SHARE[layer.align]
    placed: list[_Piece] = []
    for index, pieces in enumerate(lines):
        baseline = ascent + index * step
        start = (widest - widths[index]) * share
        for piece, x in pieces:
            lean = piece.matrix
            if layer.arc == 0:
                move = _translate(start + x, baseline)
            else:
                move = _arc_matrix(layer.arc, widths, widest, index, step, start + x, piece, ascent)
            piece.matrix = _affine(move, lean, _translate(-piece.origin[0], -piece.origin[1]))
            placed.append(piece)

    if layer.arc == 0:
        box_left, box_top = 0.0, 0.0
        box_width = widest
        box_height = ascent + descent + (len(lines) - 1) * step
    else:
        if not placed:
            return None
        points = np.vstack([_corners(piece) for piece in placed])
        box_left, box_top = points.min(axis=0)
        box_width, box_height = points.max(axis=0) - points.min(axis=0)
    centre_x = box_left + box_width / 2.0
    centre_y = box_top + box_height / 2.0
    turn = _affine(_rotate(math.radians(layer.rotation)), _translate(-centre_x, -centre_y))

    blur = target * layer.shadow_softness / 100.0 / _SOFTNESS_PER_SIGMA if layer.shadow else 0.0
    distance = target * layer.shadow_distance / 100.0 if layer.shadow else 0.0
    angle = math.radians(layer.shadow_angle)
    shift = (distance * math.cos(angle), distance * math.sin(angle))
    margin = math.ceil(distance + _BLUR_REACH * blur) + _PAD if layer.shadow else _PAD

    for piece in placed:
        piece.matrix = _affine(turn, piece.matrix)
    corners = [_corners(piece) for piece in placed]
    box_corners = np.array(
        [[box_left, box_top, 1.0], [box_left + box_width, box_top, 1.0],
         [box_left, box_top + box_height, 1.0], [box_left + box_width, box_top + box_height, 1.0]]
    ) @ turn.T
    points = np.vstack(corners + [box_corners]) if corners else box_corners
    low = np.floor(points.min(axis=0)) - margin
    high = np.ceil(points.max(axis=0)) + margin
    width, height = int(high[0] - low[0]), int(high[1] - low[1])
    fill = np.zeros((height, width), dtype=np.float32)
    stroke = np.zeros((height, width), dtype=np.float32) if need_stroke else None
    for piece in placed:
        piece.matrix = _affine(_translate(-low[0], -low[1]), piece.matrix)
        _paint(fill, piece.fill, piece.matrix)
        if stroke is not None and piece.stroke is not None:
            _paint(stroke, piece.stroke, piece.matrix)

    colour, alpha = _layers(layer, fill, stroke, outline, blur, shift)
    return Sprite(
        colour=colour,
        alpha=alpha,
        anchor=(float(-low[0]), float(-low[1])),
        box=(float(box_width), float(box_height)),
        missing_glyphs=missing,
    )


def _arc_matrix(
    arc: int,
    widths: list[float],
    widest: float,
    index: int,
    step: float,
    x: float,
    piece: _Piece,
    ascent: float,
) -> NDArray[np.float64]:
    """Return where a piece at *x* on line *index* goes on its arc (TX-11).

    Every line sits on a circle about one centre: below the text for an arch,
    above it for a bowl. The radius is chosen so that the line that needs it
    most sweeps the full share of a half circle; the others sweep less.
    """
    sweep = ARC_FULL_SWEEP * abs(arc) / ARC_LIMIT
    arch = arc > 0
    floor = step * _MIN_RADIUS
    needed = [
        (width / sweep if sweep else 0.0) + (i * step if arch else -i * step)
        for i, width in enumerate(widths)
    ]
    radius0 = max(max(needed, default=floor), floor + (len(widths) - 1) * step if arch else floor)
    radius = radius0 - index * step if arch else radius0 + index * step
    radius = max(radius, floor)
    advance = piece.advance
    along = x + advance / 2.0 - widest / 2.0
    theta = along / radius
    centre_x = widest / 2.0
    if arch:
        centre_y = ascent + radius0
        point = (centre_x + radius * math.sin(theta), centre_y - radius * math.cos(theta))
        turn = theta
    else:
        centre_y = ascent - radius0
        point = (centre_x + radius * math.sin(theta), centre_y + radius * math.cos(theta))
        turn = -theta
    return _affine(_translate(*point), _rotate(turn), _translate(-advance / 2.0, 0.0))


def _paint(canvas: NDArray[np.float32], image: NDArray[np.float32], matrix: NDArray[np.float64]) -> None:
    """Warp *image* by *matrix* into *canvas*, keeping the larger coverage."""
    height, width = image.shape
    corners = np.array([[0.0, 0.0, 1.0], [width, 0.0, 1.0], [0.0, height, 1.0], [width, height, 1.0]])
    points = corners @ matrix.T
    x0 = max(int(math.floor(points[:, 0].min())) - 1, 0)
    y0 = max(int(math.floor(points[:, 1].min())) - 1, 0)
    x1 = min(int(math.ceil(points[:, 0].max())) + 1, canvas.shape[1])
    y1 = min(int(math.ceil(points[:, 1].max())) + 1, canvas.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    local = _affine(_translate(-x0, -y0), matrix)
    plain = np.allclose(local[:, :2], np.eye(2)) and np.allclose(local[:, 2], np.rint(local[:, 2]))
    if plain:
        # A whole pixel move: copy, so straight upright text stays as sharp
        # as FreeType drew it.
        dx, dy = int(round(local[0, 2])), int(round(local[1, 2]))
        region = canvas[y0:y1, x0:x1]
        sx0, sy0 = max(-dx, 0), max(-dy, 0)
        tx0, ty0 = max(dx, 0), max(dy, 0)
        w = min(width - sx0, region.shape[1] - tx0)
        h = min(height - sy0, region.shape[0] - ty0)
        if w > 0 and h > 0:
            target = region[ty0 : ty0 + h, tx0 : tx0 + w]
            np.maximum(target, image[sy0 : sy0 + h, sx0 : sx0 + w], out=target)
        return
    warped = cv2.warpAffine(
        image,
        local.astype(np.float32),
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    region = canvas[y0:y1, x0:x1]
    np.maximum(region, np.clip(warped, 0.0, 1.0), out=region)


def _layers(
    layer: TextLayer,
    fill: NDArray[np.float32],
    stroke: NDArray[np.float32] | None,
    outline: int,
    blur: float,
    shift: tuple[float, float],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return the premultiplied colour and coverage: shadow, outline, text."""
    height, width = fill.shape
    colour = np.zeros((height, width, 3), dtype=np.float32)
    alpha = np.zeros((height, width), dtype=np.float32)

    def over(cover: NDArray[np.float32], rgb: tuple[float, float, float]) -> None:
        nonlocal colour, alpha
        keep = np.float32(1.0) - cover
        colour = colour * keep[:, :, np.newaxis] + cover[:, :, np.newaxis] * np.float32(rgb)
        alpha = alpha * keep + cover

    if layer.shadow and stroke is not None:
        base = stroke if outline > 0 else fill
        if blur > 0:
            base = cv2.GaussianBlur(base, (0, 0), sigmaX=blur, sigmaY=blur, borderType=cv2.BORDER_CONSTANT)
        moved = cv2.warpAffine(
            base,
            np.float32([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]]),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        over(np.clip(moved, 0.0, 1.0) * np.float32(layer.shadow / 100.0), colour_levels(layer.shadow_colour))
    if outline > 0 and stroke is not None:
        over(stroke, colour_levels(layer.outline_colour))
    over(fill, colour_levels(layer.colour))
    opacity = np.float32(layer.opacity / 100.0)
    return (colour * opacity).astype(np.float32), (alpha * opacity).astype(np.float32)


# --------------------------------------------------------------------------
# Where it goes (TX-13)
# --------------------------------------------------------------------------


def centre_point(layer: TextLayer, frame: tuple[int, int]) -> tuple[float, float]:
    """Return the centre of *layer*'s box on *frame*, in its pixels."""
    layer = layer.sane()
    return layer.centre[0] * frame[0], layer.centre[1] * frame[1]


def layout(layer: TextLayer, frame: tuple[int, int], sprite: Sprite) -> tuple[float, float]:
    """Return where the top left of *sprite* goes on *frame*."""
    x, y = centre_point(layer, frame)
    return x - sprite.anchor[0], y - sprite.anchor[1]


@dataclass(frozen=True)
class Drop:
    """Where a dragged text was left, and which middle lines it was pulled onto."""

    layer: TextLayer
    snapped_across: bool
    snapped_down: bool


def from_drop(
    layer: TextLayer,
    frame: tuple[int, int],
    centre: tuple[float, float],
    snap: float,
) -> Drop:
    """Return *layer* moved so its centre is at *centre*, in *frame*'s pixels.

    The centre stays inside the frame; within *snap* pixels of the frame's
    vertical or horizontal middle it is pulled onto it.
    """
    width, height = max(frame[0], 1), max(frame[1], 1)
    x = _clamp(centre[0], 0.0, width)
    y = _clamp(centre[1], 0.0, height)
    snapped_across = abs(x - width / 2.0) <= snap
    snapped_down = abs(y - height / 2.0) <= snap
    if snapped_across:
        x = width / 2.0
    if snapped_down:
        y = height / 2.0
    moved = replace(layer, centre=(x / width, y / height)).sane()
    return Drop(moved, snapped_across, snapped_down)


def nudged(layer: TextLayer, frame: tuple[int, int], steps: tuple[int, int], large: bool) -> TextLayer:
    """Return *layer* moved by arrow key *steps* across and down (TX-13)."""
    short = min(frame)
    if short <= 0:
        return layer
    distance = short * (NUDGE_STEP_LARGE if large else NUDGE_STEP)
    x, y = centre_point(layer, frame)
    return replace(
        layer, centre=((x + steps[0] * distance) / frame[0], (y + steps[1] * distance) / frame[1])
    ).sane()


def snapped_rotation(degrees: float) -> float:
    """Return *degrees* rounded to ROTATION_SNAP_STEP (TX-12, with Shift)."""
    return round(degrees / ROTATION_SNAP_STEP) * ROTATION_SNAP_STEP


# --------------------------------------------------------------------------
# Laying it over a photo
# --------------------------------------------------------------------------


def compose(
    image: NDArray[Any],
    placed: Iterable[tuple[TextLayer, Sprite]],
    dither: bool = True,
) -> NDArray[Any]:
    """Return *image* with every sprite laid over it where its layer puts it.

    *image* is sRGB encoded, as 8 or 16 bit samples or floats in 0 to 1, and
    the result is the same. The sprites are laid in order on the encoded
    values and the touched area is quantised once (8 bit with *dither*);
    every pixel no text covers is returned exactly as it was. *image* itself
    is not changed.
    """
    # Imported here: the geometry carries the texts and the pipeline imports
    # the geometry, so a module level import would go round in a circle.
    from core import pipeline

    height, width = image.shape[:2]
    frame = (width, height)
    boxes: list[tuple[int, int, int, int, int, int, Sprite]] = []
    for layer, sprite in placed:
        x, y = layout(layer, frame, sprite)
        left, top = int(round(x)), int(round(y))
        sw, sh = sprite.size
        x0, y0 = max(left, 0), max(top, 0)
        x1, y1 = min(left + sw, width), min(top + sh, height)
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1, left, top, sprite))
    result = image.copy()
    if not boxes:
        return result
    ux0 = min(b[0] for b in boxes)
    uy0 = min(b[1] for b in boxes)
    ux1 = max(b[2] for b in boxes)
    uy1 = max(b[3] for b in boxes)
    region = image[uy0:uy1, ux0:ux1]
    if image.dtype == np.uint8:
        encoded = region.astype(np.float32) / np.float32(255.0)
    elif image.dtype == np.uint16:
        encoded = region.astype(np.float32) / np.float32(65535.0)
    else:
        encoded = region.astype(np.float32)
    covered = np.zeros(region.shape[:2], dtype=bool)
    for x0, y0, x1, y1, left, top, sprite in boxes:
        cover = sprite.alpha[y0 - top : y1 - top, x0 - left : x1 - left]
        paint = sprite.colour[y0 - top : y1 - top, x0 - left : x1 - left]
        target = encoded[y0 - uy0 : y1 - uy0, x0 - ux0 : x1 - ux0]
        if image.ndim == 3:
            target[...] = target * (np.float32(1.0) - cover[:, :, np.newaxis]) + paint
        else:
            target[...] = target * (np.float32(1.0) - cover) + paint.mean(axis=2)
        covered[y0 - uy0 : y1 - uy0, x0 - ux0 : x1 - ux0] |= cover > 0
    encoded = np.clip(encoded, 0.0, 1.0)
    if image.dtype == np.uint8:
        quantised = pipeline.quantise_srgb8(encoded, dither)
    elif image.dtype == np.uint16:
        quantised = pipeline.quantise_srgb16(encoded)
    else:
        quantised = encoded.astype(image.dtype)
    # Pixels no text reaches keep their exact value, dither or not.
    target = result[uy0:uy1, ux0:ux1]
    target[covered] = quantised[covered]
    return result


def apply(
    image: NDArray[Any],
    layers: Iterable[TextLayer],
    library: fonts.Library | None = None,
    dither: bool = True,
) -> NDArray[Any]:
    """Return *image* with *layers* drawn at its size and laid over it.

    With no text to draw, *image* itself is returned.
    """
    height, width = image.shape[:2]
    library = library if library is not None else fonts.Library()
    placed: list[tuple[TextLayer, Sprite]] = []
    for layer in layers:
        sprite = rasterise(layer, (width, height), library)
        if sprite is not None:
            placed.append((layer, sprite))
    if not placed:
        return image
    return compose(image, placed, dither)
