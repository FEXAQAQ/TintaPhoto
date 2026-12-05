"""The fonts text on photos is set in (PLAN.md 2.14 TX-05, TX-06, section 6).

Five Chinese fonts are bundled unchanged in ``resources/fonts`` under the SIL
Open Font License, beside Inter; the system's Microsoft JhengHei is used when
Windows has it. This module knows which file is which face, reads each
file's character map so that a character a font lacks can be set in the next
font that has it, and opens the files for Pillow.

Only reading font files touches the disk; the results are cached, and
nothing here is written anywhere.
"""

from __future__ import annotations

import io
import logging
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

from PIL import ImageFont

logger = logging.getLogger(__name__)

FONTS_DIR: Final[Path] = Path(__file__).resolve().parent.parent / "resources" / "fonts"

GLOW: Final[str] = "glow"
GENSEN: Final[str] = "gensen"
HUNINN: Final[str] = "huninn"
MANTOU: Final[str] = "mantou"
CHENYU: Final[str] = "chenyu"
INTER: Final[str] = "inter"
SYSTEM: Final[str] = "system"
#: Every font, in the order the font menu lists them (TX-05).
FAMILIES: Final[tuple[str, ...]] = (GLOW, GENSEN, HUNINN, MANTOU, CHENYU, INTER, SYSTEM)
DEFAULT_FAMILY: Final[str] = GLOW
#: Where a character the chosen font lacks is looked for, in order (TX-05).
FALLBACK: Final[tuple[str, ...]] = (GLOW, SYSTEM, INTER)


@dataclass(frozen=True)
class _Files:
    """A family's file names, by face; ``None`` where it has no such face."""

    regular: str
    bold: str | None = None
    italic: str | None = None
    bold_italic: str | None = None
    #: The files are Windows' own rather than bundled.
    system: bool = False


_FILES: Final[dict[str, _Files]] = {
    GLOW: _Files("GlowSansTC-Normal-Regular.otf", "GlowSansTC-Normal-Bold.otf"),
    GENSEN: _Files("GenSenRounded2TW-R.otf", "GenSenRounded2TW-B.otf"),
    HUNINN: _Files("jf-openhuninn-2.1.ttf"),
    MANTOU: _Files("MantouSans-Regular.ttf"),
    CHENYU: _Files("ChenYuluoyan-2.0-Thin.ttf"),
    INTER: _Files(
        "Inter-Regular.ttf",
        "Inter-SemiBold.ttf",
        "Inter-Italic.ttf",
        "Inter-SemiBoldItalic.ttf",
    ),
    SYSTEM: _Files("msjh.ttc", "msjhbd.ttc", system=True),
}


@dataclass(frozen=True)
class Face:
    """One font file and what has to be done by hand to get the face asked for."""

    path: Path
    #: The family has no bold: thicken the regular face with a stroke (TX-06).
    synthetic_bold: bool = False
    #: The family has no italic: lean the upright face (TX-06).
    slant: bool = False


def system_fonts_dir() -> Path:
    """Return Windows' font folder."""
    return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


@dataclass(frozen=True)
class Library:
    """Where the bundled and the system fonts are looked for."""

    bundled: Path = FONTS_DIR
    system: Path | None = None

    def folder(self, family: str) -> Path:
        """Return the folder *family*'s files are in."""
        if _FILES[family].system:
            return self.system if self.system is not None else system_fonts_dir()
        return self.bundled

    def available(self, family: str) -> bool:
        """Return whether *family*'s regular face is there to be used."""
        return family in _FILES and (self.folder(family) / _FILES[family].regular).is_file()

    def face(self, family: str, bold: bool, italic: bool) -> Face | None:
        """Return the face of *family* for *bold* and *italic*, or ``None``."""
        if not self.available(family):
            return None
        files = _FILES[family]
        folder = self.folder(family)

        def found(name: str | None) -> Path | None:
            return folder / name if name is not None and (folder / name).is_file() else None

        regular = folder / files.regular
        bold_path = found(files.bold)
        if italic:
            italic_path = found(files.bold_italic if bold else files.italic)
            if italic_path is not None:
                return Face(italic_path)
        if bold:
            if bold_path is not None:
                return Face(bold_path, slant=italic)
            return Face(regular, synthetic_bold=True, slant=italic)
        return Face(regular, slant=italic)

    def chain(self, family: str, bold: bool, italic: bool) -> tuple[Face, ...]:
        """Return the face asked for, then the fallbacks, skipping missing ones."""
        chosen = family if family in _FILES else DEFAULT_FAMILY
        order = (chosen,) + tuple(name for name in FALLBACK if name != chosen)
        faces = (self.face(name, bold, italic) for name in order)
        return tuple(face for face in faces if face is not None)


# --------------------------------------------------------------------------
# Reading the files
# --------------------------------------------------------------------------

#: The hinting tables, hidden from FreeType when a font's hinting is broken.
_HINTING_TABLES: Final[frozenset[bytes]] = frozenset({b"fpgm", b"prep", b"cvt "})
#: What a hidden table's tag starts with instead: no table is named so.
_HIDDEN_PREFIX: Final[bytes] = b"zz"
_TTC_TAG: Final[bytes] = b"ttcf"


def _table_directory(data: bytes, offset: int) -> dict[bytes, tuple[int, int]]:
    """Return each table's offset and length in the font starting at *offset*."""
    (count,) = struct.unpack_from(">H", data, offset + 4)
    tables: dict[bytes, tuple[int, int]] = {}
    for index in range(count):
        tag, _checksum, start, length = struct.unpack_from(">4sIII", data, offset + 12 + 16 * index)
        tables[tag] = (start, length)
    return tables


def _first_font(data: bytes) -> int:
    """Return where the first font starts: 0, or the first of a collection."""
    if data[:4] == _TTC_TAG:
        (offset,) = struct.unpack_from(">I", data, 12)
        return int(offset)
    return 0


@lru_cache(maxsize=16)
def _read(path: Path) -> bytes:
    return path.read_bytes()


@lru_cache(maxsize=16)
def codepoints(path: Path) -> frozenset[int]:
    """Return every character *path*'s character map has a glyph for.

    Reads the ``cmap`` table's Unicode subtables, formats 4 and 12; for a
    collection, the first font in it. A file that cannot be read has none.
    """
    try:
        data = _read(path)
        tables = _table_directory(data, _first_font(data))
        start, _length = tables[b"cmap"]
        (count,) = struct.unpack_from(">H", data, start + 2)
        found: set[int] = set()
        for index in range(count):
            platform, encoding, offset = struct.unpack_from(">HHI", data, start + 4 + 8 * index)
            unicode = platform == 0 or (platform == 3 and encoding in (1, 10))
            if not unicode:
                continue
            sub = start + offset
            (kind,) = struct.unpack_from(">H", data, sub)
            if kind == 4:
                found |= _format_4(data, sub)
            elif kind == 12:
                found |= _format_12(data, sub)
        return frozenset(found)
    except (OSError, KeyError, struct.error):
        logger.warning("The character map of %s could not be read", path)
        return frozenset()


def _format_4(data: bytes, sub: int) -> set[int]:
    (segments_x2,) = struct.unpack_from(">H", data, sub + 6)
    segments = segments_x2 // 2
    ends = struct.unpack_from(f">{segments}H", data, sub + 14)
    starts_at = sub + 16 + segments_x2
    starts = struct.unpack_from(f">{segments}H", data, starts_at)
    deltas = struct.unpack_from(f">{segments}h", data, starts_at + segments_x2)
    ranges_at = starts_at + 2 * segments_x2
    range_offsets = struct.unpack_from(f">{segments}H", data, ranges_at)
    found: set[int] = set()
    for index in range(segments):
        first, last = starts[index], ends[index]
        if first == 0xFFFF:
            continue
        for code in range(first, last + 1):
            if range_offsets[index] == 0:
                glyph = (code + deltas[index]) & 0xFFFF
            else:
                where = ranges_at + 2 * index + range_offsets[index] + 2 * (code - first)
                (glyph,) = struct.unpack_from(">H", data, where)
                if glyph:
                    glyph = (glyph + deltas[index]) & 0xFFFF
            if glyph:
                found.add(code)
    return found


def _format_12(data: bytes, sub: int) -> set[int]:
    (groups,) = struct.unpack_from(">I", data, sub + 12)
    found: set[int] = set()
    for index in range(groups):
        first, last, glyph = struct.unpack_from(">III", data, sub + 16 + 12 * index)
        if glyph == 0:
            first += 1
        found.update(range(first, last + 1))
    return found


def _without_hinting(data: bytes) -> bytes | None:
    """Return *data* with its hinting tables hidden, or ``None`` if it has none.

    A font whose hinting program is broken - the bundled handwriting font
    declares fewer hinting functions than it defines - is refused by
    FreeType ("too many function definitions") as soon as a glyph is drawn.
    In a copy in memory the hinting tables are renamed so FreeType draws the
    plain outlines; the file on disk, which is what is redistributed, is left
    as it is (PLAN.md section 6).
    """
    try:
        offset = _first_font(data)
        (count,) = struct.unpack_from(">H", data, offset + 4)
        corrected = bytearray(data)
        hidden = False
        for index in range(count):
            at = offset + 12 + 16 * index
            if bytes(corrected[at : at + 4]) in _HINTING_TABLES:
                corrected[at : at + 2] = _HIDDEN_PREFIX
                hidden = True
        return bytes(corrected) if hidden else None
    except struct.error:
        return None


#: Drawn once when a font is opened, to find out whether FreeType takes it.
_PROBE: Final[str] = "A"


@lru_cache(maxsize=128)
def load(path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return *path* at *size* pixels; Pillow's own font when it cannot be read."""
    if path is not None:
        try:
            font = ImageFont.truetype(str(path), size, index=0)
            font.getbbox(_PROBE)
            return font
        except OSError:
            pass
        try:
            corrected = _without_hinting(_read(path))
            if corrected is not None:
                font = ImageFont.truetype(io.BytesIO(corrected), size, index=0)
                font.getbbox(_PROBE)
                return font
        except OSError:
            pass
        logger.warning("The font %s could not be read", path)
    return ImageFont.load_default(size)


def has_glyph(face: Face, character: str) -> bool:
    """Return whether *face*'s file has a glyph for *character*."""
    return ord(character) in codepoints(face.path)


def split_runs(text: str, chain: tuple[Face, ...]) -> tuple[list[tuple[Face, str]], bool]:
    """Split *text* into runs, each set in the first face of *chain* that has it.

    White space stays with the run it is in. Returns the runs and whether a
    character none of the faces has was found; such a character goes to the
    first face, which draws it as a box.
    """
    if not chain:
        return [], bool(text.strip())
    runs: list[tuple[Face, str]] = []
    missing = False
    for character in text:
        if character.isspace() and runs:
            face = runs[-1][0]
        else:
            face = next((f for f in chain if has_glyph(f, character)), None)
            if face is None:
                missing = missing or not character.isspace()
                face = chain[0]
        if runs and runs[-1][0] == face:
            runs[-1] = (face, runs[-1][1] + character)
        else:
            runs.append((face, character))
    return runs, missing
