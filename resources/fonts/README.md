# Fonts

Latin text and numbers use **Inter** (SIL Open Font License 1.1); Chinese text
uses Microsoft JhengHei, which ships with Windows and is therefore not included
here (PLAN.md 13.2).

Four static files are bundled, taken unchanged from the official Inter 4.1
release (https://github.com/rsms/inter/releases/tag/v4.1), from `extras/ttf`
in its zip:

```
resources/fonts/Inter-Regular.ttf          weight 400
resources/fonts/Inter-SemiBold.ttf         weight 600
resources/fonts/Inter-Italic.ttf           weight 400, italic
resources/fonts/Inter-SemiBoldItalic.ttf   weight 600, italic
```

The upright two are the weights `ui/theme.py` asks for; all four register
under the one family name `Inter`, which is first in the font stack, so the
interface picks them up with no further wiring. The italics are for the
watermark's italic (PLAN.md 2.9 W-04, added 2026-11-06); `core/watermark.py`
reads these files directly, and slants the upright face if an italic is
missing. `main.py` registers the `Inter-*` files in
this folder at start-up and carries on without them if they are missing, in
which case the interface falls back to Segoe UI.

## Fonts for text on photos

The text feature (PLAN.md 2.14) can set text in five Chinese fonts, all under
the SIL Open Font License 1.1, shipped exactly as published - not subset and
not renamed, since the OFL lets a modified font keep none of its reserved
names. Sources, versions and licences are in `THIRD_PARTY_NOTICES.md`; each
licence file is in `licenses/fonts`.

```
resources/fonts/GlowSansTC-Normal-Regular.otf   Glow Sans TC, regular
resources/fonts/GlowSansTC-Normal-Bold.otf      Glow Sans TC, bold
resources/fonts/GenSenRounded2TW-R.otf          GenSen Rounded 2 TW, regular
resources/fonts/GenSenRounded2TW-B.otf          GenSen Rounded 2 TW, bold
resources/fonts/jf-openhuninn-2.1.ttf           jf open huninn 2.1
resources/fonts/MantouSans-Regular.ttf          Mantou Sans
resources/fonts/ChenYuluoyan-2.0-Thin.ttf       Chenyuluoyan Thin 2.0
```

`core/fonts.py` reads them directly; the interface registers them only when
the text panel's font menu is first shown.

The licence is recorded in `THIRD_PARTY_NOTICES.md` and its full text is in
`licenses/OFL-1.1.txt`. Adding a weight means adding its file here; nothing
else has to change.
