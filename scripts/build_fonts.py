"""Rebuild the self-hosted web fonts from the original OFL font files.

The site ships subsetted WOFF files so it never calls a font CDN. Run this only
if you want to change the character set:

    python scripts/build_fonts.py /path/to/bitter /path/to/firasans

Requires fonttools. Both families are licensed under the SIL Open Font License;
the licence texts sit beside the font files.
"""
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

OUT = Path(__file__).resolve().parent.parent / "causalguard" / "static" / "fonts"

UNICODES = ",".join([
    "U+0020-007E", "U+00A0-00FF", "U+0100-017F",      # Latin
    "U+0300-036F",                                     # combining marks (q-hat)
    "U+0370-03FF",                                     # Greek (Γ, π, λ, Σ, β, ε)
    "U+2010-2027", "U+2030-203A", "U+2070-2079",       # punctuation, superscripts
    "U+20B9", "U+2190-2193",                           # rupee, arrows
    "U+2211-2212", "U+221A", "U+221E", "U+2248", "U+2260", "U+2264-2265",
])

FILES = [
    ("bitter", "Bitter[wght].ttf", "bitter-variable.woff"),
    ("firasans", "FiraSans-Regular.ttf", "firasans-400.woff"),
    ("firasans", "FiraSans-Italic.ttf", "firasans-400-italic.woff"),
    ("firasans", "FiraSans-Medium.ttf", "firasans-500.woff"),
    ("firasans", "FiraSans-SemiBold.ttf", "firasans-600.woff"),
    ("firasans", "FiraSans-Bold.ttf", "firasans-700.woff"),
]


def main(bitter_dir: str, fira_dir: str) -> None:
    sources = {"bitter": Path(bitter_dir), "firasans": Path(fira_dir)}
    OUT.mkdir(parents=True, exist_ok=True)
    for family, name, target in FILES:
        options = subset.Options()
        options.flavor = "woff"
        options.layout_features = ["*"]
        options.name_IDs = ["*"]
        options.notdef_outline = True
        options.unicodes = subset.parse_unicodes(UNICODES)
        font = TTFont(str(sources[family] / name))
        subsetter = subset.Subsetter(options)
        subsetter.populate(unicodes=options.unicodes)
        subsetter.subset(font)
        font.flavor = "woff"
        font.save(str(OUT / target))
        print(f"{target}: {(OUT / target).stat().st_size / 1024:.0f} KB")
    for family, licence in (("bitter", "OFL-Bitter.txt"), ("firasans", "OFL-FiraSans.txt")):
        (OUT / licence).write_text((sources[family] / "OFL.txt").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
