"""Single source of paths for the v2 downstream analyses (spec 2026-12-06-v2-downstream).

Every v2 script reads the v2 seed trees listed in SEEDS and writes only below OUT through out().
"""
from pathlib import Path

HOME = Path(r"C:\Users\esmvr")
SEEDS = {42: HOME / "thesis-ews-v2", 7: HOME / "thesis-ews-v2-s7", 13: HOME / "thesis-ews-v2-s13",
         27: HOME / "thesis-ews-v2-s27", 99: HOME / "thesis-ews-v2-s99"}
MAIN = SEEDS[42]
FB = HOME / "OneDrive" / "AA MSc Thesis" / "Writing" / "Paper IJF" / "feedback-oct"
OUT = FB / "outputs" / "v2"


def out(*parts) -> Path:
    """OUT joined with parts; creates the parent directories. Raises if the result is not inside OUT."""
    p = OUT.joinpath(*[str(x) for x in parts])
    root = Path(OUT).resolve()
    rp = p.resolve()
    if rp != root and root not in rp.parents:
        raise ValueError(f"{p} is outside the v2 output folder {OUT}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
