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


_TEST_IDS = {}


def check_test_rows(repo, nb, year, countries):
    """Row-alignment guard: the panel's country_iso sequence for one test year must equal the stored
    outputs/results/<nb>/test_ids.parquet of the seed tree `repo` (sorted by row, filtered on test_year).
    Raises AssertionError on any difference. Read only."""
    key = (str(repo), nb)
    if key not in _TEST_IDS:
        import pandas as pd
        _TEST_IDS[key] = pd.read_parquet(Path(repo) / "outputs" / "results" / nb / "test_ids.parquet",
                                         columns=["test_year", "row", "country_iso"])
    t = _TEST_IDS[key]
    t = t[t.test_year == year].sort_values("row")
    stored = t.country_iso.tolist()
    got = [str(c) for c in countries]
    assert stored == got, (f"panel rows for {nb} {year} do not match {repo}/outputs/results/{nb}/test_ids.parquet "
                           f"({len(got)} panel rows, {len(stored)} stored)")


def out(*parts) -> Path:
    """OUT joined with parts; creates the parent directories. Raises if the result is not inside OUT."""
    p = OUT.joinpath(*[str(x) for x in parts])
    root = Path(OUT).resolve()
    rp = p.resolve()
    if rp != root and root not in rp.parents:
        raise ValueError(f"{p} is outside the v2 output folder {OUT}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
