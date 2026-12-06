r"""Granularity claims (5.2 and supplement table supp:bootstrap-cy) on 2011-2012: the number/claim part of fb15.
Numbers: country-year levels from outputs/v2/window2011/C_countryyear_per_model_year.csv, bootstrap differences from
fb06_window_2011.xlsx sheet C_bootstrap_2011_12 (both written by fb06_v2).
Claims of the 15-11 version, checked against the v2 data (seed 42 unless stated):
  - micro gains in every specification; macro and integrated move less and in both directions
  - micro first in every specification and seed, with and without LR (NEW in v2: not among the original's asserts)
  - micro gap to both others excludes zero in every specification and seed
  - integrated vs macro excludes zero in 5 of 20 seed x specification combinations
  - country model = bank-level macro in seed 42, below micro and integrated in 5/5 (fb06 txt, printed there)

v2 copy (06-12-2026): ONLY the computation and claim checks. Dropped: every edit of 05_results.tex and
supplement.tex, the backup copy under old/, and the log entry in the feedback markdown. Changed: the original's
asserts are recorded as PASS/FAIL lines (so one failing claim does not hide the other numbers), and the numbers the
15-11 text quoted (gains per spec, micro-vs-others bootstrap counts) are printed. Output:
outputs/v2/fb15_granularity_claims.txt.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
lines = []


def say(*a):
    lines.append(" ".join(str(x) for x in a))


def check(label, ok):
    say(f"[{'PASS' if ok else 'FAIL'}] {label}")


MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]
W = v2paths.out("window2011")
C = pd.read_csv(W / "C_countryyear_per_model_year.csv")
C = C[C.year.isin([2011, 2012]) & C.model.isin(MODELS) & C.config.isin(CONFIGS)]
cy = C.groupby(["spec", "seed", "config", "model"]).auroc.mean().groupby(["spec", "seed", "config"]).mean().unstack()
A = pd.read_csv(W / "A_bankyear_per_model.csv")
A = A[(A.window == "2011-12") & (A.variant == "baseline_t1") & A.model.isin(MODELS) & A.config.isin(CONFIGS)]
bk = A.groupby(["spec", "seed", "config"]).auroc.mean().unstack()
gain = (cy - bk).xs(42, level="seed")
say("Country-year minus bank-year six-model mean AUROC, 2011-2012, seed 42:")
say(gain[CONFIGS].round(3).to_string())
say("\nCountry-year six-model mean AUROC, 2011-2012, seed 42:")
say(cy.xs(42, level="seed")[CONFIGS].round(3).to_string())
say("")
check("micro gains most in every specification", bool((gain["micro"] > gain[["macro", "integrated"]].max(axis=1)).all()))
check("micro gain > 0.1 in every specification", bool((gain["micro"] > 0.1).all()))
check("macro or integrated falls in at least one specification", bool((gain[["macro", "integrated"]] < 0).any().any()))
first = cy[CONFIGS].idxmax(axis=1).eq("micro").groupby("spec").sum()
say(f"micro first (six models), seeds of 5 per spec: {first.to_dict()}")
check("micro first in every specification and seed", bool((first == 5).all()))

B = pd.read_excel(W / "fb06_window_2011.xlsx", sheet_name="C_bootstrap_2011_12")
mic = B[B["diff"].str.startswith("micro")]
say(f"micro-vs-other bootstrap intervals excluding zero: {int(mic.excludes_zero.sum())} of {len(mic)}")
check("micro gap excludes zero in every specification and seed", bool(mic.excludes_zero.all()))
n_im = int(B[B["diff"] == "integrated - macro"].excludes_zero.sum())
say(f"integrated - macro excludes zero in {n_im} of {int((B['diff'] == 'integrated - macro').sum())} seed x spec combinations")
check("integrated vs macro excludes zero in 5 of 20", n_im == 5)
x = B[(B.spec == "base_l1") & (B.seed == 42)]
say("\nbase_l1, seed 42 bootstrap (point [lo, hi]):")
for _, r in x.iterrows():
    say(f"  {r['diff']}: {r.point:.3f} [{r.lo:.3f}, {r.hi:.3f}]")

txt = "\n".join(lines)
v2paths.out("fb15_granularity_claims.txt").write_text(txt, encoding="utf-8")
print(txt)
