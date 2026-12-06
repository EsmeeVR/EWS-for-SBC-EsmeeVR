"""Run the equal country-year weighting check for all five v2 seeds, then score it.

Loops seeds 42, 7, 13, 27, 99 x nb 11a, 11b x eqw 0, 1 by calling tools/eqw_run.py from THIS tree
(every seed runs from here via EWS_SEED, see tests/test_eqw_seed_equality.py). A run is skipped when
all three of its output files already exist. Prints one line per run and ALL DONE, then calls
tools/eqw_score.py.

    py -3.12 tools/paper_v2/eqw_run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 7, 13, 27, 99]
NBS = ["11a", "11b"]
EQWS = [0, 1]
FILES = ["proba_store_final.pkl", "best_params_log_final.pkl", "results.parquet"]


def run_dir(nb, seed, eqw):
    return ROOT / "outputs" / "eqweight" / nb / f"seed{seed}_eqw{eqw}"


def done(nb, seed, eqw):
    d = run_dir(nb, seed, eqw)
    return all((d / f).exists() for f in FILES)


def main():
    for seed in SEEDS:
        for nb in NBS:
            for eqw in EQWS:
                tag = f"{nb} seed={seed} eqw={eqw}"
                if done(nb, seed, eqw):
                    print(f"SKIP {tag} (complete)", flush=True)
                    continue
                t0 = time.time()
                subprocess.run([sys.executable, str(ROOT / "tools" / "eqw_run.py"), "--nb", nb,
                                "--seed", str(seed), "--eqw", str(eqw)], check=True, cwd=ROOT)
                print(f"RAN  {tag} in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("ALL DONE", flush=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "eqw_score.py")], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
