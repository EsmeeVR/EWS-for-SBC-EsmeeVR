"""Refit the calibration window for 11a-d in all five v2 seed worktrees (fb04_v2.py), 20 fits.

Python version of fb04_run_all.sh. Skips a fit only when its v2 calibration pickle already exists in outputs/v2/calib.
Prints one line per fit (the fb04_v2 result line, or FAILED) and ALL DONE. Each fit runs in its own process.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
FB04 = Path(__file__).resolve().parent / "fb04_v2.py"
CALIB = v2paths.out("calib")

n_failed = 0
for seed in (42, 7, 13, 27, 99):
    for nb in ("11a", "11b", "11c", "11d"):
        if (CALIB / f"calib_{nb}_seed{seed}.pkl").exists():
            continue
        r = subprocess.run([sys.executable, str(FB04), str(v2paths.SEEDS[seed]), nb, str(seed), str(CALIB)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        hits = [ln for ln in r.stdout.splitlines() if ln.startswith("seed")]
        if r.stderr:
            v2paths.out("logs", "fb04", f"{nb}_seed{seed}.err").write_text(r.stderr, encoding="utf-8")
        if r.returncode == 0 and hits:
            print(hits[-1], flush=True)
        else:
            tail = " | ".join(r.stderr.strip().splitlines()[-5:])
            n_failed += 1
            print(f"FAILED seed {seed} {nb} (return code {r.returncode}) {tail}", flush=True)
print("ALL DONE" if not n_failed else f"DONE WITH {n_failed} FAILED FIT(S)")
sys.exit(1 if n_failed else 0)
