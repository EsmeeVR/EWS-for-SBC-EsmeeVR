r"""Run every v2 downstream analysis in order (spec 2026-12-06-v2-downstream), unattended.

    py -3.12 tools/paper_v2/run_all.py [--only cheap chain eqw loco] [--dry-run]

Step groups, in order:
  cheap  fb02, fb08, fb19, fb21 (2011-12), fb21 (2010-12), fb23
  chain  fb04_run_all -> fb03 -> fb05 -> fb06 -> fb07 -> fb15 (the chain stops at the first failure)
  eqw    eqw_run_all (loops the equal-weighting runs, then calls tools/eqw_score.py)
  loco   move outputs/precrisis aside (per tree, only if precrisis_pre_v2 does not exist yet), then
         tools/precrisis_loco.py for seeds 42, 7, 13, 27, 99 (lag 1), then tools/precrisis_evaluate.py --lag 1

A failed step is logged and the run continues, except that the chain stops. Each step's stdout/stderr is appended to
FB/outputs/v2/logs/<step>.log (one '===== run start' header per run). Progress log: C:\Users\esmvr\v2_downstream.log ('[dd-mm HH:MM]' lines), last line
'ALL DONE'. Windows is kept awake (SetThreadExecutionState) while the process runs. Never stages or commits anything.
--dry-run prints the commands and the move plan and touches nothing.
"""
import argparse
import datetime
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

PKG = Path(__file__).resolve().parent
MAIN = v2paths.MAIN
PY = ["py", "-3.12"]
LOG = v2paths.HOME / "v2_downstream.log"
GROUPS = ["cheap", "chain", "eqw", "loco"]
SEEDS = [42, 7, 13, 27, 99]


def script(name, *args):
    return PY + [str(PKG / name), *args]


def steps():
    """List of (group, step name, command, cwd)."""
    s = [("cheap", "fb02_v2", script("fb02_v2.py"), MAIN),
         ("cheap", "fb08_v2", script("fb08_v2.py"), MAIN),
         ("cheap", "fb19_v2", script("fb19_v2.py"), MAIN),
         ("cheap", "fb21_v2_2011-12", script("fb21_v2.py", "2011-12"), MAIN),
         ("cheap", "fb21_v2_2010-12", script("fb21_v2.py", "2010-12"), MAIN),
         ("cheap", "fb23_v2", script("fb23_v2.py"), MAIN)]
    for n in ("fb04_run_all_v2", "fb03_v2", "fb05_v2", "fb06_v2", "fb07_v2", "fb15_v2"):
        s.append(("chain", n, script(n + ".py"), MAIN))
    s.append(("eqw", "eqw_run_all", script("eqw_run_all.py"), MAIN))
    for seed in SEEDS:
        root = "." if seed == 42 else str(v2paths.SEEDS[seed])
        s.append(("loco", f"precrisis_loco_seed{seed}",
                  PY + [str(MAIN / "tools" / "precrisis_loco.py"), "--root", root, "--seed", str(seed), "--lag", "1"], MAIN))
    s.append(("loco", "precrisis_evaluate",
              PY + [str(MAIN / "tools" / "precrisis_evaluate.py"), "--lag", "1"], MAIN))
    return s


def move_precrisis_aside(trees, dry_run=False):
    """Move <tree>/outputs/precrisis to <tree>/outputs/precrisis_pre_v2 unless precrisis_pre_v2 already exists
    (then precrisis is v2 work and is left alone). Never deletes. Returns a list of message strings."""
    msgs = []
    for tree in trees:
        src = Path(tree) / "outputs" / "precrisis"
        dst = Path(tree) / "outputs" / "precrisis_pre_v2"
        if dst.exists():
            msgs.append(f"{tree}: precrisis_pre_v2 exists, precrisis left alone")
        elif not src.exists():
            msgs.append(f"{tree}: no outputs/precrisis, nothing to move")
        else:
            if not dry_run:
                shutil.move(str(src), str(dst))
            msgs.append(f"{tree}: {'would move' if dry_run else 'moved'} {src} -> {dst}")
    return msgs


class Runner:
    def __init__(self, dry_run):
        self.dry = dry_run
        if not dry_run:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    def say(self, m):
        line = f"[{datetime.datetime.now():%d-%m %H:%M}] {m}"
        if self.dry:
            print(line, flush=True)
            return
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def run(self, name, cmd, cwd):
        if self.dry:
            print(f"DRY {name}: cwd={cwd} :: {' '.join(cmd)}", flush=True)
            return 0
        self.say(f"START {name}")
        try:
            # append mode with a run-start header, so a restart keeps the earlier step logs
            with open(v2paths.out("logs", f"{name}.log"), "a", encoding="utf-8") as f:
                f.write(f"\n===== run start {datetime.datetime.now():%d-%m-%Y %H:%M:%S} :: {' '.join(cmd)} =====\n")
                f.flush()
                rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
        except Exception as e:  # launch failure (py not found, log not writable, ...)
            self.say(f"FAILED {name} (could not run: {type(e).__name__}: {e})")
            return -1
        self.say(f"{'DONE' if rc == 0 else 'FAILED'} {name} (exit {rc})")
        return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=GROUPS, help="step groups to run (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="print commands, run and move nothing")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    groups = a.only or GROUPS
    r = Runner(a.dry_run)
    try:
        run_groups(r, groups, a.dry_run)
    except BaseException as e:  # last resort: make the failure visible in the log
        r.say(f"FAILED runner aborted ({type(e).__name__}: {e})")
        raise
    finally:
        r.say("ALL DONE")
        if not a.dry_run:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def run_groups(r, groups, dry_run):
    chain_ok = True
    for g in GROUPS:
        if g not in groups:
            continue
        r.say(f"GROUP {g}")
        if g == "loco":
            try:
                for m in move_precrisis_aside([v2paths.SEEDS[s] for s in SEEDS], dry_run=dry_run):
                    r.say("MOVE " + m)
            except Exception as e:
                r.say(f"FAILED move-aside ({type(e).__name__}: {e}); LOCO group aborted, no LOCO step launched")
                continue
        evaluate_ok = True
        for grp, name, cmd, cwd in steps():
            if grp != g:
                continue
            if g == "chain" and not chain_ok:
                r.say(f"SKIPPED {name} (earlier chain step failed)")
                continue
            if name == "precrisis_evaluate" and not evaluate_ok:
                r.say(f"SKIPPED {name} (a LOCO run failed)")
                continue
            rc = r.run(name, cmd, cwd)
            if rc != 0:
                if g == "chain":
                    chain_ok = False
                if g == "loco":
                    evaluate_ok = False


if __name__ == "__main__":
    main()
