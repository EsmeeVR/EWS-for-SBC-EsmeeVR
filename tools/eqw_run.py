"""Equal country-year weighting robustness check: run the main training loop of 11a or 11b.

Rebuilds the data and feature sets exactly as the notebook setup cells do (11a cells 1, 2, 16, 17,
24, 29; 11b cells 1, 2, 14, 15, 22, 27) and calls ews_common.run_expanding_window with the same
arguments as the notebook's training cell. The notebook diagnostics (LR without dummies, H3, DeLong)
are not rerun: they do not enter the per-country-year scoring.

    python tools/eqw_run.py --nb 11a --seed 42 --eqw 0   # reproduction of the published run
    python tools/eqw_run.py --nb 11a --seed 42 --eqw 1   # equal country-year weights

Writes outputs/eqweight/<nb>/seed<seed>_eqw<0|1>/{proba_store_final.pkl, best_params_log_final.pkl,
results.parquet}. Seed and weighting go through the EWS_SEED / EWS_EQW environment variables read
by ews_common at import.
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--nb", choices=["11a", "11b"], required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--eqw", choices=["0", "1"], required=True)
ap.add_argument("--n-trials", type=int, default=50)
args = ap.parse_args()

os.environ["EWS_SEED"] = str(args.seed)
os.environ["EWS_EQW"] = args.eqw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import pandas as pd  # noqa: E402
import optuna  # noqa: E402
import ews_common as ec  # noqa: E402

assert ec.SEED == args.seed and ec.EQUAL_CY_WEIGHT == (args.eqw == "1")
optuna.logging.set_verbosity(optuna.logging.WARNING)

id_cols = ['bank_id', 'country_iso', 'year']
target = 'crisis'
if args.nb == "11a":
    df = pd.read_parquet(ROOT / "data/engineered/parquet_saves/me_merged_base.parquet")
    macro_cols = ['NGDP_RPCH', 'NGDPD', 'PCPIPCH', 'LUR', 'BCA_NGDPD', 'BIS_REER', 'RXF11FX_REVS',
                  'reer_g', 'fx_g']
    drops_micro = ['x_assets', 'x_equity', 'x_liab', 'x_liab_equity', 'x_loans_net', 'exp_total']
    drops_macro = []
else:
    df = pd.read_parquet(ROOT / "data/engineered/parquet_saves/me_merged_robust.parquet").drop(
        columns=['credit_gap_missing'], errors='ignore')
    macro_cols = ['NGDP_RPCH', 'PCPIPCH', 'LUR', 'BCA_NGDPD', 'BIS_REER', 'RXF11FX_REVS', 'NGDPD',
                  'FS.AST.PRVT.GD.ZS', 'FM.AST.NFRG.CN', 'reer_g', 'fx_g', 'nfa_gdp', 'credit_g',
                  'credit_gap']
    drops_micro = ['x_assets', 'x_equity', 'x_liab', 'x_liab_equity', 'x_loans_net', 'exp_total',
                   'l_loans']
    drops_macro = ['FM.AST.NFRG.CN']

micro_cols = [c for c in df.columns if c not in id_cols + [target] + macro_cols]
all_cols = micro_cols + macro_cols
micro_cols_clean = [c for c in micro_cols if c not in drops_micro]
macro_cols_clean = [c for c in macro_cols if c not in drops_macro]
all_cols_clean = [c for c in all_cols if c not in drops_micro + drops_macro]

country_col = ec.get_country_col(df)
country_dummies = pd.get_dummies(df[country_col], prefix='country', drop_first=True).astype(int)
country_dummy_cols = country_dummies.columns.tolist()
df = pd.concat([df.reset_index(drop=True), country_dummies.reset_index(drop=True)], axis=1)
feature_sets = {'micro': micro_cols_clean, 'macro': macro_cols_clean, 'integrated': all_cols_clean}
feature_sets_lr = {name: cols + country_dummy_cols for name, cols in feature_sets.items()}

splits = ec.expanding_window_split(df, min_train_years=5)
calibration = ec.calibration_split(df, min_train_years=5)
VARIANTS = [('baseline_t1', False), ('rt1', True)]

out = ROOT / f"outputs/eqweight/{args.nb}/seed{args.seed}_eqw{args.eqw}"
out.mkdir(parents=True, exist_ok=True)
print(f"{args.nb} seed={ec.SEED} eqw={ec.EQUAL_CY_WEIGHT} -> {out}", flush=True)
t0 = time.time()
results, best_params_log, proba_store, fi_store = ec.run_expanding_window(
    splits, feature_sets, feature_sets_lr, VARIANTS,
    target=target, country_col=country_col, n_trials=args.n_trials, calibration=calibration,
)
results.to_parquet(out / "results.parquet", index=False)
with open(out / "proba_store_final.pkl", "wb") as f:
    pickle.dump(proba_store, f)
with open(out / "best_params_log_final.pkl", "wb") as f:
    pickle.dump(best_params_log, f)
print(results[results['variant'] == 'baseline_t1'].groupby(['model', 'dataset'])['auroc']
      .mean().round(3).unstack())
print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
