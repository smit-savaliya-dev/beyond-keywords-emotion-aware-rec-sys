import argparse

import pandas as pd

import _bootstrap  # noqa: F401
from src.config import M0_NAME, M1_NAME, M2_NAME, M3_NAME, RESULTS, TABLES
from src.evaluation.results_tables import compare_pairs, merge_part

PAIRS = {"valid": [(M1_NAME, M2_NAME), (M2_NAME, M3_NAME)],
         "dev": [(M2_NAME, M3_NAME), (M0_NAME, M3_NAME), (M1_NAME, M3_NAME), (M0_NAME, M2_NAME), (M1_NAME, M2_NAME)]}


def main():
    """Compare the models on the chosen part and merge the rows into the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["valid", "dev"], default="valid")
    args = ap.parse_args()
    comp, user = compare_pairs(RESULTS / "per_impression", PAIRS[args.part], args.part)
    merge_part(TABLES / "m2m3_comparison.csv", comp, args.part)
    merge_part(TABLES / "m2m3_user_level.csv", user, args.part)
    pd.set_option("display.width", 170)
    show = ["model_a", "model_b", "metric", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "dz", "p_holm", "significant_holm"]
    print(f"[{args.part}] B minus A")
    print(comp[comp["metric"].isin(["auc", "mrr", "ndcg@10"])][show].round(5).to_string(index=False))
    print("\nUser-level AUC:")
    print(user[["model_a", "model_b", "users", "mean_diff", "ci_low", "ci_high", "dz", "p"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

# python scripts/steps/04_07_compare_m2m3.py --part valid
# python scripts/steps/04_07_compare_m2m3.py --part dev
