"""Summarize the saved A2C evaluation allocations; this script does not train models."""

import pandas as pd

from backend.ml.evaluation.evaluate_ppo_experiments import OUTPUT_DIR


INPUT_PATH = OUTPUT_DIR / "market_a2c_v1_normalized_observations_test.csv"
OUTPUT_PATH = OUTPUT_DIR / "a2c_allocation_diagnostics.csv"

ASSETS = ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_PATH}. Run evaluate_final_algorithms.py first; "
            "that evaluates saved checkpoints and does not train them."
        )

    frame = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    target_columns = [f"{asset}_Target_Weight" for asset in ASSETS]
    held_columns = [f"{asset}_Weight" for asset in ASSETS]
    required = ["Date", *target_columns, *held_columns, "Turnover"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing diagnostic columns: {missing}. "
            "Re-run evaluate_final_algorithms.py to regenerate the evaluation CSV."
        )

    if len(frame) != 36:
        raise ValueError(f"Expected 36 monthly rows, found {len(frame)}.")

    rows = []
    for asset, target_col, held_col in zip(ASSETS, target_columns, held_columns):
        target = frame[target_col]
        held = frame[held_col]
        rows.append({
            "asset": asset,
            "average_target_weight": target.mean(),
            "average_held_weight": held.mean(),
            "target_weight_std": target.std(ddof=1),
            "minimum_target_weight": target.min(),
            "maximum_target_weight": target.max(),
            "months_as_largest_target": int(
                (frame[target_columns].idxmax(axis=1) == target_col).sum()
            ),
            "average_absolute_target_weight_change": target.diff().abs().mean(),
        })

    diagnostics = pd.DataFrame(rows).set_index("asset")
    diagnostics.to_csv(OUTPUT_PATH)

    target_weights = frame[target_columns]
    concentration = (target_weights ** 2).sum(axis=1)
    print("A2C allocation diagnostics (36-month evaluation window)")
    print(diagnostics.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nMean monthly allocation HHI: {concentration.mean():.4f}")
    print(f"Mean monthly turnover: {frame['Turnover'].mean():.4f}")
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
