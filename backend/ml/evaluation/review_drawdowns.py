"""Final drawdown review for A2C and passive benchmarks.

Reads saved evaluation/attribution CSVs only. Does not load or train models.
"""

import numpy as np
import pandas as pd

from backend.ml.evaluation.evaluate_ppo_experiments import OUTPUT_DIR


STRATEGY_FILES = {
    "A2C": "market_a2c_v1_normalized_observations_test.csv",
    "Equal Weight": "equal_weight_test.csv",
    "Buy and Hold": "buy_and_hold_test.csv",
}
ATTRIBUTION_FILE = "a2c_monthly_attribution.csv"


def load_returns(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the saved-checkpoint evaluation and attribution scripts first."
        )
    frame = pd.read_csv(path, parse_dates=["Date"])
    required = {"Date", "Portfolio_Return"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path.name} must contain Date and Portfolio_Return.")
    frame = frame.sort_values("Date").reset_index(drop=True)
    if len(frame) != 36 or frame["Date"].duplicated().any():
        raise ValueError(f"{path.name} must contain 36 unique monthly rows.")
    returns = frame["Portfolio_Return"].astype(float).to_numpy()
    if not np.isfinite(returns).all() or np.any(1.0 + returns <= 0):
        raise ValueError(f"{path.name} contains invalid monthly returns.")
    return frame, returns


def drawdown_series(returns):
    wealth = np.cumprod(1.0 + returns)
    prior_peaks = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[:-1]
    drawdowns = wealth / prior_peaks - 1.0
    return wealth, prior_peaks, drawdowns


def extract_episodes(dates, wealth, prior_peaks, drawdowns):
    episodes = []
    active = False
    start = trough = None

    for index, drawdown in enumerate(drawdowns):
        if drawdown < -1e-12 and not active:
            active = True
            start = index
            trough = index
        elif active and drawdown < drawdowns[trough]:
            trough = index

        recovered = active and (drawdown >= -1e-12)
        if recovered:
            peak_value = prior_peaks[start]
            episodes.append({
                "peak_date": dates[start - 1] if start > 0 else dates[start],
                "drawdown_start": dates[start],
                "trough_date": dates[trough],
                "recovery_date": dates[index],
                "maximum_drawdown": float(drawdowns[trough]),
                "months_to_trough": int(trough - start + 1),
                "months_to_recovery": int(index - start + 1),
                "recovered": True,
                "prior_peak_wealth": float(peak_value),
            })
            active = False

    if active:
        peak_value = prior_peaks[start]
        episodes.append({
            "peak_date": dates[start - 1] if start > 0 else dates[start],
            "drawdown_start": dates[start],
            "trough_date": dates[trough],
            "recovery_date": pd.NaT,
            "maximum_drawdown": float(drawdowns[trough]),
            "months_to_trough": int(trough - start + 1),
            "months_to_recovery": np.nan,
            "recovered": False,
            "prior_peak_wealth": float(peak_value),
        })
    return episodes


def main():
    summaries = []
    episode_rows = []
    a2c_frame = None
    a2c_drawdowns = None

    for strategy, filename in STRATEGY_FILES.items():
        frame, returns = load_returns(OUTPUT_DIR / filename)
        wealth, peaks, drawdowns = drawdown_series(returns)
        worst_index = int(np.argmin(drawdowns))
        summaries.append({
            "strategy": strategy,
            "max_drawdown": float(drawdowns[worst_index]),
            "max_drawdown_trough_date": frame.loc[worst_index, "Date"],
            "worst_month_return": float(np.min(returns)),
            "worst_month_date": frame.loc[int(np.argmin(returns)), "Date"],
            "months_with_negative_returns": int((returns < 0).sum()),
            "months_underwater": int((drawdowns < -1e-12).sum()),
            "ending_wealth_from_1": float(wealth[-1]),
        })
        for episode in extract_episodes(
            frame["Date"].tolist(), wealth, peaks, drawdowns
        ):
            episode_rows.append({"strategy": strategy, **episode})

        if strategy == "A2C":
            a2c_frame = frame
            a2c_drawdowns = drawdowns

    summary = pd.DataFrame(summaries).set_index("strategy")
    episodes = pd.DataFrame(episode_rows)
    summary_path = OUTPUT_DIR / "final_drawdown_summary.csv"
    episodes_path = OUTPUT_DIR / "drawdown_episodes.csv"
    summary.to_csv(summary_path)
    episodes.to_csv(episodes_path, index=False)

    attribution_path = OUTPUT_DIR / ATTRIBUTION_FILE
    if not attribution_path.exists():
        raise FileNotFoundError(
            f"Missing {attribution_path}. Run attribute_a2c_returns.py first."
        )
    attribution = pd.read_csv(attribution_path, parse_dates=["Date"])
    if a2c_frame is None or a2c_drawdowns is None:
        raise RuntimeError("A2C drawdown series was not generated.")

    attribution = attribution.merge(
        pd.DataFrame({
            "Date": a2c_frame["Date"],
            "A2C_Drawdown": a2c_drawdowns,
        }),
        on="Date",
        how="left",
        validate="one_to_one",
    )
    worst_a2c_index = int(np.argmin(a2c_drawdowns))
    worst_a2c_date = a2c_frame.loc[worst_a2c_index, "Date"]
    worst_a2c_row = attribution.loc[attribution["Date"] == worst_a2c_date].iloc[0]

    contribution_columns = [
        f"{asset}_Net_Contribution"
        for asset in ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"]
    ]
    worst_month_contributions = pd.DataFrame({
        "asset": ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"],
        "net_contribution_pct_points": [
            float(worst_a2c_row[column]) * 100 for column in contribution_columns
        ],
    }).sort_values("net_contribution_pct_points")

    worst_month_path = OUTPUT_DIR / "a2c_worst_drawdown_month_attribution.csv"
    worst_month_contributions.to_csv(worst_month_path, index=False)

    print("Final drawdown comparison (2023-2025)")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nDrawdown episodes")
    if episodes.empty:
        print("No drawdown episodes.")
    else:
        print(episodes[[
            "strategy", "drawdown_start", "trough_date", "recovery_date",
            "maximum_drawdown", "months_to_recovery", "recovered"
        ]].to_string(index=False))
    print(f"\nA2C maximum drawdown trough: {worst_a2c_date.date()}")
    print("Asset net contributions in that month (percentage points):")
    print(worst_month_contributions.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {episodes_path}")
    print(f"Saved: {worst_month_path}")
    print("\nCaution: drawdown episodes are measured only within the 36-month evaluation window.")
    print("A drawdown already in progress at the window start may have its true prior peak outside this window.")


if __name__ == "__main__":
    main()
