from pathlib import Path


# Resolve paths from the repository root rather than the process working
# directory, so local runs and deployed API processes use the same location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PPO_MODEL_PATH = PROJECT_ROOT / "models" / "ppo_market_baseline"
