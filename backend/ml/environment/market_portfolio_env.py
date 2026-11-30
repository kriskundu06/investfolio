from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_features.csv"

ASSETS = ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"]
RETURN_COLUMNS = [f"{asset}_return_1m" for asset in ASSETS]


class MarketPortfolioEnv(gym.Env):
    """Monthly portfolio environment with configurable research rewards.

    The defaults preserve the original v1 action range and reward:
    portfolio return less transaction costs. Experimental settings are
    opt-in so existing inference code is not silently changed.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        start_date=None,
        end_date=None,
        transaction_cost=0.001,
        action_bound=1.0,
        turnover_penalty=0.0,
        downside_penalty=0.0,
        downside_target_annual=0.15,
        downside_window=12,
    ):
        super().__init__()

        numeric_settings = {
            "transaction_cost": transaction_cost,
            "action_bound": action_bound,
            "turnover_penalty": turnover_penalty,
            "downside_penalty": downside_penalty,
            "downside_target_annual": downside_target_annual,
        }
        for name, value in numeric_settings.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if transaction_cost < 0:
            raise ValueError("transaction_cost must be non-negative.")
        if action_bound <= 0:
            raise ValueError("action_bound must be positive.")
        if turnover_penalty < 0 or downside_penalty < 0:
            raise ValueError("Reward penalties must be non-negative.")
        if downside_target_annual < 0:
            raise ValueError("downside_target_annual must be non-negative.")
        if not isinstance(downside_window, int) or downside_window < 1:
            raise ValueError("downside_window must be a positive integer.")

        self.transaction_cost = float(transaction_cost)
        self.action_bound = float(action_bound)
        self.turnover_penalty = float(turnover_penalty)
        self.downside_penalty = float(downside_penalty)
        self.downside_target_annual = float(downside_target_annual)
        self.downside_window = downside_window

        if not FEATURES_PATH.exists():
            raise FileNotFoundError(f"Dataset not found: {FEATURES_PATH}")

        self.data = pd.read_csv(FEATURES_PATH, index_col=0)
        self.data.index = pd.to_datetime(self.data.index, errors="raise")
        self.data = self.data.sort_index()

        missing_columns = [c for c in RETURN_COLUMNS if c not in self.data.columns]
        if missing_columns:
            raise ValueError(f"Missing return columns: {missing_columns}")

        if start_date is not None:
            self.data = self.data[self.data.index >= pd.Timestamp(start_date)]
        if end_date is not None:
            self.data = self.data[self.data.index <= pd.Timestamp(end_date)]

        if len(self.data) < 2:
            raise ValueError("At least two monthly observations are required.")
        if self.data.index.has_duplicates:
            raise ValueError("Dataset contains duplicate dates.")
        if not self.data.index.is_monotonic_increasing:
            raise ValueError("Dataset must be chronologically ordered.")

        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in self.data.dtypes):
            raise ValueError("All market features must be numeric.")

        values = self.data.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(
                "Dataset contains NaN or infinite values. Clean the dataset before training."
            )

        self.feature_data = self.data.copy()
        self.return_data = self.data[RETURN_COLUMNS].copy()
        self.n_assets = len(ASSETS)
        self.n_features = len(self.feature_data.columns)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_features + self.n_assets,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-self.action_bound,
            high=self.action_bound,
            shape=(self.n_assets,),
            dtype=np.float32,
        )

        self.current_step = 0
        self.weights = np.ones(self.n_assets, dtype=np.float64) / self.n_assets
        self.recent_returns = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.weights = np.ones(self.n_assets, dtype=np.float64) / self.n_assets
        self.recent_returns = []
        return self._get_observation(), {}

    def _get_observation(self):
        market_features = self.feature_data.iloc[self.current_step].to_numpy(dtype=np.float64)
        return np.concatenate([market_features, self.weights]).astype(np.float32)

    @staticmethod
    def _softmax(action):
        logits = np.asarray(action, dtype=np.float64)
        logits = logits - np.max(logits)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)

    def step(self, action):
        if self.current_step >= len(self.data) - 1:
            raise RuntimeError("Episode has ended. Call reset() before stepping again.")

        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.n_assets,):
            raise ValueError(f"Expected action shape {(self.n_assets,)}, received {action.shape}.")
        if not np.isfinite(action).all():
            raise ValueError("Action contains NaN or infinite values.")

        action = np.clip(action, -self.action_bound, self.action_bound)
        new_weights = self._softmax(action)

        turnover = float(np.abs(new_weights - self.weights).sum())
        transaction_cost = self.transaction_cost * turnover
        turnover_cost = self.turnover_penalty * turnover

        # Action at t is applied to the return observed at t+1.
        next_returns = self.return_data.iloc[self.current_step + 1].to_numpy(dtype=np.float64)
        portfolio_return = float(np.dot(new_weights, next_returns))

        self.recent_returns.append(portfolio_return)
        self.recent_returns = self.recent_returns[-self.downside_window:]
        downside_monthly = float(
            np.sqrt(np.mean(np.minimum(self.recent_returns, 0.0) ** 2))
        )
        downside_annual = downside_monthly * np.sqrt(12.0)
        excess_downside = max(0.0, downside_annual - self.downside_target_annual)
        downside_cost = self.downside_penalty * (excess_downside ** 2)

        reward = (
            portfolio_return
            - transaction_cost
            - turnover_cost
            - downside_cost
        )

        post_return_values = new_weights * (1.0 + next_returns)
        total_value = float(np.sum(post_return_values))
        if not np.isfinite(total_value) or total_value <= 0:
            raise ValueError("Invalid portfolio value after market returns.")

        self.weights = post_return_values / total_value
        self.current_step += 1

        terminated = self.current_step >= len(self.data) - 1
        observation = self._get_observation()

        info = {
            "portfolio_return": portfolio_return,
            "transaction_cost": float(transaction_cost),
            "turnover_penalty_cost": float(turnover_cost),
            "downside_penalty_cost": float(downside_cost),
            "downside_deviation_annual": downside_annual,
            "turnover": turnover,
            # Target weights are the allocation chosen for the next month's
            # return; weights are the post-return drifted portfolio holdings.
            "target_weights": new_weights.copy(),
            "weights": self.weights.copy(),
        }

        return observation, float(reward), terminated, False, info
