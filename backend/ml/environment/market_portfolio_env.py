
import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np
from pathlib import Path


FEATURES_PATH = Path("data/processed/monthly_features.csv")

ASSETS = ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"]

RETURN_COLUMNS = [
    f"{asset}_return_1m"
    for asset in ASSETS
]


class MarketPortfolioEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        start_date=None,
        end_date=None,
        transaction_cost=0.001
    ):
        super().__init__()

        if not np.isfinite(transaction_cost) or transaction_cost < 0:
            raise ValueError(
                "transaction_cost must be a finite, non-negative number."
            )

        self.transaction_cost = float(transaction_cost)

        # Load monthly market features
        if not FEATURES_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found: {FEATURES_PATH.resolve()}"
            )

        self.data = pd.read_csv(
            FEATURES_PATH,
            index_col=0
        )

        self.data.index = pd.to_datetime(
            self.data.index,
            errors="raise"
        )

        self.data = self.data.sort_index()

        # Validate required return columns
        missing_columns = [
            col for col in RETURN_COLUMNS
            if col not in self.data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing return columns: {missing_columns}"
            )

        # Apply date filters
        if start_date is not None:
            self.data = self.data[
                self.data.index >= pd.Timestamp(start_date)
            ]

        if end_date is not None:
            self.data = self.data[
                self.data.index <= pd.Timestamp(end_date)
            ]

        if len(self.data) < 2:
            raise ValueError(
                "At least two monthly observations are required."
            )

        if not self.data.index.is_monotonic_increasing:
            raise ValueError("Dataset must be chronologically ordered.")

        if self.data.index.has_duplicates:
            raise ValueError("Dataset contains duplicate dates.")

        # All 40 market features
        self.feature_data = self.data.copy()

        # Monthly returns for the five assets
        self.return_data = self.data[RETURN_COLUMNS].copy()

        # Ensure numerical and finite data
        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in self.feature_data.dtypes
        ):
            raise ValueError("All market features must be numeric.")

        if not np.isfinite(self.feature_data.to_numpy(dtype=np.float64)).all():
            raise ValueError(
                "Dataset contains NaN or infinite feature values. "
                "Clean the dataset before training."
            )

        self.n_assets = len(ASSETS)
        self.n_features = len(self.feature_data.columns)

        # Observation = market features + current portfolio weights
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_features + self.n_assets,),
            dtype=np.float32
        )

        # Agent outputs allocation scores
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_assets,),
            dtype=np.float32
        )

        self.current_step = 0

        self.weights = (
            np.ones(self.n_assets, dtype=np.float64)
            / self.n_assets
        )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        self.weights = (
            np.ones(self.n_assets, dtype=np.float64)
            / self.n_assets
        )

        observation = self._get_observation()

        return observation, {}

    def _get_observation(self):

        market_features = self.feature_data.iloc[
            self.current_step
        ].to_numpy(dtype=np.float64)

        observation = np.concatenate(
            [market_features, self.weights]
        )

        return observation.astype(np.float32)

    def _softmax(self, action):

        action = np.asarray(action, dtype=np.float64)

        action = action - np.max(action)

        exp_action = np.exp(action)

        weights = exp_action / np.sum(exp_action)

        return weights

    def step(self, action):

        if self.current_step >= len(self.data) - 1:
            raise RuntimeError(
                "Episode has ended. Call reset() before stepping again."
            )

        action = np.asarray(action, dtype=np.float64)

        if action.shape != (self.n_assets,):
            raise ValueError(
                f"Expected action shape {(self.n_assets,)}, "
                f"received {action.shape}."
            )

        if not np.isfinite(action).all():
            raise ValueError("Action contains NaN or infinite values.")

        # Keep action within the defined action space
        action = np.clip(action, -1.0, 1.0)

        # Convert allocation scores into portfolio weights
        new_weights = self._softmax(action)

        # Calculate portfolio turnover
        turnover = np.sum(
            np.abs(new_weights - self.weights)
        )

        # Transaction cost
        cost = self.transaction_cost * turnover

        # The action decided at month t is evaluated using
        # the returns of month t+1.
        next_returns = self.return_data.iloc[
            self.current_step + 1
        ].to_numpy(dtype=np.float64)

        # Portfolio return for the next month
        portfolio_return = np.dot(
            new_weights,
            next_returns
        )

        # Net reward after transaction costs
        reward = portfolio_return - cost

        # Update portfolio state
        # Calculate portfolio weights after market movements.
        # These are the actual holdings before the next rebalance.

        post_return_values = new_weights * (1.0 + next_returns)

        total_value = np.sum(post_return_values)

        if not np.isfinite(total_value) or total_value <= 0:
             raise ValueError(
                "Invalid portfolio value after market returns.")

        self.weights = post_return_values / total_value

        self.current_step += 1

        terminated = (
            self.current_step >= len(self.data) - 1
        )

        truncated = False

        observation = self._get_observation()

        info = {
            "portfolio_return": float(portfolio_return),
            "transaction_cost": float(cost),
            "turnover": float(turnover),
            "weights": self.weights.copy()
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )
