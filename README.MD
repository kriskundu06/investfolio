# InvestFolio
### Reinforcement Learning–Powered Portfolio Management

InvestFolio is an end-to-end portfolio research and decision-support application that uses deep reinforcement learning to generate asset-allocation recommendations across five market assets. It combines a custom Gymnasium trading environment, trained Stable-Baselines3 policies, a FastAPI inference and backtesting API, and a React dashboard.

**[Launch InvestFolio](https://portfolio-manager-eight-nu.vercel.app/)** · **[API documentation](https://portfolio-manager-api-kyez.onrender.com/docs)**

> **Disclaimer:** InvestFolio is an educational and research project, not investment advice. Its outputs are based on historical data and model assumptions. They are not guarantees of future returns and should not be used as the sole basis for investment decisions.

---

## Overview

The application currently serves four saved reinforcement-learning policies:

| Model | Role |
|---|---|
| **A2C v1** | Default recommendation model; uses saved observation-normalization statistics |
| **PPO** | Existing market-only PPO baseline |
| **SAC v1** | Soft Actor-Critic baseline; uses saved observation-normalization statistics |
| **SAC v2** | SAC experiment trained with a 200,000-timestep budget; uses its own saved normalization statistics |

The environment models a monthly portfolio containing five assets:

- S&P 500 (**SP500**)
- NASDAQ
- Gold (**GOLD**)
- Oil (**OIL**)
- NIFTY

The agent observes engineered market features and current portfolio weights, then produces allocation actions. Actions are converted into long-only portfolio weights using a softmax transformation.

## Features

- **Multi-model inference:** request portfolio recommendations from A2C, PPO, SAC v1, or SAC v2.
- **Portfolio allocation dashboard:** view the latest model-generated weights across the five assets.
- **Historical performance analysis:** inspect model backtests and risk/performance metrics.
- **Model comparison:** compare the recorded results for RL models and benchmark strategies.
- **Custom portfolio backtesting:** submit asset weights and initial capital to simulate a buy-and-hold portfolio over the supported historical window.
- **Saved-checkpoint inference:** the API loads existing model checkpoints and normalization statistics; serving a request does not train or update a model.

## Architecture

```text
Historical market data
        |
        v
Feature engineering and monthly feature dataset
        |
        v
Custom Gymnasium MarketPortfolioEnv
        |
        v
Stable-Baselines3 policies
  A2C | PPO | SAC v1 | SAC v2
        |
        v
Saved checkpoints (+ VecNormalize statistics where required)
        |
        v
FastAPI backend
  |       |          |             |
  v       v          v             v
Portfolio Performance Comparison Custom backtest
recommend. analysis    results
        |
        v
React + TypeScript dashboard
```

### Technology stack

| Layer | Technologies |
|---|---|
| Reinforcement learning | Python, Gymnasium, Stable-Baselines3 |
| Numerical/data processing | NumPy, pandas |
| Deep learning | PyTorch (CPU build in production) |
| Backend/API | FastAPI, Uvicorn |
| Frontend | React, TypeScript, Vite |
| Charts | Recharts |
| Deployment | Vercel (frontend), Render (backend) |
| Model artifact storage | Git LFS |

## Repository structure

```text
investfolio/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── routes/
│   │   │   ├── portfolio.py
│   │   │   ├── performance.py
│   │   │   ├── comparison.py
│   │   │   └── custom_backtest.py
│   │   └── services/
│   │       └── model_inference.py
│   └── ml/
│       ├── config.py
│       ├── data/
│       ├── environment/
│       │   └── market_portfolio_env.py
│       ├── features/
│       ├── training/
│       ├── evaluation/
│       └── backtesting/
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── ppo_market_baseline.zip
│   ├── a2c_market_v1.zip
│   ├── a2c_market_v1_vecnormalize.pkl
│   ├── sac_market_v1.zip
│   ├── sac_market_v1_vecnormalize.pkl
│   ├── sac_market_v2.zip
│   └── sac_market_v2_vecnormalize.pkl
├── frontend/
│   └── src/
│       ├── components/
│       ├── services/
│       └── App.tsx
├── requirements.txt
└── README.MD
```

Model files are tracked with **Git LFS**. Clone the repository with Git LFS installed and initialized so that the actual checkpoint files, rather than pointer files, are downloaded.

## Run locally

### Prerequisites

- Python compatible with the pinned dependencies in `requirements.txt`
- Node.js and npm
- Git and Git LFS

### 1. Clone the repository

```bash
git lfs install
git clone https://github.com/kriskundu06/investfolio.git
cd investfolio
git lfs pull
```

### 2. Start the backend

Create and activate a virtual environment from the repository root.

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 3. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
```

Create a `.env` file inside `frontend/` and point the frontend to the backend:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Then run:

```bash
npm run dev
```

Vite will print the local frontend URL (normally `http://localhost:5173`).

## API reference

Base URL: `https://portfolio-manager-api-kyez.onrender.com`

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service status and supported models |
| GET | `/portfolio?model=a2c` | Allocation weights |
| GET | `/portfolio/recommendation?model=a2c` | Recommendation with model metadata and as-of date |
| GET | `/performance?model=a2c` | Historical performance series and metrics |
| GET | `/metrics?model=a2c` | Performance metrics only |
| GET | `/comparison` | Recorded cross-model and benchmark comparison |
| POST | `/portfolio/backtest` | Backtest a custom allocation |

The `model` query parameter accepts `a2c`, `ppo`, `sac`, or `sac_v2` for model-specific inference and performance routes.

### Custom portfolio backtest example

`POST /portfolio/backtest`

Request body:

```json
{
  "weights": {
    "SP500": 0.30,
    "NASDAQ": 0.25,
    "GOLD": 0.20,
    "OIL": 0.10,
    "NIFTY": 0.15
  },
  "initial_capital": 100000
}
```

Weights must contain all five supported assets, be non-negative, and sum to 1.0 (100%). The backtest uses the historical data window and transaction-cost assumptions configured by the backend.

## Evaluation methodology and interpretation

The performance and comparison endpoints use a **January 2023–December 2025 (36-month)** historical evaluation window. The comparison endpoint serves recorded experiment results; the model-specific performance endpoint runs the saved policy over the configured evaluation data.

**Important limitation:** this 2023–2025 window was repeatedly used during model selection. It is not an untouched final holdout. The reported metrics are historical experiment results, not evidence of expected future performance. Comparisons are sensitive to the dataset, assumptions, transaction costs, and evaluation methodology.

Metrics exposed by the API include:

- Total return and compound annual growth rate (CAGR)
- Annualized volatility
- Sharpe and Sortino ratios
- Maximum drawdown
- Calmar ratio

The custom portfolio backtest is a separate buy-and-hold simulation. Its assumptions and methodology should not be conflated with the reinforcement-learning policy evaluation.

## Deployment

The production application is split across two existing services:

| Component | Platform | URL |
|---|---|---|
| Frontend | Vercel | [portfolio-manager-eight-nu.vercel.app](https://portfolio-manager-eight-nu.vercel.app/) |
| Backend | Render | [portfolio-manager-api-kyez.onrender.com](https://portfolio-manager-api-kyez.onrender.com/) |
| API docs | Render | [OpenAPI / Swagger UI](https://portfolio-manager-api-kyez.onrender.com/docs) |

The production backend uses a CPU-only PyTorch build and loads the committed model artifacts. A2C and SAC policies also require their corresponding saved `VecNormalize` statistics.

## Research inspiration

This project was inspired by the research direction described in:

**HARLF: Hierarchical Reinforcement Learning and Lightweight LLM-Driven Sentiment Integration for Financial Portfolio Optimization**

[Read the paper on arXiv](https://arxiv.org/pdf/2507.18560)

The paper provided research inspiration. The implementation, data pipeline, environment, model experiments, API, and frontend in this repository are independently developed; this repository should not be interpreted as a reproduction of the paper.

## Future improvements

- Add an untouched out-of-sample evaluation period.
- Expand robustness checks across market regimes and transaction-cost assumptions.
- Improve experiment reproducibility with versioned datasets and model metadata.
- Add automated API and frontend integration tests.
- Document data sources, licensing, and update cadence in detail.

## Author

**Krishanu Kundu**

- GitHub: [@kriskundu06](https://github.com/kriskundu06)
- Project repository: [github.com/kriskundu06/investfolio](https://github.com/kriskundu06/investfolio)

---

If you find the project interesting, feel free to explore the live demo and repository.
