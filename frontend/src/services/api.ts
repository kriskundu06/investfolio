const API_URL =
  (import.meta.env.VITE_API_URL as string | undefined) ??
  "http://127.0.0.1:8000";

export interface Portfolio {
  SP500: number;
  NASDAQ: number;
  GOLD: number;
  OIL: number;
  NIFTY: number;
}

export interface Performance {
  dates: string[];
  portfolio_value: number[];
  returns: number[];
  drawdown: number[];
}

export interface Metrics {
  total_return?: number;
  cagr: number;
  volatility?: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  calmar?: number;
}

export interface ModelResult {
  name: string;
  total_return: number;
  cagr: number;
  volatility: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  calmar: number;
}

export interface CustomBacktestRequest {
  weights: Portfolio;
  initial_capital: number;
}

export interface CustomBacktestMetrics {
  total_return: number;
  cagr: number;
  volatility: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  calmar: number;
}

export interface CustomBacktestResponse {
  period: {
    start: string;
    end: string;
    months: number;
  };
  initial_capital: number;
  final_value: number;
  profit_loss: number;
  initial_transaction_cost: number;
  initial_turnover: number;
  initial_weights: Portfolio;
  ending_weights: Portfolio;
  metrics: CustomBacktestMetrics;
  asset_contributions: Record<
    keyof Portfolio,
    {
      amount: number;
      percentage_of_profit: number;
    }
  >;
  dates: string[];
  portfolio_values: number[];
  monthly_returns: number[];
  drawdown: number[];
  methodology: {
    type: string;
    transaction_cost_rate: number;
    rebalancing: boolean;
    note: string;
  };
}

async function getJSON<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`);

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);
    throw new Error(
      errorData?.detail || `Request failed (${response.status})`,
    );
  }

  return response.json() as Promise<T>;
}

export function getPortfolio(): Promise<Portfolio> {
  return getJSON<Portfolio>("/portfolio");
}

export function getPerformance(): Promise<Performance> {
  return getJSON<Performance>("/performance");
}

export function getMetrics(): Promise<Metrics> {
  return getJSON<Metrics>("/metrics");
}

export function getComparison(): Promise<ModelResult[]> {
  return getJSON<ModelResult[]>("/comparison");
}

export async function backtestCustomPortfolio(
  request: CustomBacktestRequest,
): Promise<CustomBacktestResponse> {
  const response = await fetch(`${API_URL}/portfolio/backtest`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);
    throw new Error(
      errorData?.detail || "Failed to backtest custom portfolio",
    );
  }

  return response.json() as Promise<CustomBacktestResponse>;
}
