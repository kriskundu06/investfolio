import { useCallback, useEffect, useState } from "react";

import {
  getPortfolioRecommendation,
  getPerformance,
  backtestCustomPortfolio,
  type ModelKey,
  type Portfolio,
  type PortfolioRecommendation,
  type Performance,
  type CustomBacktestResponse,
} from "./services/api";

import PerformanceChart from "./components/PerformanceChart";
import AllocationChart from "./components/AllocationChart";
import ModelComparison from "./components/ModelComparison";
import PerformanceAnalysis from "./components/PerformanceAnalysis";
import InvestmentPlanner from "./components/InvestmentPlanner";

type Page = "dashboard" | "investment" | "performance" | "comparison" | "about";

function App() {
  const [page, setPage] = useState<Page>("dashboard");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [portfolio, setPortfolio] = useState<Portfolio | null>(null);
  const [recommendation, setRecommendation] = useState<PortfolioRecommendation | null>(null);
  const [performance, setPerformance] = useState<Performance | null>(null);
  const [selectedBacktest, setSelectedBacktest] = useState<CustomBacktestResponse | null>(null);

  const [selectedPortfolioType, setSelectedPortfolioType] = useState<ModelKey | "custom">("a2c");
  const [selectedModel, setSelectedModel] = useState<ModelKey>("a2c");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  const handleSavePortfolio = async (
    weights: Portfolio,
    initialCapital: number,
    mode: ModelKey | "custom",
  ) => {
    try {
      const result = await backtestCustomPortfolio({
        weights,
        initial_capital: initialCapital,
      });

      setSelectedBacktest(result);
      setSelectedPortfolioType(mode);
      setPage("dashboard");
    } catch (err) {
      console.error("Portfolio backtest error:", err);
      window.alert(
        err instanceof Error
          ? err.message
          : "Unable to backtest this portfolio. Please try again.",
      );
    }
  };

  const loadData = useCallback(async () => {
    try {
      setLoading(true);
      setError(false);

      const [portfolioData, performanceData] =
        await Promise.all([
          getPortfolioRecommendation(selectedModel),
          getPerformance(selectedModel),
        ]);

      setRecommendation(portfolioData);
      setPortfolio(portfolioData.weights);
      setPerformance(performanceData);
    } catch (err) {
      console.error("API error:", err);
      setError(true);
    } finally {
      setLoading(false);
    }
  }, [selectedModel]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) {
    return (
      <div className="min-h-screen bg-[#0b1120] text-slate-100 flex items-center justify-center">
        <div className="text-center">
          <div className="mx-auto mb-4 h-6 w-6 animate-spin rounded-full border-2 border-slate-200 border-t-slate-700" />

          <p className="text-sm font-medium">
            Loading portfolio data
          </p>

          <p className="mt-1 text-xs text-slate-500">
            Connecting to the analysis service
          </p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen bg-[#0b1120] text-slate-100 flex items-center justify-center px-6">
        <div className="w-full max-w-md border border-slate-200 bg-white p-8 text-center shadow-sm">
          <p className="text-sm font-semibold text-red-600">
            Connection error
          </p>

          <h2 className="mt-2 text-xl font-semibold">
            Unable to load portfolio data
          </h2>

          <p className="mt-3 text-sm leading-6 text-slate-500">
            The FastAPI backend could not be reached. Check that the backend
            is running and try again.
          </p>

          <button
            onClick={loadData}
            className="mt-6 border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-50"
          >
            Try again
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell min-h-screen bg-[#0b1120] text-slate-100">

      {/* Header */}
      <header className="app-header border-b border-slate-200 bg-white">
        <div className="flex min-h-[68px] items-center justify-between px-6 lg:px-8">

          <div>
            <h1 className="text-lg font-semibold tracking-tight">
              InvestFolio
            </h1>

            <p className="mt-0.5 text-xs text-slate-500">
              Intelligent portfolio planning with reinforcement learning
            </p>
          </div>

          <button
            type="button"
            className="inline-flex h-10 w-10 flex-col items-center justify-center gap-1.5 border border-[#4a4a4a] text-white transition hover:bg-[#303030] md:hidden"
            aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-navigation"
            onClick={() => setMobileMenuOpen((open) => !open)}
          >
            <span className={"block h-0.5 w-5 bg-current transition-transform " + (mobileMenuOpen ? "translate-y-2 rotate-45" : "")} />
            <span className={"block h-0.5 w-5 bg-current transition-opacity " + (mobileMenuOpen ? "opacity-0" : "opacity-100")} />
            <span className={"block h-0.5 w-5 bg-current transition-transform " + (mobileMenuOpen ? "-translate-y-2 -rotate-45" : "")} />
          </button>

        </div>
      </header>

      {mobileMenuOpen && (
        <nav id="mobile-navigation" className="border-b border-[#303030] bg-[#181818] px-4 py-3 shadow-lg md:hidden" aria-label="Mobile navigation">
          <p className="px-4 pb-2 pt-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-500">Overview</p>
          {([["investment", "Investment Planner", "planner"], ["dashboard", "Dashboard", "dashboard"], ["performance", "Performance", "performance"], ["comparison", "Research & Experiments", "research"]] as const).map(([key, label, icon]) => (
            <button
              key={key}
              type="button"
              onClick={() => { setPage(key); setMobileMenuOpen(false); }}
              className={"mb-1 flex min-h-12 w-full items-center gap-3 border-l-2 px-4 py-3 text-left text-sm font-semibold tracking-wide transition last:mb-0 " + (page === key ? "border-red-500 bg-[#303030] text-white" : "border-transparent bg-[#242424] text-slate-300 hover:bg-[#383838] hover:text-white")}
            >
              <NavIcon name={icon} />
              <span>{label}</span>
            </button>
          ))}
          <p className="px-4 pb-2 pt-6 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-500">Project</p>
          <button
            type="button"
            onClick={() => { setPage("about"); setMobileMenuOpen(false); }}
            className={"flex min-h-12 w-full items-center gap-3 border-l-2 px-4 py-3 text-left text-sm font-semibold tracking-wide transition " + (page === "about" ? "border-red-500 bg-[#303030] text-white" : "border-transparent bg-[#242424] text-slate-300 hover:bg-[#383838] hover:text-white")}
          >
            <NavIcon name="about" />
            <span>About</span>
          </button>
        </nav>
      )}

      <div className="flex">

        {/* Sidebar */}
        <aside className="app-sidebar hidden min-h-[calc(100vh-68px)] w-56 shrink-0 border-r border-slate-200 bg-white md:block">

          <div className="p-5">

            <p className="mb-3 px-3 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-400">
              Overview
            </p>

            <nav className="space-y-0.5">

              <NavButton
                icon="planner"
                label="Investment Planner"
                active={page === "investment"}
                onClick={() => setPage("investment")}
              />

              <NavButton
                icon="dashboard"
                label="Dashboard"
                active={page === "dashboard"}
                onClick={() => setPage("dashboard")}
              />

              <NavButton
                icon="performance"
                label="Performance"
                active={page === "performance"}
                onClick={() => setPage("performance")}
              />

              <NavButton
                icon="research"
                label="Research & Experiments"
                active={page === "comparison"}
                onClick={() => setPage("comparison")}
              />

            </nav>

            <p className="mb-3 mt-8 px-3 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-400">
              Project
            </p>

            <nav>
              <NavButton
                icon="about"
                label="About"
                active={page === "about"}
                onClick={() => setPage("about")}
              />
            </nav>

          </div>

          <div className="absolute bottom-0 w-56 border-t border-slate-200 px-5 py-4">
            <p className="text-[11px] text-slate-400">
              Research prototype
            </p>

            <p className="mt-1 text-xs text-slate-500">
              Historical backtest analysis
            </p>
          </div>

        </aside>

        {/* Main content */}
        <main className="min-w-0 flex-1 px-5 py-7 lg:px-10 lg:py-9">

          {page === "dashboard" && (
            <Dashboard
              portfolio={portfolio}
              performance={performance}
              selectedBacktest={selectedBacktest}
              selectedPortfolioType={selectedPortfolioType}
              selectedModel={selectedModel}
              recommendationAsOf={recommendation?.as_of ?? null}
            />
          )}

          {page === "investment" && portfolio && (
            <InvestmentPlanner
              portfolio={portfolio}
              selectedModel={selectedModel}
              onModelChange={setSelectedModel}
              onSavePortfolio={handleSavePortfolio}
            />
          )}

          {page === "performance" && performance && (
            <PerformancePage performance={performance} />
          )}

          {page === "comparison" && (
            <ComparisonPage />
          )}

          {page === "about" && (
            <AboutPage />
          )}

        </main>
      </div>
    </div>
  );
}

/* ---------------- Navigation ---------------- */

function NavIcon({ name }: { name: "planner" | "dashboard" | "performance" | "research" | "about" }) {
  const common = { width: 18, height: 18, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true as const };
  const paths = {
    planner: <><rect x="4" y="3" width="16" height="18" rx="1" /><path d="M8 7h8M8 11h3M8 15h8M8 18h5" /></>,
    dashboard: <><rect x="3" y="3" width="8" height="8" /><rect x="13" y="3" width="8" height="5" /><rect x="13" y="10" width="8" height="11" /><rect x="3" y="13" width="8" height="8" /></>,
    performance: <><path d="M3 20h18" /><path d="m5 16 5-5 4 3 6-8" /><path d="M16 6h4v4" /></>,
    research: <><circle cx="10.5" cy="10.5" r="6.5" /><path d="m16 16 5 5M8 10h5M10.5 7.5v5" /></>,
    about: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></>,
  };
  return <svg {...common}>{paths[name]}</svg>;
}

function NavButton({
  icon,
  label,
  active,
  onClick,
}: {
  icon: "planner" | "dashboard" | "performance" | "research" | "about";
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className={"flex min-h-12 w-full items-center gap-3 border-l-2 px-4 py-3 text-left text-xs font-semibold tracking-wide transition " + (
        active
          ? "border-red-500 bg-[#303030] text-white"
          : "border-transparent text-slate-400 hover:bg-[#242424] hover:text-white"
      )}
    >
      <NavIcon name={icon} />
      <span>{label}</span>
    </button>
  );
}

/* ---------------- Dashboard ---------------- */

function Dashboard({
  portfolio,
  performance,
  selectedBacktest,
  selectedPortfolioType,
  selectedModel,
  recommendationAsOf,
}: {
  portfolio: Portfolio | null;
  performance: Performance | null;
  selectedBacktest: CustomBacktestResponse | null;
  selectedPortfolioType: ModelKey | "custom";
  selectedModel: ModelKey;
  recommendationAsOf: string | null;
}) {
  const activePortfolio = selectedBacktest?.initial_weights ?? portfolio;
  const activeMetrics = selectedBacktest?.metrics ?? performance?.metrics ?? null;
  const activeDates = selectedBacktest?.dates ?? performance?.dates;
  const activeValues =
    selectedBacktest?.portfolio_values ?? performance?.portfolio_value;

  const isBacktestActive = selectedBacktest !== null;

  return (
    <div className="mx-auto flex min-h-[calc(100vh-68px)] max-w-7xl flex-col">
      <PageHeading
        eyebrow={isBacktestActive ? "Selected portfolio" : "Overview"}
        title={
          isBacktestActive
            ? selectedPortfolioType === "custom"
              ? "Your custom portfolio"
              : `${selectedPortfolioType.toUpperCase()} recommended portfolio`
            : "Portfolio overview"
        }
        description={
          isBacktestActive
            ? `Historical backtest from ${selectedBacktest.period.start} to ${selectedBacktest.period.end}. This dashboard reflects the portfolio you saved in the Investment Planner.`
            : `Latest ${selectedModel.toUpperCase()} allocation from market features dated ${recommendationAsOf ?? "the latest available observation"}. Historical performance below is evaluated with the same selected policy over ${performance?.period.start ?? "2023-01"} to ${performance?.period.end ?? "2025-12"}.`
        }
      />

      {isBacktestActive && (
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border border-indigo-400/20 bg-indigo-500/5 px-4 py-3">
          <div>
            <p className="text-sm font-medium text-slate-100">
              {selectedPortfolioType === "custom"
                ? "Custom allocation backtest"
                : `${selectedPortfolioType.toUpperCase()}-seeded buy-and-hold backtest`}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Initial capital: ₹
              {selectedBacktest.initial_capital.toLocaleString("en-IN")}
              {" · "}Buy-and-hold · No periodic rebalancing
            </p>
          </div>
          <button
            onClick={() => window.print()}
            className="border border-slate-700 px-3 py-2 text-xs text-slate-300 transition hover:bg-slate-800"
          >
            Print dashboard
          </button>
        </div>
      )}

      {activeMetrics && (
        <section className="mb-10 grid grid-cols-2 border-y border-slate-200 bg-white md:grid-cols-3 xl:grid-cols-6">
          <MetricBlock
            label="Total return"
            value={`${((isBacktestActive ? selectedBacktest.metrics.total_return : activeMetrics.total_return ?? 0) * 100).toFixed(2)}%`}
          />
          <MetricBlock
            label="CAGR"
            value={`${(activeMetrics.cagr * 100).toFixed(2)}%`}
          />
          <MetricBlock
            label="Annual volatility"
            value={`${((activeMetrics.volatility ?? 0) * 100).toFixed(2)}%`}
          />
          <MetricBlock
            label="Sharpe ratio"
            value={activeMetrics.sharpe.toFixed(2)}
          />
          <MetricBlock
            label="Sortino ratio"
            value={activeMetrics.sortino.toFixed(2)}
          />
          <MetricBlock
            label="Maximum drawdown"
            value={`${(activeMetrics.max_drawdown * 100).toFixed(2)}%`}
          />
        </section>
      )}
      {isBacktestActive && (
        <section className="mb-10 grid grid-cols-2 gap-px border border-slate-800 bg-slate-800 sm:grid-cols-4">
          <div className="bg-[#111827] p-4">
            <p className="text-xs text-slate-400">Initial capital</p>
            <p className="mt-2 text-lg font-semibold text-slate-100">
              ₹{selectedBacktest.initial_capital.toLocaleString("en-IN")}
            </p>
          </div>
          <div className="bg-[#111827] p-4">
            <p className="text-xs text-slate-400">Final value</p>
            <p className="mt-2 text-lg font-semibold text-slate-100">
              ₹{selectedBacktest.final_value.toLocaleString("en-IN", {
                maximumFractionDigits: 0,
              })}
            </p>
          </div>
          <div className="bg-[#111827] p-4">
            <p className="text-xs text-slate-400">Profit / loss</p>
            <p className={`mt-2 text-lg font-semibold ${
              selectedBacktest.profit_loss >= 0
                ? "text-emerald-400"
                : "text-red-400"
            }`}>
              {selectedBacktest.profit_loss >= 0 ? "+" : "−"}₹
              {Math.abs(selectedBacktest.profit_loss).toLocaleString("en-IN", {
                maximumFractionDigits: 0,
              })}
            </p>
          </div>
          <div className="bg-[#111827] p-4">
            <p className="text-xs text-slate-400">Sortino ratio</p>
            <p className="mt-2 text-lg font-semibold text-slate-100">
              {selectedBacktest.metrics.sortino.toFixed(2)}
            </p>
          </div>
        </section>
      )}

      {activePortfolio && (
        <section className="mb-10">
          <SectionTitle
            title="Portfolio allocation"
            description={
              isBacktestActive
                ? "Initial weights used for this historical backtest."
                : `Portfolio weights generated by ${selectedModel.toUpperCase()}.`
            }
          />
          <div className="border-y border-slate-200 bg-white">
            <AllocationRow name="S&P 500" value={activePortfolio.SP500} />
            <AllocationRow name="NASDAQ" value={activePortfolio.NASDAQ} />
            <AllocationRow name="Gold" value={activePortfolio.GOLD} />
            <AllocationRow name="Oil" value={activePortfolio.OIL} />
            <AllocationRow name="NIFTY" value={activePortfolio.NIFTY} />
          </div>
        </section>
      )}

      {activePortfolio && activeDates && activeValues && (
        <section className="grid grid-cols-1 items-start gap-8 xl:grid-cols-[1fr_1.25fr]">
          <AllocationChart
            SP500={activePortfolio.SP500}
            NASDAQ={activePortfolio.NASDAQ}
            GOLD={activePortfolio.GOLD}
            OIL={activePortfolio.OIL}
            NIFTY={activePortfolio.NIFTY}
          />
          <PerformanceChart dates={activeDates} values={activeValues} />
        </section>
      )}

      {isBacktestActive && (
        <section className="mt-10">
          <SectionTitle
            title="Asset contributions"
            description="Historical contribution of each asset to the portfolio's profit or loss."
          />
          <div className="border-y border-slate-200 bg-white">
            {(["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"] as const).map(
              (asset) => {
                const item = selectedBacktest.asset_contributions[asset];
                const labels: Record<typeof asset, string> = {
                  SP500: "S&P 500",
                  NASDAQ: "NASDAQ",
                  GOLD: "Gold",
                  OIL: "Oil",
                  NIFTY: "NIFTY",
                };

                return (
                  <div
                    key={asset}
                    className="flex items-center justify-between gap-4 border-b border-slate-100 px-5 py-4 last:border-b-0"
                  >
                    <span className="text-sm font-medium text-slate-700">
                      {labels[asset]}
                    </span>
                    <div className="text-right">
                      <p className="text-sm font-medium tabular-nums text-slate-900">
                        {item.amount < 0 ? "−" : "+"}₹
                        {Math.abs(item.amount).toLocaleString("en-IN", {
                          maximumFractionDigits: 0,
                        })}
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        {item.percentage_of_profit.toFixed(1)}% of net P/L
                      </p>
                    </div>
                  </div>
                );
              },
            )}
          </div>
        </section>
      )}

      <p className="mt-8 text-xs leading-5 text-slate-500">
        Historical backtest results are not forecasts or guarantees of future
        performance. This project is for research and educational purposes,
        not financial advice.
      </p>

      <footer className="mt-auto pt-8 text-right text-xs text-slate-400">
        Made with <span className="text-red-500">♥</span> by Krishanu Kundu
      </footer>
    </div>
  );
}

/* ---------------- Performance ---------------- */

function PerformancePage({
  performance,
}: {
  performance: Performance;
}) {
  return (
    <div className="mx-auto max-w-7xl">

      <PageHeading
        eyebrow="Analysis"
        title="Performance"
        description={`Historical ${performance.model.toUpperCase()} policy evaluation · ${performance.period.start} to ${performance.period.end} · ${performance.period.months} months.`}
      />

      <PerformanceAnalysis
        dates={performance.dates}
        portfolioValue={performance.portfolio_value}
        returns={performance.returns}
        drawdown={performance.drawdown}
      />

    </div>
  );
}

/* ---------------- Comparison ---------------- */

function ComparisonPage() {
  return (
    <div className="mx-auto max-w-7xl">

      <PageHeading
        eyebrow="Research"
        title="Research & experiments"
        description="Compare A2C, PPO and SAC experiments against passive benchmarks, with their evaluation limitations clearly identified."
      />

      <ModelComparison />

    </div>
  );
}

/* ---------------- About ---------------- */

function AboutPage() {
  return (
    <div className="mx-auto max-w-5xl">

      <PageHeading
        eyebrow="Project"
        title="About this project"
        description="An end-to-end multi-algorithm reinforcement learning system for multi-asset portfolio management."
      />

      <div className="space-y-10">

        <section>
          <SectionTitle title="Overview" />

          <p className="max-w-3xl text-[15px] leading-7 text-slate-600">
            This project explores whether reinforcement learning can learn
            useful portfolio allocation policies across multiple asset
            classes. PPO, SAC and A2C agents interact with a custom Gymnasium environment
            and learn portfolio weights from historical market features.
          </p>

          <p className="mt-4 max-w-3xl text-[15px] leading-7 text-slate-600">
            The evaluated strategies were trained on historical data and compared on the 2023–2025 evaluation window, which was subsequently used for model selection. Additional sentiment-based experiments were conducted
            using financial news features. A2C produced the strongest reported RL result in the 2023–2025 evaluation window.
          </p>
        </section>

        <section>
          <SectionTitle
            title="Pipeline"
            description="From historical data to the portfolio dashboard."
          />

          <div className="border-y border-slate-200 bg-white">

            <PipelineRow number="01" text="Market data" />
            <PipelineRow number="02" text="Feature engineering" />
            <PipelineRow number="03" text="Gymnasium portfolio environment" />
            <PipelineRow number="04" text="PPO, SAC and A2C training" />
            <PipelineRow number="05" text="Backtesting" />
            <PipelineRow number="06" text="Risk and performance analysis" />
            <PipelineRow number="07" text="FastAPI" />
            <PipelineRow number="08" text="React dashboard" />

          </div>
        </section>

        <section>
          <SectionTitle title="Experiment design" />

          <div className="grid grid-cols-1 border-y border-slate-200 bg-white sm:grid-cols-2 lg:grid-cols-4">

            <ExperimentBlock
              title="Training"
              value="2008–2020"
            />

            <ExperimentBlock
              title="Unused gap"
              value="2021–2022"
            />

            <ExperimentBlock
              title="Final test"
              value="2023–2025"
            />

            <ExperimentBlock
              title="Data after 2025"
              value="Not included"
            />

          </div>
        </section>

        <section>
          <SectionTitle title="Asset universe" />

          <div className="grid grid-cols-1 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-5">

            <AssetBlock name="S&P 500" description="US equities" />
            <AssetBlock name="NASDAQ" description="US technology equities" />
            <AssetBlock name="Gold" description="Commodity" />
            <AssetBlock name="Oil" description="Energy commodity" />
            <AssetBlock name="NIFTY" description="Indian equities" />

          </div>
        </section>

        <section>
          <SectionTitle
            title="Final model comparison"
            description="The completed 2023–2025 evaluation of the selected RL policies against passive portfolio benchmarks."
          />

          <p className="max-w-3xl text-[15px] leading-7 text-slate-600">
            A2C produced the strongest return and risk-adjusted results among
            the evaluated reinforcement-learning models. It exceeded the
            passive benchmarks in CAGR, total return, Sortino and Calmar,
            while Buy and Hold retained a slightly higher Sharpe ratio and
            lower volatility and maximum drawdown. PPO and both SAC versions
            remain available for comparison.
          </p>

          <div className="mt-5 overflow-x-auto border-y border-slate-200 bg-white">
            <table className="w-full min-w-[680px] text-sm">
              <thead className="bg-slate-50 text-xs font-medium text-slate-500">
                <tr>
                  <th className="px-5 py-4 text-left">Strategy</th>
                  <th className="px-5 py-4 text-right">CAGR</th>
                  <th className="px-5 py-4 text-right">Sharpe</th>
                  <th className="px-5 py-4 text-right">Max drawdown</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                <ResultRow
                  model="A2C v1 · Default"
                  cagr="22.68%"
                  sharpe="2.38"
                  drawdown="−5.51%"
                />
                <ResultRow
                  model="Buy and Hold"
                  cagr="20.57%"
                  sharpe="2.39"
                  drawdown="−4.49%"
                />
                <ResultRow
                  model="Equal Weight"
                  cagr="18.79%"
                  sharpe="2.21"
                  drawdown="−5.00%"
                />
                <ResultRow
                  model="SAC v1"
                  cagr="15.81%"
                  sharpe="1.36"
                  drawdown="−7.66%"
                />
                <ResultRow
                  model="SAC v2 · 200k steps"
                  cagr="14.76%"
                  sharpe="1.26"
                  drawdown="−8.32%"
                />
                <ResultRow
                  model="PPO v1"
                  cagr="14.30%"
                  sharpe="1.17"
                  drawdown="−11.53%"
                />
              </tbody>
            </table>
          </div>

          <p className="mt-3 max-w-3xl text-xs leading-5 text-slate-500">
            Evaluation window: January 2023–December 2025 (36 monthly
            observations). A2C results use one training seed. This period was
            used during model selection and is not an untouched final holdout;
            results should therefore be interpreted as research findings,
            not evidence of guaranteed future performance.
          </p>
        </section>

        <section>
          <SectionTitle title="Technology" />

          <div className="flex flex-wrap gap-2">

            {[
              "Python",
              "Pandas",
              "NumPy",
              "Gymnasium",
              "Stable-Baselines3",
              "PPO",
              "FastAPI",
              "React",
              "TypeScript",
              "Tailwind CSS",
              "Recharts",
            ].map((item) => (
              <span
                key={item}
                className="border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600"
              >
                {item}
              </span>
            ))}

          </div>
        </section>

        <section className="border-t border-slate-200 pt-7">

          <p className="text-xs leading-5 text-slate-500">
            This is a research and educational project. Historical backtest
            performance does not guarantee future results and the displayed
            allocations should not be interpreted as financial advice.
          </p>

        </section>

      </div>
    </div>
  );
}

/* ---------------- Reusable UI ---------------- */

function PageHeading({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="page-heading mb-10">

      <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.15em] text-slate-400">
        {eyebrow}
      </p>

      <h2 className="text-3xl font-semibold tracking-tight text-slate-900">
        {title}
      </h2>

      <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
        {description}
      </p>

    </div>
  );
}

function SectionTitle({
  title,
  description,
}: {
  title: string;
  description?: string;
}) {
  return (
    <div className="mb-4">

      <h3 className="text-base font-semibold text-slate-900">
        {title}
      </h3>

      {description && (
        <p className="mt-1 text-xs text-slate-500">
          {description}
        </p>
      )}

    </div>
  );
}

function MetricBlock({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="border-b border-slate-200 px-5 py-5 sm:border-r lg:border-b-0">
      <p className="text-xs text-slate-500">
        {label}
      </p>

      <p className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
        {value}
      </p>
    </div>
  );
}

function AllocationRow({
  name,
  value,
}: {
  name: string;
  value: number;
}) {
  return (
    <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4 last:border-b-0">

      <span className="text-sm font-medium text-slate-700">
        {name}
      </span>

      <div className="flex items-center gap-4">

        <div className="hidden h-1.5 w-32 overflow-hidden bg-slate-100 sm:block">
          <div
            className="h-full bg-blue-700"
            style={{ width: `${value * 100}%` }}
          />
        </div>

        <span className="w-14 text-right text-sm font-medium tabular-nums text-slate-900">
          {(value * 100).toFixed(1)}%
        </span>

      </div>

    </div>
  );
}

function PipelineRow({
  number,
  text,
}: {
  number: string;
  text: string;
}) {
  return (
    <div className="flex items-center gap-5 border-b border-slate-100 px-5 py-4 last:border-b-0">

      <span className="w-6 font-mono text-xs text-slate-400">
        {number}
      </span>

      <span className="text-sm text-slate-700">
        {text}
      </span>

    </div>
  );
}

function ExperimentBlock({
  title,
  value,
}: {
  title: string;
  value: string;
}) {
  return (
    <div className="border-b border-slate-200 px-5 py-5 lg:border-b-0 lg:border-r last:border-r-0">
      <p className="text-xs text-slate-500">
        {title}
      </p>

      <p className="mt-2 font-medium text-slate-900">
        {value}
      </p>
    </div>
  );
}

function AssetBlock({
  name,
  description,
}: {
  name: string;
  description: string;
}) {
  return (
    <div className="bg-white p-5">
      <p className="text-sm font-semibold text-slate-900">
        {name}
      </p>

      <p className="mt-1 text-xs text-slate-500">
        {description}
      </p>
    </div>
  );
}

function ResultRow({
  model,
  cagr,
  sharpe,
  drawdown,
}: {
  model: string;
  cagr: string;
  sharpe: string;
  drawdown: string;
}) {
  return (
    <div className="grid grid-cols-4 border-b border-slate-100 px-5 py-4 text-sm last:border-b-0">

      <span className="font-medium text-slate-800">
        {model}
      </span>

      <span className="text-right tabular-nums text-slate-700">
        {cagr}
      </span>

      <span className="text-right tabular-nums text-slate-700">
        {sharpe}
      </span>

      <span className="text-right tabular-nums text-slate-700">
        {drawdown}
      </span>

    </div>
  );
}

export default App;