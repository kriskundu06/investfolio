
import { useEffect, useMemo, useState } from "react";
import {
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import type { ModelKey, Portfolio } from "../services/api";

type AssetKey = keyof Portfolio;

type Asset = {
  key: AssetKey;
  name: string;
  color: string;
};

const ASSETS: Asset[] = [
  { key: "SP500", name: "S&P 500", color: "#60a5fa" },
  { key: "NASDAQ", name: "NASDAQ", color: "#f472b6" },
  { key: "GOLD", name: "Gold", color: "#fbbf24" },
  { key: "OIL", name: "Crude Oil", color: "#94a3b8" },
  { key: "NIFTY", name: "NIFTY 50", color: "#34d399" },
];

const formatINR = (value: number) =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value);

function toPercentWeights(
  portfolio: Portfolio,
): Record<AssetKey, number> {
  return {
    SP500: portfolio.SP500 * 100,
    NASDAQ: portfolio.NASDAQ * 100,
    GOLD: portfolio.GOLD * 100,
    OIL: portfolio.OIL * 100,
    NIFTY: portfolio.NIFTY * 100,
  };
}

function AllocationDonut({
  weights,
  title,
}: {
  weights: Record<AssetKey, number>;
  title: string;
}) {
  const data = ASSETS.map((asset) => ({
    name: asset.name,
    value: Math.max(0, weights[asset.key]),
    color: asset.color,
  }));

  return (
    <section className="rounded-2xl border border-slate-700 bg-[#111827] p-5">
      <h3 className="text-sm font-semibold text-slate-100">
        {title}
      </h3>

      <p className="mt-1 text-xs text-slate-400">
        Allocation across the five supported assets.
      </p>

      <div className="h-60">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              innerRadius={58}
              outerRadius={88}
              paddingAngle={2}
              stroke="#111827"
              strokeWidth={3}
            >
              {data.map((item) => (
                <Cell key={item.name} fill={item.color} />
              ))}
            </Pie>

            <Tooltip
              contentStyle={{
                backgroundColor: "#1e293b",
                border: "1px solid #475569",
                borderRadius: "10px",
                color: "#f1f5f9",
              }}
              formatter={(value) =>
                `${Number(value ?? 0).toFixed(2)}%`
              }
            />
          </PieChart>
        </ResponsiveContainer>
      </div>

      <div className="space-y-3">
        {data.map((item) => (
          <div
            key={item.name}
            className="flex items-center justify-between text-xs"
          >
            <span className="flex items-center gap-2 text-slate-300">
              <span
                className="h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: item.color }}
              />
              {item.name}
            </span>

            <span className="font-medium tabular-nums text-slate-100">
              {item.value.toFixed(2)}%
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

type InvestmentPlannerProps = {
  portfolio: Portfolio;
  selectedModel: ModelKey;
  onModelChange: (model: ModelKey) => void;
  onSavePortfolio: (
    weights: Portfolio,
    initialCapital: number,
    mode: ModelKey | "custom",
  ) => Promise<void>;
};

export default function InvestmentPlanner({
  portfolio,
  selectedModel,
  onModelChange,
  onSavePortfolio,
}: InvestmentPlannerProps) {
  const recommendedWeights = useMemo(
    () => toPercentWeights(portfolio),
    [portfolio],
  );

  const [capitalInput, setCapitalInput] = useState("500000");

  const [customWeights, setCustomWeights] = useState<Record<AssetKey, number>>(
    () => toPercentWeights(portfolio),
  );

  useEffect(() => {
    setCustomWeights(toPercentWeights(portfolio));
  }, [portfolio]);

  const [activeMode, setActiveMode] = useState<
    "recommended" | "custom"
  >("recommended");
  const [isSaving, setIsSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const capital = Math.max(0, Number(capitalInput) || 0);

  const customTotal = ASSETS.reduce(
    (total, asset) => total + customWeights[asset.key],
    0,
  );

  const customIsValid =
    ASSETS.every(
      (asset) =>
        Number.isFinite(customWeights[asset.key]) &&
        customWeights[asset.key] >= 0 &&
        customWeights[asset.key] <= 100,
    ) && Math.abs(customTotal - 100) < 0.011;

  const selectedWeights =
    activeMode === "recommended" ? recommendedWeights : customWeights;

  const updateCustomWeight = (
    key: AssetKey,
    rawValue: string,
  ) => {
    if (rawValue.trim() === "") {
      setCustomWeights((current) => ({
        ...current,
        [key]: 0,
      }));
      return;
    }

    const parsed = Number(rawValue);

    if (!Number.isFinite(parsed)) return;

    setCustomWeights((current) => ({
      ...current,
      [key]: Math.min(100, Math.max(0, parsed)),
    }));
  };

  const resetCustomWeights = () => {
    setCustomWeights(recommendedWeights);
  };

  const normalizeCustomWeights = () => {
    if (customTotal <= 0) return;

    const normalized = ASSETS.map((asset) => ({
      key: asset.key,
      value: Number(
        (
          (customWeights[asset.key] / customTotal) *
          100
        ).toFixed(2),
      ),
    }));

    const roundedTotal = normalized.reduce(
      (sum, item) => sum + item.value,
      0,
    );

    normalized[0].value = Number(
      (
        normalized[0].value +
        100 -
        roundedTotal
      ).toFixed(2),
    );

    setCustomWeights(
      normalized.reduce(
        (result, item) => ({
          ...result,
          [item.key]: item.value,
        }),
        {} as Record<AssetKey, number>,
      ),
    );
  };

  const saveAndViewDashboard = async () => {
    if (capital <= 0 || (activeMode === "custom" && !customIsValid)) {
      return;
    }

    const weights: Portfolio = {
      SP500: selectedWeights.SP500 / 100,
      NASDAQ: selectedWeights.NASDAQ / 100,
      GOLD: selectedWeights.GOLD / 100,
      OIL: selectedWeights.OIL / 100,
      NIFTY: selectedWeights.NIFTY / 100,
    };

    setIsSaving(true);
    setSaveError(null);

    try {
      await onSavePortfolio(
        weights,
        capital,
        activeMode === "recommended" ? selectedModel : "custom",
      );
    } catch (error) {
      setSaveError(
        error instanceof Error
          ? error.message
          : "Unable to run the portfolio backtest. Please try again.",
      );
    } finally {
      setIsSaving(false);
    }
  };

  const downloadAllocation = () => {
    const rows = [
      ["Asset", "Weight (%)", "Investment (INR)"],
      ...ASSETS.map((asset) => [
        asset.name,
        selectedWeights[asset.key].toFixed(2),
        (
          (capital * selectedWeights[asset.key]) /
          100
        ).toFixed(2),
      ]),
    ];

    const csv = rows.map((row) => row.join(",")).join("\n");

    const blob = new Blob([csv], {
      type: "text/csv;charset=utf-8;",
    });

    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");

    anchor.href = url;
    anchor.download = "investfolio-allocation.csv";
    anchor.click();

    URL.revokeObjectURL(url);
  };

  return (
    <div className="mx-auto max-w-7xl">

      {/* Page Heading */}
      <div className="mb-8">
        <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.15em] text-indigo-400">
          Portfolio tools
        </p>

        <h2 className="text-3xl font-semibold tracking-tight text-slate-100">
          Investment planner
        </h2>

        <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-400">
          Explore recommendations from A2C, PPO and SAC models, or create a
          separate custom portfolio. Custom changes never modify
          the model recommendation.
        </p>
      </div>

      {/* Investment Capital */}
      <section className="mb-7 rounded-2xl border border-slate-700 bg-[#111827] p-5 sm:p-6">
        <label
          htmlFor="investment-capital"
          className="block text-sm font-semibold text-slate-100"
        >
          Investment amount
        </label>

        <p className="mt-1 text-xs text-slate-400">
          Enter a hypothetical investment amount in Indian rupees.
        </p>

        <div className="mt-4 flex max-w-xl items-center overflow-hidden rounded-lg border border-slate-600 bg-slate-900 focus-within:border-indigo-400">
          <span className="border-r border-slate-700 px-4 py-3 text-sm text-slate-400">
            ₹
          </span>

          <input
            id="investment-capital"
            type="number"
            min="0"
            step="1000"
            inputMode="numeric"
            value={capitalInput}
            onChange={(event) =>
              setCapitalInput(event.target.value)
            }
            className="w-full bg-transparent px-4 py-3 text-lg font-semibold tabular-nums text-slate-100 outline-none placeholder:text-slate-600"
            placeholder="Enter investment amount"
          />
        </div>

        {capital <= 0 && (
          <p className="mt-2 text-xs text-amber-400">
            Enter an amount greater than zero to calculate allocations.
          </p>
        )}
      </section>

      {/* Allocation Mode */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-100">
            Allocation mode
          </h3>

          <p className="mt-1 text-xs text-slate-400">
            A2C is selected by default. Choose another saved model to compare allocations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedModel}
            onChange={(event) => onModelChange(event.target.value as ModelKey)}
            disabled={activeMode === "custom"}
            aria-label="Recommendation model"
            className="rounded-lg border border-slate-600 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-100 disabled:opacity-50"
          >
            <option value="a2c">A2C v1 · Default</option>
            <option value="ppo">PPO baseline</option>
            <option value="sac">SAC v1</option>
            <option value="sac_v2">SAC v2 · 200k</option>
          </select>
          <div className="inline-flex rounded-lg border border-slate-700 bg-[#111827] p-1">
          <button
            type="button"
            onClick={() => setActiveMode("recommended")}
            className={`rounded-md px-4 py-2 text-xs font-medium transition ${
              activeMode === "recommended"
                ? "bg-indigo-500 text-white shadow"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            }`}
          >
            Model recommended
          </button>

          <button
            type="button"
            onClick={() => setActiveMode("custom")}
            className={`rounded-md px-4 py-2 text-xs font-medium transition ${
              activeMode === "custom"
                ? "bg-indigo-500 text-white shadow"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            }`}
          >
            Custom portfolio
          </button>
          </div>
        </div>
      </div>

      {/* Custom Allocation Editor */}
      {activeMode === "custom" && (
        <section className="mb-7 rounded-2xl border border-slate-700 bg-[#111827] p-5 sm:p-6">

          <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Customize asset weights
              </h3>

              <p className="mt-1 text-xs text-slate-400">
                Adjust the sliders or enter percentages manually.
                Your final allocation must equal 100%.
              </p>
            </div>

            <button
              type="button"
              onClick={resetCustomWeights}
              className="rounded-lg border border-slate-600 px-3 py-2 text-xs font-medium text-slate-300 transition hover:border-indigo-400 hover:bg-slate-800 hover:text-white"
            >
              Reset to recommendation
            </button>
          </div>

          <div className="space-y-6">

            {ASSETS.map((asset) => {
              const customWeight = customWeights[asset.key];
              const ppoWeight = recommendedWeights[asset.key];
              const difference = customWeight - ppoWeight;

              return (
                <div
                  key={String(asset.key)}
                  className="grid grid-cols-[minmax(0,1fr)_100px] items-center gap-4"
                >

                  <div>
                    {/* Asset Name and Comparison */}
                    <div className="mb-2 flex flex-wrap items-start justify-between gap-3">

                      <div>
                        <label
                          htmlFor={`weight-${String(asset.key)}`}
                          className="text-sm font-semibold text-slate-100"
                        >
                          {asset.name}
                        </label>

                        <p className="mt-1 text-xs text-slate-400">
                          Model: {ppoWeight.toFixed(2)}%
                          <span className="mx-2 text-slate-600">|</span>
                          Custom: {customWeight.toFixed(2)}%
                        </p>

                        <p
                          className={`mt-1 text-xs font-medium ${
                            difference > 0.001
                              ? "text-emerald-400"
                              : difference < -0.001
                                ? "text-amber-400"
                                : "text-slate-400"
                          }`}
                        >
                          {difference > 0.001 ? "+" : ""}
                          {difference.toFixed(2)} percentage points vs selected model
                        </p>
                      </div>

                      <span className="text-xs tabular-nums text-slate-300">
                        {formatINR(
                          (capital * customWeight) / 100,
                        )}
                      </span>
                    </div>

                    {/* Slider */}
                    <input
                      type="range"
                      min="0"
                      max="100"
                      step="0.5"
                      value={customWeight}
                      onChange={(event) =>
                        updateCustomWeight(
                          asset.key,
                          event.target.value,
                        )
                      }
                      className="w-full cursor-pointer accent-indigo-400"
                      aria-label={`${asset.name} allocation slider`}
                    />
                  </div>

                  {/* Numeric Input */}
                  <div className="relative">
                    <input
                      id={`weight-${String(asset.key)}`}
                      type="number"
                      min="0"
                      max="100"
                      step="0.5"
                      value={customWeight}
                      onChange={(event) =>
                        updateCustomWeight(
                          asset.key,
                          event.target.value,
                        )
                      }
                      className="w-full rounded-lg border border-slate-600 bg-slate-900 px-3 py-2 pr-7 text-right text-sm tabular-nums text-slate-100 outline-none focus:border-indigo-400"
                    />

                    <span className="pointer-events-none absolute right-3 top-2 text-sm text-slate-500">
                      %
                    </span>
                  </div>

                </div>
              );
            })}

          </div>

          {/* Allocation Validation */}
          <div className="mt-7 flex flex-wrap items-center justify-between gap-4 border-t border-slate-700 pt-5">

            <div>
              <p className="text-xs text-slate-400">
                Custom allocation total
              </p>

              <p
                className={`mt-1 text-2xl font-semibold tabular-nums ${
                  customIsValid
                    ? "text-emerald-400"
                    : "text-amber-400"
                }`}
              >
                {customTotal.toFixed(2)}%
              </p>

              <p className="mt-1 text-xs text-slate-400">
                {customIsValid
                  ? "Your custom weights add up to 100%."
                  : `Adjust the weights to reach 100%. Difference: ${(
                      100 - customTotal
                    ).toFixed(2)}%.`}
              </p>
            </div>

            <button
              type="button"
              onClick={normalizeCustomWeights}
              disabled={customTotal <= 0 || customIsValid}
              className="rounded-lg border border-slate-600 px-4 py-2.5 text-xs font-medium text-slate-300 transition hover:border-indigo-400 hover:bg-slate-800 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
            >
              Normalize to 100%
            </button>

          </div>

          {/* Validation Progress Bar */}
          <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full rounded-full transition-all ${
                customIsValid ? "bg-emerald-400" : "bg-amber-400"
              }`}
              style={{
                width: `${Math.min(100, Math.max(0, customTotal))}%`,
              }}
            />
          </div>

        </section>
      )}

      {/* Invalid Custom Allocation Warning */}
      {activeMode === "custom" && !customIsValid ? (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          Your custom allocation is not yet valid. Set the total
          to exactly 100% to view and export the final portfolio.
        </div>
      ) : (

        /* Allocation Results */
        <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">

          <AllocationDonut
            weights={selectedWeights}
            title={
              activeMode === "recommended"
                ? `${selectedModel.toUpperCase()} recommendation`
                : "Your custom allocation"
            }
          />

          {/* Investment Breakdown */}
          <section className="rounded-2xl border border-slate-700 bg-[#111827] p-5">

            <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Investment breakdown
                </h3>

                <p className="mt-1 text-xs text-slate-400">
                  Estimated amount assigned to each asset.
                </p>
              </div>

              <span className="rounded-full border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-medium text-slate-300">
                {activeMode === "recommended"
                  ? `${selectedModel.toUpperCase()} weights`
                  : "Custom weights"}
              </span>
            </div>

            <div className="divide-y divide-slate-700/70">

              {ASSETS.map((asset) => {
                const weight = selectedWeights[asset.key];

                return (
                  <div
                    key={String(asset.key)}
                    className="flex items-center justify-between gap-3 py-3"
                  >
                    <div>
                      <p className="text-sm font-medium text-slate-200">
                        {asset.name}
                      </p>

                      <p className="mt-0.5 text-xs tabular-nums text-slate-400">
                        {weight.toFixed(2)}%
                      </p>
                    </div>

                    <p className="text-sm font-semibold tabular-nums text-slate-100">
                      {formatINR((capital * weight) / 100)}
                    </p>
                  </div>
                );
              })}

            </div>

            <div className="mt-3 flex items-center justify-between border-t border-slate-700 pt-4">
              <span className="text-sm font-semibold text-slate-300">
                Total investment
              </span>

              <span className="text-base font-semibold tabular-nums text-slate-100">
                {formatINR(capital)}
              </span>
            </div>

            <button
              type="button"
              onClick={downloadAllocation}
              disabled={
                capital <= 0 ||
                (activeMode === "custom" && !customIsValid)
              }
              className="mt-5 w-full rounded-lg bg-indigo-500 px-4 py-3 text-sm font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Download allocation CSV
            </button>

            <button
              type="button"
              onClick={saveAndViewDashboard}
              disabled={
                capital <= 0 ||
                (activeMode === "custom" && !customIsValid) ||
                isSaving
              }
              className="mt-3 w-full rounded-lg border border-indigo-400/40 bg-indigo-500/10 px-4 py-3 text-sm font-semibold text-indigo-200 transition hover:bg-indigo-500/20 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {isSaving ? "Running historical backtest..." : "Save & View Dashboard"}
            </button>

            {saveError && (
              <p role="alert" className="mt-3 text-xs leading-5 text-rose-400">
                {saveError}
              </p>
            )}

          </section>

        </div>
      )}

      {/* Disclaimer */}
      <p className="mt-6 text-xs leading-5 text-slate-500">
        This planner provides hypothetical allocations for educational
        and research purposes. It does not execute trades, account for
        taxes or guarantee investment outcomes. The indices and
        commodity proxies shown are not necessarily directly
        investable instruments.
      </p>

    </div>
  );
}
