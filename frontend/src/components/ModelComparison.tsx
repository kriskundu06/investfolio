
import { useEffect, useState } from "react";

import {
  getComparison,
  type ModelResult,
} from "../services/api";

import ComparisonChart from "./ComparisonChart";

function ModelComparison() {
  const [models, setModels] = useState<ModelResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    getComparison()
      .then(setModels)
      .catch((err: unknown) => {
        console.error("Comparison error:", err);
        setError(true);
      })
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">

      {/* Model Performance Chart */}
      {models.length > 0 && (
        <ComparisonChart models={models} />
      )}

      {/* Detailed Comparison Table */}
      <div className="overflow-hidden rounded-2xl border border-slate-700/70 bg-[#111827] shadow-lg shadow-black/10">

        {/* Header */}
        <div className="border-b border-slate-700/70 px-6 py-5">

          <div className="flex flex-wrap items-center gap-3">
            <h3 className="text-base font-semibold text-slate-100">
              Detailed comparison
            </h3>

            <span className="rounded-full border border-slate-600 bg-slate-800 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
              2023–2025 test period
            </span>
          </div>

          <p className="mt-2 text-sm text-slate-400">
            Performance and risk statistics from the same 36-month evaluation window. This window was used during model selection, so treat the results as comparative research rather than an untouched final holdout.
          </p>

        </div>

        {/* Loading */}
        {loading && (
          <div className="px-6 py-10 text-center text-sm text-slate-400">
            Loading model statistics...
          </div>
        )}

        {/* Error */}
        {!loading && error && (
          <div className="px-6 py-10 text-center text-sm text-rose-400">
            Unable to load comparison data. Please check your backend connection.
          </div>
        )}

        {/* Empty State */}
        {!loading && !error && models.length === 0 && (
          <div className="px-6 py-10 text-center text-sm text-slate-400">
            No comparison data available.
          </div>
        )}

        {/* Table */}
        {!loading && !error && models.length > 0 && (
          <>
            <div className="overflow-x-auto">

              <table className="w-full min-w-[1050px] text-left text-sm">

                {/* Table Heading */}
                <thead className="bg-slate-800/80">

                  <tr className="border-b border-slate-700 text-[11px] uppercase tracking-wider text-slate-400">

                    <th className="px-6 py-4 font-semibold">
                      Model
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      Total Return
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      CAGR
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      Volatility
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      Sharpe
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      Sortino
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      Max Drawdown
                    </th>

                    <th className="px-6 py-4 text-right font-semibold">
                      Calmar
                    </th>

                    <th className="px-4 py-4 text-right font-semibold">
                      Avg. Turnover
                    </th>

                  </tr>

                </thead>

                {/* Table Body */}
                <tbody>

                  {models.map((model, index) => {

                    const isDefaultCandidate = model.category === "rl_candidate";
                    const statusLabel = isDefaultCandidate ? "Default RL" : model.category === "benchmark" ? "Benchmark" : "Research";

                    return (
                      <tr
                        key={model.name}
                        className={`
                          border-b border-slate-700/60
                          transition-colors duration-150
                          hover:bg-slate-700/30
                          ${
                            isDefaultCandidate
                              ? "bg-indigo-500/10"
                              : index % 2 === 0
                                ? "bg-slate-900/30"
                                : "bg-transparent"
                          }
                        `}
                      >

                        {/* Model Name */}
                        <td className="whitespace-nowrap px-6 py-5">

                          <div className="flex items-center gap-3">

                            <span
                              className={`h-2.5 w-2.5 rounded-full ${
                                isDefaultCandidate
                                  ? "bg-indigo-400"
                                  : "bg-slate-500"
                              }`}
                            />

                            <span className="font-semibold text-slate-100">
                              {model.name}
                            </span>

                            <span
                              className={`rounded-full border px-2 py-1 text-[9px] font-bold uppercase tracking-wider ${
                                isDefaultCandidate
                                  ? "border-indigo-400/30 bg-indigo-400/10 text-indigo-300"
                                  : "border-slate-600 bg-slate-800 text-slate-400"
                              }`}
                            >
                              {statusLabel}
                            </span>

                          </div>

                        </td>

                        {/* Total Return */}
                        <td className="px-4 py-5 text-right font-semibold tabular-nums text-slate-100">
                          {(model.total_return * 100).toFixed(2)}%
                        </td>

                        {/* CAGR */}
                        <td className="px-4 py-5 text-right tabular-nums text-slate-200">
                          {(model.cagr * 100).toFixed(2)}%
                        </td>

                        {/* Volatility */}
                        <td className="px-4 py-5 text-right tabular-nums text-slate-200">
                          {(model.volatility * 100).toFixed(2)}%
                        </td>

                        {/* Sharpe */}
                        <td className="px-4 py-5 text-right tabular-nums text-slate-200">
                          {model.sharpe.toFixed(2)}
                        </td>

                        {/* Sortino */}
                        <td className="px-4 py-5 text-right tabular-nums text-slate-200">
                          {model.sortino.toFixed(2)}
                        </td>

                        {/* Maximum Drawdown */}
                        <td className="px-4 py-5 text-right tabular-nums text-slate-200">
                          {(model.max_drawdown * 100).toFixed(2)}%
                        </td>

                        {/* Calmar */}
                        <td className="px-6 py-5 text-right tabular-nums text-slate-200">
                          {model.calmar.toFixed(2)}
                        </td>

                        <td className="px-4 py-5 text-right tabular-nums text-slate-200">
                          {(model.average_turnover * 100).toFixed(2)}%
                        </td>

                      </tr>
                    );
                  })}

                </tbody>

              </table>

            </div>

            {/* Footer / Legend */}
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t border-slate-700/70 bg-slate-900/60 px-6 py-4">

              <div className="flex items-center gap-2 text-xs text-slate-400">
                <span className="h-2 w-2 rounded-full bg-indigo-400" />
                Default RL recommendation candidate
              </div>

              <div className="flex items-center gap-2 text-xs text-slate-400">
                <span className="h-2 w-2 rounded-full bg-slate-500" />
                Passive benchmarks and research alternatives
              </div>

              <span className="text-xs text-slate-500">
                Scroll horizontally to view all metrics.
              </span>

            </div>
          </>
        )}

      </div>

    </div>
  );
}

export default ModelComparison;
