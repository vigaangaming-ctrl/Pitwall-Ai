import { useMemo, useState } from "react";
import { Plus, Gauge, Flag, TimerReset, CheckCircle2, AlertTriangle } from "lucide-react";

const TOTAL_LAPS = 70;
const COMPOUND_COLORS: Record<string, string> = {
  SOFT: "bg-red-500",
  MEDIUM: "bg-yellow-400",
  HARD: "bg-slate-200",
};

const COMPOUND_LABELS: Record<string, string> = {
  SOFT: "Soft",
  MEDIUM: "Medium",
  HARD: "Hard",
};

type PitStop = {
  lap: number;
  compound: "SOFT" | "MEDIUM" | "HARD";
};

export default function StrategyBuilder() {
  const [startingCompound, setStartingCompound] = useState<"SOFT" | "MEDIUM" | "HARD">("MEDIUM");
  const [pitStops, setPitStops] = useState<PitStop[]>([{ lap: 22, compound: "HARD" }]);
  const [result, setResult] = useState<{
    simulated_time_seconds: number;
    time_delta_seconds: number;
    blunder_avoided: boolean;
  } | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const stintSegments = useMemo(() => {
    const segments: { start: number; end: number; compound: string }[] = [];
    let currentLap = 1;
    const orderedStops = [...pitStops].sort((a, b) => a.lap - b.lap);

    for (const stop of orderedStops) {
      segments.push({
        start: currentLap,
        end: stop.lap - 1,
        compound: startingCompound,
      });
      currentLap = stop.lap;
      segments.push({
        start: stop.lap,
        end: stop.lap,
        compound: stop.compound,
      });
      currentLap = stop.lap + 1;
    }

    segments.push({
      start: currentLap,
      end: TOTAL_LAPS,
      compound: orderedStops.length ? orderedStops[orderedStops.length - 1].compound : startingCompound,
    });

    return segments.filter((segment) => segment.start <= segment.end);
  }, [pitStops, startingCompound]);

  const totalStintWidth = useMemo(() => {
    return stintSegments.reduce((sum, segment) => sum + (segment.end - segment.start + 1), 0);
  }, [stintSegments]);

  const addPitStop = () => {
    setPitStops((prev) => [
      ...prev,
      {
        lap: Math.min(65, prev.length ? prev[prev.length - 1].lap + 10 : 30),
        compound: "MEDIUM",
      },
    ]);
  };

  const updatePitStop = (index: number, patch: Partial<PitStop>) => {
    setPitStops((prev) =>
      prev.map((stop, i) => (i === index ? { ...stop, ...patch } : stop))
    );
  };

  const runSimulation = async () => {
    setIsLoading(true);

    try {
      const response = await fetch("http://localhost:8000/api/simulate", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          driver_number: 16,
          starting_compound: startingCompound,
          pit_stops: pitStops,
        }),
      });

      if (!response.ok) {
        throw new Error("Simulation request failed");
      }

      const payload = await response.json();
      setResult(payload);
    } catch (error) {
      console.error("Simulation error:", error);
      setResult({
        simulated_time_seconds: 0,
        time_delta_seconds: 0,
        blunder_avoided: false,
      });
    } finally {
      setIsLoading(false);
    }
  };

  const deltaSeconds = result ? result.time_delta_seconds : 0;
  const successBadge = deltaSeconds < 0 ? "Ferrari Blunder Beaten!" : "Ferrari Pit Wall Ahead";

  return (
    <div className="max-w-5xl mx-auto p-6 bg-slate-950 text-white rounded-2xl shadow-2xl border border-slate-800">
      <div className="flex items-center justify-between mb-8">
        <div>
          <p className="text-sm uppercase tracking-[0.2em] text-sky-300">Strategy Lab</p>
          <h2 className="text-3xl font-bold mt-2">Race Strategy Builder</h2>
        </div>
        <div className="flex items-center gap-2 rounded-full border border-sky-500/40 bg-sky-500/10 px-3 py-1 text-sky-300 text-sm">
          <Gauge className="h-4 w-4" />
          70 laps
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-6">
        <div className="space-y-6">
          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <label className="block text-sm font-medium text-slate-300 mb-2">Starting Compound</label>
            <div className="flex gap-2">
              {["SOFT", "MEDIUM", "HARD"].map((compound) => (
                <button
                  key={compound}
                  type="button"
                  onClick={() => setStartingCompound(compound as "SOFT" | "MEDIUM" | "HARD")}
                  className={`flex-1 rounded-lg px-3 py-2 text-sm font-semibold border transition ${
                    startingCompound === compound
                      ? "border-sky-400 bg-sky-500/20 text-sky-200"
                      : "border-slate-600 bg-slate-800 text-slate-300"
                  }`}
                >
                  {compound}
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-slate-200">Pit Stops</h3>
              <button
                type="button"
                onClick={addPitStop}
                className="inline-flex items-center gap-2 rounded-lg bg-sky-500 hover:bg-sky-400 px-3 py-2 text-sm font-semibold text-slate-950 transition"
              >
                <Plus className="h-4 w-4" />
                Add Pit Stop
              </button>
            </div>

            <div className="space-y-4">
              {pitStops.map((stop, index) => (
                <div key={`${stop.lap}-${index}`} className="rounded-lg border border-slate-700 bg-slate-800/80 p-3">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-sm font-medium text-slate-300">Stop {index + 1}</span>
                    <span className="text-xs text-slate-400">Lap {stop.lap}</span>
                  </div>

                  <div className="space-y-3">
                    <label className="block text-xs uppercase tracking-wide text-slate-400">
                      Pit Lap
                      <input
                        type="range"
                        min={10}
                        max={60}
                        value={stop.lap}
                        onChange={(e) => updatePitStop(index, { lap: Number(e.target.value) })}
                        className="mt-2 w-full accent-sky-400"
                      />
                    </label>

                    <label className="block text-xs uppercase tracking-wide text-slate-400">
                      Next Compound
                      <select
                        value={stop.compound}
                        onChange={(e) =>
                          updatePitStop(index, { compound: e.target.value as "SOFT" | "MEDIUM" | "HARD" })
                        }
                        className="mt-2 w-full rounded-md border border-slate-600 bg-slate-900 px-3 py-2 text-sm text-white outline-none focus:border-sky-400"
                      >
                        {Object.keys(COMPOUND_LABELS).map((compound) => (
                          <option key={compound} value={compound}>
                            {COMPOUND_LABELS[compound]}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="space-y-6">
          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-semibold text-slate-200">Stint Overview</h3>
              <Flag className="h-4 w-4 text-sky-300" />
            </div>

            <div className="h-8 flex overflow-hidden rounded-full border border-slate-700 bg-slate-800">
              {stintSegments.map((segment, index) => {
                const width = ((segment.end - segment.start + 1) / totalStintWidth) * 100;
                return (
                  <div
                    key={`${segment.compound}-${index}`}
                    className={`h-full ${COMPOUND_COLORS[segment.compound] || "bg-slate-400"}`}
                    style={{ width: `${width}%` }}
                    title={`${segment.compound} laps ${segment.start}-${segment.end}`}
                  />
                );
              })}
            </div>

            <div className="mt-4 flex gap-3 text-xs text-slate-300">
              {Object.entries(COMPOUND_LABELS).map(([key, label]) => (
                <div key={key} className="flex items-center gap-2">
                  <span className={`h-3 w-3 rounded-full ${COMPOUND_COLORS[key]}`} />
                  {label}
                </div>
              ))}
            </div>
          </div>

          <button
            type="button"
            onClick={runSimulation}
            disabled={isLoading}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-400 px-4 py-3 font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-60"
          >
            <TimerReset className="h-4 w-4" />
            {isLoading ? "Running..." : "Run Strategy Simulation"}
          </button>

          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-slate-200">Results</h3>
              {deltaSeconds < 0 ? (
                <span className="inline-flex items-center gap-2 rounded-full bg-emerald-500/15 px-2 py-1 text-xs font-semibold text-emerald-300">
                  <CheckCircle2 className="h-4 w-4" />
                  {successBadge}
                </span>
              ) : (
                <span className="inline-flex items-center gap-2 rounded-full bg-amber-500/15 px-2 py-1 text-xs font-semibold text-amber-300">
                  <AlertTriangle className="h-4 w-4" />
                  {successBadge}
                </span>
              )}
            </div>

            <div className="space-y-3 text-sm">
              <div className="flex items-center justify-between rounded-lg bg-slate-800 p-3">
                <span className="text-slate-300">Simulated Finish Time</span>
                <span className="font-mono font-semibold text-white">
                  {result ? `${result.simulated_time_seconds.toFixed(1)} s` : "--"}
                </span>
              </div>

              <div className="flex items-center justify-between rounded-lg bg-slate-800 p-3">
                <span className="text-slate-300">Time Saved vs Ferrari Pit Wall</span>
                <span className={`font-mono font-semibold ${deltaSeconds < 0 ? "text-emerald-300" : "text-amber-300"}`}>
                  {result ? `${result.time_delta_seconds.toFixed(1)} s` : "--"}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
