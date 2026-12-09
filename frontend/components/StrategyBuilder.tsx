"use client";

import { AlertTriangle, AudioLines, Gauge, Info, LoaderCircle, Radio, RefreshCw, Share2, ShieldAlert, Trash2, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";

type PitStop = {
  lap: number;
  compound: Compound;
};

type SimulatedStrategy = {
  startingCompound: Compound;
  pitStops: PitStop[];
};

type ClassificationEntry = {
  position: number;
  actual_pos?: number;
  new_pos?: number;
  driver_number: number;
  code: string;
  name?: string;
  team: string;
  actual_time?: number | null;
  total_time?: number;
  total_time_s?: number | null;
  gap: string;
  status?: string;
  is_dnf?: boolean;
  gap_to_leader?: number | null;
  pos_delta?: number;
  pos_change?: number;
};

type DriverRosterEntry = {
  code: string;
  name: string;
  team: string;
  number: string;
};

type WeatherSummary = {
  air_temp_c?: number | null;
  track_temp_c?: number | null;
  humidity_pct?: number | null;
  pressure_hpa?: number | null;
  rainfall?: boolean;
};

type LapTelemetry = {
  lap: number;
  median_cum_delta: number;
  p10_cum_delta: number;
  p90_cum_delta: number;
  traffic_blocked: boolean;
  track_status: string;
  surface_status?: string;
  cliff_active: boolean;
};

type StrategyResult = {
  simulated_time_seconds: number;
  total_net_delta: number;
  time_delta_seconds: number;
  strategy_warnings?: string[];
  laps_in_traffic?: number;
  overtakes_completed?: number;
  overtakes_blocked?: number;
  pit_rejoin_traffic_cars?: number;
  dirty_air_loss_seconds?: number;
  time_lost_in_traffic?: number;
  tyre_cliff_laps_hit?: number;
  total_cliff_penalty_seconds?: number;
  delta_median?: number;
  delta_p10?: number;
  delta_p90?: number;
  confidence_band?: number;
  prob_faster?: number;
  prob_gain_position?: number;
  position_distribution?: Record<string, number>;
  is_exact_benchmark?: boolean;
  net_pit_loss_diff_seconds?: number;
  net_sc_vsc_pit_loss_diff_seconds?: number;
  lap_breakdown?: Array<{
    lap?: number;
    pit_delta_seconds?: number;
    blocked_by?: string | null;
    traffic_blocked?: boolean;
  }>;
  blocked_traffic_laps?: number;
  tyre_cliff_compounds?: string[];
  lap_series?: LapTelemetry[];
  monte_carlo_runs?: number;
  planned_pit_stops?: Array<{ lap: number; compound: string }>;
  track_status_by_lap?: string[];
  pit_loss_applied?: Array<{
    lap: number;
    track_status: string;
    green_flag_pit_loss_seconds: number;
    pit_loss_seconds: number;
  }>;
  delta_seconds?: number;
  blunder_avoided?: boolean;
  actual_total_time_seconds?: number;
  circuit?: string;
  simulation_status?: "fast" | "slow" | "on-par";
  simulation_verdict?: string;
  weather_summary?: WeatherSummary;
  race_conditions?: {
    safety_car_laps?: number[][];
    yellow_flag_laps?: number[][];
    vsc_laps?: number[][];
    red_flag_laps?: number[][];
    total_laps?: number;
  };
  team_strategy?: {
    driver_name?: string;
    driver_number?: number;
    position?: number;
    strategy?: {
      compound_sequence?: string[];
      pit_stops?: Array<{ lap: number; compound: string }>;
      stints?: Array<{ start_lap: number; end_lap: number; compound: string }>;
    };
    real_race_time_seconds?: number;
    race_flags?: Array<{ type?: string; lap_start?: number; lap_end?: number }>;
  };
  original_team_strategy?: {
    compound_sequence?: string[];
    pit_stops?: Array<{ lap: number; compound: string }>;
    stints?: Array<{ start_lap: number; end_lap: number; compound: string }>;
  };
  baseline_classification?: ClassificationEntry[];
  simulated_classification?: ClassificationEntry[];
};

type DriverMeta = {
  driver_number: number;
  driver_name: string;
  code?: string;
  team_name?: string;
  finish_position?: number;
  total_time_seconds?: number | null;
  status?: string;
  is_dnf?: boolean;
  dnf_lap?: number | null;
  compound_deg_rates?: Record<string, number>;
};

type RaceFlag = {
  type?: string;
  lap_start?: number;
  lap_end?: number;
  pit_loss?: number;
};

type FlagKind = "SC" | "VSC" | "YELLOW" | "RED";

type RaceFlagPeriod = {
  type: FlagKind;
  lap_start: number;
  lap_end: number;
  pit_loss: number | undefined;
};

function normalizeFlagType(type: string): FlagKind | null {
  const normalized = type.toUpperCase();
  if (normalized.includes("RED_FLAG")) return "RED";
  if (normalized.includes("VSC")) return "VSC";
  if (normalized.includes("SAFETY_CAR") || normalized === "SC") return "SC";
  if (normalized.includes("YELLOW")) return "YELLOW";
  return null;
}

function formatLapRange(start: number, end: number): string {
  return start === end ? `L${start}` : `L${start}–${end}`;
}

function normalizeApiErrorMessage(message: string): string {
  return message.replace(/^\s*Value error,\s*/i, "").trim();
}

function formatTrackStatusLabel(flags: RaceFlagPeriod[]): string {
  if (!flags.length) return "Track Status: Full Green (No SC/VSC)";
  const summaries = flags.map((flag) => `${flag.type === "RED" ? "Red Flag" : flag.type} ${formatLapRange(flag.lap_start, flag.lap_end)}`);
  return `Track Status: ${summaries.join(" · ")}`;
}

type PitAnomaly = {
  type: string;
  lap: number | null;
  time_loss_seconds: number;
  label: string;
};

type RaceDriverSummary = {
  position: number;
  driver_number: number;
  driver_name: string;
  team?: string;
  laps_completed?: number;
  total_time_seconds: number | null;
  driver_clean_race_time_seconds?: number;
  status?: string;
  is_dnf?: boolean;
  dnf_lap?: number | null;
  pit_anomalies?: PitAnomaly[];
  strategy?: {
    compound_sequence?: string[];
    pit_stops?: Array<{ lap: number; compound: string }>;
    stints?: Array<{ start_lap: number; end_lap: number; compound: string }>;
  };
  race_flags?: RaceFlag[];
};

type SessionMeta = {
  year?: number;
  grand_prix?: string;
  race_name?: string;
  circuit?: string;
  total_laps?: number;
  lap_length_km?: number;
  total_distance_km?: number;
  green_flag_pit_loss_seconds?: number;
  track_status_by_lap?: string[];
  target_driver?: string;
  target_driver_number?: number;
  team_name?: string;
  actual_total_time_seconds?: number;
  driver_actual_time_seconds?: number;
  target_driver_total_time_seconds?: number;
  target_driver_is_dnf?: boolean;
  target_driver_dnf_lap?: number | null;
  track_temp_avg?: number | null;
  compound_models?: Record<string, { base_pace: number; deg_rate: number }>;
  drivers?: Record<string, DriverMeta>;
  safety_car_laps?: number[][];
  yellow_flag_laps?: number[][];
  vsc_laps?: number[][];
  red_flag_laps?: number[][];
  flag_events?: Array<{ lap?: number; lap_start?: number; lap_end?: number; type: string; pit_loss?: number }>;
  driver_actual_strategy?: Array<{ stint: number; compound: string; start_lap: number; end_lap: number; total_laps: number }>;
  driver_stints?: Record<string, Array<{ start_lap: number; end_lap: number; compound: string }>>;
  tyre_windows?: Record<string, { min_laps: number; recommended_max_laps: number; cliff_lap: number; max_useful_life?: number }>;
  compound_sector_profiles?: Record<string, Record<string, number | undefined>>;
  compound_config?: Record<string, CompoundLifeApi>;
  calibrated_physics?: {
    compound_offsets: Record<string, number>;
    k1: Record<string, number>;
    k2?: Record<string, number>;
    beta_evo?: number;
    beta_fuel?: number;
    clean_lap_counts: Record<string, number>;
    sample_count?: number;
    median_abs_residual_seconds?: number | null;
    quality: "HIGH" | "MEDIUM" | "PRIOR_FALLBACK";
  };
  surface_state?: string[];
  race_flags?: RaceFlag[];
  race_summary?: RaceDriverSummary[];
  baseline_classification?: ClassificationEntry[];
  weather_summary?: WeatherSummary;
};

type CompoundLifeApi = {
  min_laps: number;
  recommended_max_laps: number;
  max_useful_life: number;
  cliff_lap: number;
  color: string;
};

type LiveAlert = {
  type: "UNDERCUT_ALERT" | "TRACK_FLAG" | "SAFETY_CAR" | "GAP_COLLAPSE";
  message: string;
  ts: string;
  lap?: number;
  driver?: number;
  status?: string;
  gap_to_p1?: number;
  track_status?: string;
};

const compounds = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"] as const;
type Compound = (typeof compounds)[number];
const availableCompounds: string[] = [...compounds];
type FamousWhatIf = {
  label: string;
  year: number;
  grandPrix: string;
  driver: string;
  compound: Compound;
  stops: PitStop[];
};

const famousWhatIfs: FamousWhatIf[] = [
  {
    label: "2026 British GP · Russell VSC Undercut",
    year: 2026,
    grandPrix: "British Grand Prix",
    driver: "RUS",
    compound: "MEDIUM",
    stops: [{ lap: 21, compound: "HARD" }, { lap: 32, compound: "MEDIUM" }],
  },
  {
    label: "2026 Miami GP · Norris Early Undercut",
    year: 2026,
    grandPrix: "Miami Grand Prix",
    driver: "NOR",
    compound: "MEDIUM",
    stops: [{ lap: 24, compound: "HARD" }],
  },
  {
    label: "2024 Spanish GP · Norris Tyre-Cliff Fix",
    year: 2024,
    grandPrix: "Spanish Grand Prix",
    driver: "NOR",
    compound: "SOFT",
    stops: [{ lap: 18, compound: "MEDIUM" }, { lap: 44, compound: "SOFT" }],
  },
  {
    label: "2025 Japanese GP · McLaren Suzuka Undercut",
    year: 2025,
    grandPrix: "Japanese Grand Prix",
    driver: "NOR",
    compound: "MEDIUM",
    stops: [{ lap: 19, compound: "HARD" }],
  },
];

function MetricInfo({ label, description }: { label: string; description: string }) {
  const [open, setOpen] = useState(false);
  const tooltipId = useId();
  return (
    <span className="group relative inline-flex align-middle">
      <button
        type="button"
        aria-label={`${label} information`}
        aria-expanded={open}
        aria-describedby={tooltipId}
        title={description}
        onClick={() => setOpen((current) => !current)}
        className="inline-flex h-4 w-4 items-center justify-center rounded-full border border-slate-500/60 font-mono text-[9px] font-bold normal-case leading-none text-slate-400 hover:border-slate-300 hover:text-white focus-visible:outline focus-visible:outline-1 focus-visible:outline-slate-300"
      >
        ?
      </button>
      <span
        id={tooltipId}
        role="tooltip"
        className={`pointer-events-none absolute bottom-full left-1/2 z-50 mb-2 w-52 -translate-x-1/2 rounded-md border border-white/15 bg-slate-950 px-2.5 py-2 text-left font-sans text-[11px] normal-case leading-4 tracking-normal text-slate-200 shadow-xl transition-opacity ${open ? "opacity-100" : "opacity-0 group-hover:opacity-100 group-focus-within:opacity-100"}`}
      >
        {description}
      </span>
    </span>
  );
}

const COMPOUND_RING_COLORS: Record<Compound, string> = {
  SOFT: "#ef4444",
  MEDIUM: "#facc15",
  HARD: "#E5E7EB",
  INTERMEDIATE: "#22c55e",
  WET: "#3b82f6",
};

function getPositionProbabilityBars(distribution: Record<string, number>): Array<{ label: string; percent: number }> {
  const entries = Object.entries(distribution)
    .map(([label, probability]) => ({
      label,
      percent: Math.max(0, probability * 100),
      remainder: (probability * 100) % 1,
    }))
    .sort((left, right) => Number(left.label.slice(1)) - Number(right.label.slice(1)));
  if (!entries.length) return [];

  const total = entries.reduce((sum, entry) => sum + entry.percent, 0);
  if (total <= 0) return [];
  const normalized = entries.map((entry) => ({
    ...entry,
    whole: Math.floor((entry.percent / total) * 100),
    remainder: ((entry.percent / total) * 100) % 1,
  }));
  let remaining = 100 - normalized.reduce((sum, entry) => sum + entry.whole, 0);
  [...normalized]
    .sort((left, right) => right.remainder - left.remainder)
    .slice(0, remaining)
    .forEach((entry) => {
      const target = normalized.find((item) => item.label === entry.label);
      if (target) target.whole += 1;
    });

  const positive = normalized
    .filter((entry) => entry.whole > 0)
    .sort((left, right) => right.whole - left.whole);
  if (positive.length <= 4) {
    return positive.map(({ label, whole }) => ({ label, percent: whole }));
  }
  const featured = positive.slice(0, 3).map(({ label, whole }) => ({ label, percent: whole }));
  const otherPercent = positive.slice(3).reduce((sum, entry) => sum + entry.whole, 0);
  return [...featured, { label: "Other", percent: otherPercent }];
}

function StrategyTelemetryChart({
  result,
  accent,
  strategy,
}: {
  result: StrategyResult;
  accent: string;
  strategy: SimulatedStrategy;
}) {
  const laps = result.lap_series ?? [];
  const [clampPitSpikes, setClampPitSpikes] = useState(true);
  const [activeLap, setActiveLap] = useState<number | null>(null);
  if (!laps.length) return null;

  const chart = { left: 48, right: 736, top: 24, bottom: 184 };
  const lapCount = laps.length;
  const displayValue = (value: number) => clampPitSpikes ? Math.max(-10, Math.min(10, value)) : value;
  const allValues = laps.flatMap((entry) => [
    displayValue(entry.p10_cum_delta),
    displayValue(entry.p90_cum_delta),
    displayValue(entry.median_cum_delta),
  ]);
  const minimum = Math.min(0, ...allValues);
  const maximum = Math.max(0, ...allValues);
  const padding = Math.max(0.5, (maximum - minimum) * 0.1);
  const scaleMin = minimum - padding;
  const scaleMax = maximum + padding;
  const x = (lap: number) => chart.left + ((lap - 1) / Math.max(1, lapCount - 1)) * (chart.right - chart.left);
  const y = (value: number) => chart.top + ((scaleMax - value) / (scaleMax - scaleMin)) * (chart.bottom - chart.top);
  const linePath = laps.map((entry, index) => `${index ? "L" : "M"}${x(entry.lap)},${y(displayValue(entry.median_cum_delta))}`).join(" ");
  const bandPath = [
    ...laps.map((entry, index) => `${index ? "L" : "M"}${x(entry.lap)},${y(displayValue(entry.p90_cum_delta))}`),
    ...laps.slice().reverse().map((entry) => `L${x(entry.lap)},${y(displayValue(entry.p10_cum_delta))}`),
    "Z",
  ].join(" ");
  const lapStep = (chart.right - chart.left) / Math.max(1, lapCount - 1);
  const statusRuns: Array<{ status: "SC" | "VSC" | "WET"; start: number; end: number }> = [];
  laps.forEach((entry, index) => {
    const status = entry.track_status === "SC" || entry.track_status === "VSC"
      ? entry.track_status
      : entry.surface_status === "WET"
        ? "WET"
        : null;
    if (!status) return;
    const previous = statusRuns[statusRuns.length - 1];
    if (previous?.status === status && previous.end === index - 1) {
      previous.end = index;
    } else {
      statusRuns.push({ status, start: index, end: index });
    }
  });
  const statusColors = { SC: "#f59e0b", VSC: "#38bdf8", WET: "#818cf8" };
  const actualStops = result.original_team_strategy?.pit_stops
    ?? result.original_team_strategy?.stints?.slice(0, -1).map((stint) => ({
      lap: stint.end_lap,
      compound: "",
    }))
    ?? [];
  const plannedStops = result.planned_pit_stops ?? [];
  const compoundForLap = (lap: number) => strategy.pitStops.reduce(
    (compound, stop) => lap > stop.lap ? stop.compound : compound,
    strategy.startingCompound,
  );
  const axisValues = [scaleMax, (scaleMax + scaleMin) / 2, scaleMin];
  const selectedLap = laps.find((entry) => entry.lap === activeLap);
  const selectedLapPosition = selectedLap
    ? Math.min(88, Math.max(12, ((x(selectedLap.lap) - chart.left) / (chart.right - chart.left)) * 100))
    : 50;
  const selectLapAt = (clientX: number, bounds: DOMRect) => {
    const plotLeft = bounds.left + (chart.left / 760) * bounds.width;
    const plotRight = bounds.left + (chart.right / 760) * bounds.width;
    const targetLap = 1 + ((clientX - plotLeft) / Math.max(1, plotRight - plotLeft)) * Math.max(0, lapCount - 1);
    const closest = laps.reduce((best, entry) =>
      Math.abs(entry.lap - targetLap) < Math.abs(best.lap - targetLap) ? entry : best,
    );
    setActiveLap(closest.lap);
  };

  return (
    <section className="order-2 min-w-0 rounded-[18px] border border-white/[0.08] bg-[#0B0D11] p-3" aria-label="Strategy telemetry chart">
      <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
        <div className="text-[10px] uppercase tracking-[0.22em] text-slate-400">
          Strategy telemetry · cumulative delta vs benchmark
        </div>
        <button
          type="button"
          aria-pressed={clampPitSpikes}
          onClick={() => setClampPitSpikes((current) => !current)}
          className={`rounded-md border px-2 py-1 font-mono text-[8px] uppercase tracking-[0.08em] transition ${clampPitSpikes ? "border-sky-400/40 bg-sky-400/10 text-sky-200" : "border-white/10 text-slate-400 hover:text-white"}`}
        >
          Clamp Pit Spikes (±10s) · {clampPitSpikes ? "On" : "Off"}
        </button>
      </div>
      <div className="mb-3 text-[9px] font-mono uppercase tracking-[0.12em] text-slate-500">
        250-rollout median and P10–P90 uncertainty band{clampPitSpikes ? " · plot clamped, tooltip shows raw values" : ""}
      </div>
      <div className="relative">
      <svg
        viewBox="0 0 760 228"
        className="block h-auto w-full max-w-full overflow-hidden"
        role="img"
        aria-label={`Cumulative strategy delta over ${lapCount} laps`}
        onPointerMove={(event) => {
          if (event.pointerType === "mouse") selectLapAt(event.clientX, event.currentTarget.getBoundingClientRect());
        }}
        onPointerDown={(event) => selectLapAt(event.clientX, event.currentTarget.getBoundingClientRect())}
      >
        {axisValues.map((value, index) => (
          <g key={`axis-${index}`}>
            <line
              x1={chart.left}
              x2={chart.right}
              y1={y(value)}
              y2={y(value)}
              stroke={value === 0 ? "#94a3b8" : "#25252e"}
              strokeDasharray={value === 0 ? "5 5" : undefined}
              strokeWidth={value === 0 ? 1.2 : 1}
            />
            <text x={chart.left - 7} y={y(value) + 3} textAnchor="end" fill="#64748b" fontSize="8">
              {value > 0 ? "+" : ""}{value.toFixed(1)}s
            </text>
          </g>
        ))}
        {statusRuns.map((run, index) => {
          const xStart = Math.max(chart.left, x(run.start + 1) - (run.start === 0 ? 0 : lapStep / 2));
          const xEnd = Math.min(chart.right, x(run.end + 1) + (run.end === lapCount - 1 ? 0 : lapStep / 2));
          return (
            <rect
              key={`status-${run.status}-${run.start}-${index}`}
              x={xStart}
              y={chart.top}
              width={Math.max(1, xEnd - xStart)}
              height={chart.bottom - chart.top}
              fill={statusColors[run.status]}
              fillOpacity="0.08"
            >
              <title>{run.status} laps {run.start + 1}–{run.end + 1}</title>
            </rect>
          );
        })}
        <path d={bandPath} fill={accent} fillOpacity="0.13" />
        {actualStops.map((stop, index) => (
          <line
            key={`actual-stop-${stop.lap}-${index}`}
            x1={x(stop.lap)}
            x2={x(stop.lap)}
            y1={chart.top}
            y2={chart.bottom}
            stroke="#60a5fa"
            strokeDasharray="2 4"
            strokeWidth="1.2"
          >
            <title>Actual pit stop · Lap {stop.lap}</title>
          </line>
        ))}
        {plannedStops.map((stop, index) => (
          <line
            key={`planned-stop-${stop.lap}-${index}`}
            x1={x(stop.lap)}
            x2={x(stop.lap)}
            y1={chart.top}
            y2={chart.bottom}
            stroke="#f97316"
            strokeDasharray="5 4"
            strokeWidth="1.2"
          >
            <title>Simulated pit stop · Lap {stop.lap}</title>
          </line>
        ))}
        <path d={linePath} fill="none" stroke={accent} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
        {laps.map((entry) => (
          <circle
            key={`hover-${entry.lap}`}
            cx={x(entry.lap)}
            cy={y(displayValue(entry.median_cum_delta))}
            r="7"
            fill="transparent"
            className="cursor-crosshair"
            tabIndex={0}
            aria-label={`Lap ${entry.lap}: cumulative gap ${entry.median_cum_delta >= 0 ? "+" : ""}${entry.median_cum_delta.toFixed(1)} seconds, ${compoundForLap(entry.lap)}, ${entry.track_status || "GREEN"}`}
            onPointerEnter={() => setActiveLap(entry.lap)}
            onPointerDown={() => setActiveLap(entry.lap)}
            onFocus={() => setActiveLap(entry.lap)}
            onKeyDown={(event) => {
              if (event.key === "Escape") setActiveLap(null);
            }}
            onClick={() => setActiveLap(entry.lap)}
          >
            <title>{`Lap ${entry.lap} · Median ${entry.median_cum_delta >= 0 ? "+" : ""}${entry.median_cum_delta.toFixed(1)}s · P10–P90 ${entry.p10_cum_delta.toFixed(1)}s to ${entry.p90_cum_delta.toFixed(1)}s · ${compoundForLap(entry.lap)} · ${entry.track_status || "GREEN"}`}</title>
          </circle>
        ))}
        {laps.map((entry) => (
          entry.traffic_blocked || entry.cliff_active ? (
            <circle
              key={`event-${entry.lap}`}
              cx={x(entry.lap)}
              cy={y(displayValue(entry.median_cum_delta))}
              r="3"
              fill={entry.cliff_active ? "#fb7185" : "#fbbf24"}
              stroke="#08080A"
              strokeWidth="1"
            >
              <title>
                Lap {entry.lap}: {[
                  entry.traffic_blocked ? "blocked in traffic" : "",
                  entry.cliff_active ? "tyre cliff active" : "",
                ].filter(Boolean).join(" · ")}
              </title>
            </circle>
          ) : null
        ))}
        {[1, Math.ceil(lapCount / 2), lapCount].filter((lap, index, values) => values.indexOf(lap) === index).map((lap) => (
          <text key={`lap-label-${lap}`} x={x(lap)} y="205" textAnchor="middle" fill="#64748b" fontSize="8">
            L{lap}
          </text>
        ))}
      </svg>
      {selectedLap ? (
        <div
          role="status"
          className="pointer-events-none absolute top-2 z-10 w-48 -translate-x-1/2 rounded-lg border border-white/15 bg-slate-950/95 p-2.5 font-mono text-[9px] leading-4 text-slate-200 shadow-xl"
          style={{ left: `${selectedLapPosition}%` }}
        >
          <div className="mb-1 flex items-center justify-between gap-2 text-[10px] font-bold text-white">
            <span>Lap {selectedLap.lap}</span>
            <button type="button" aria-label="Dismiss lap details" onClick={() => setActiveLap(null)} className="pointer-events-auto px-1 text-slate-400 hover:text-white">×</button>
          </div>
          <div>Cumulative Gap vs. Real: {selectedLap.median_cum_delta > 0 ? "+" : ""}{selectedLap.median_cum_delta.toFixed(1)}s</div>
          <div>Compound: {compoundForLap(selectedLap.lap)}</div>
          <div>Flag: {String(selectedLap.track_status ?? "").toUpperCase().includes("VSC") ? "VSC" : /SC|SAFETY_CAR/.test(String(selectedLap.track_status ?? "").toUpperCase()) ? "SC" : "—"}</div>
        </div>
      ) : null}
      </div>
      <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 font-mono text-[8px] uppercase tracking-[0.1em] text-slate-500">
        <span className="inline-flex items-center gap-1"><i className="h-px w-3 border-t border-dashed border-slate-400" />0.0s benchmark</span>
        <span className="inline-flex items-center gap-1"><i className="h-2 w-3 rounded-sm bg-emerald-500/30" />P10–P90 <MetricInfo label="P10–P90 Band" description="The middle 80% of simulated outcomes, showing the likely range around the median." /></span>
        <span className="inline-flex items-center gap-1"><i className="h-2 w-0.5 bg-orange-400" />Simulated stop</span>
        <span className="inline-flex items-center gap-1"><i className="h-2 w-0.5 bg-blue-400" />Actual stop</span>
        <span className="inline-flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-amber-400" />Traffic block</span>
        <span className="inline-flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-rose-400" />Tyre cliff</span>
        <span className="inline-flex items-center gap-1"><i className="h-2 w-3 rounded-sm bg-sky-400/30" />SC / VSC / wet</span>
      </div>
    </section>
  );
}

type CompoundLife = {
  minLaps: number;
  maxLaps: number;
  maxUsefulLife: number;
  color: string;
};

const normalizePitStops = (stops: PitStop[], raceLaps: number): PitStop[] => {
  const maxLap = Math.floor(raceLaps) - 2;
  if (maxLap < 2) return [];

  const maxStops = Math.max(0, Math.floor((maxLap - 2) / 2) + 1);
  const sortedStops = [...stops]
    .map((stop) => ({ ...stop, lap: Number.isFinite(Number(stop.lap)) ? Number(stop.lap) : 2 }))
    .sort((a, b) => a.lap - b.lap)
    .slice(0, maxStops);
  const normalized: PitStop[] = [];

  sortedStops.forEach((stop, index) => {
    const minLap = index === 0 ? 2 : normalized[index - 1].lap + 2;
    const maxLapForStop = maxLap - (sortedStops.length - index - 1) * 2;
    normalized.push({ ...stop, lap: Math.min(Math.max(stop.lap, minLap), maxLapForStop) });
  });

  return normalized;
};

const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";

const CONSTRUCTOR_THEMES: Record<string, { primary: string; glow: string; text: string; border: string }> = {
  "Ferrari": { primary: "#E8002D", glow: "rgba(232, 0, 45, 0.25)", text: "#FF4D6D", border: "#E8002D" },
  "Red Bull Racing": { primary: "#3671C6", glow: "rgba(54, 113, 198, 0.25)", text: "#60A5FA", border: "#3671C6" },
  "McLaren": { primary: "#FF8000", glow: "rgba(255, 128, 0, 0.25)", text: "#FFA333", border: "#FF8000" },
  "Mercedes": { primary: "#27F4D2", glow: "rgba(39, 244, 210, 0.25)", text: "#27F4D2", border: "#27F4D2" },
  "Aston Martin": { primary: "#229971", glow: "rgba(34, 153, 113, 0.25)", text: "#34D399", border: "#229971" },
  "Alpine": { primary: "#0093CC", glow: "rgba(0, 147, 204, 0.25)", text: "#38BDF8", border: "#0093CC" },
  "Williams": { primary: "#64C4FF", glow: "rgba(100, 196, 255, 0.25)", text: "#93C5FD", border: "#64C4FF" },
  "Racing Bulls": { primary: "#6692FF", glow: "rgba(102, 146, 255, 0.25)", text: "#93C5FD", border: "#6692FF" },
  "Sauber": { primary: "#52E252", glow: "rgba(82, 226, 82, 0.25)", text: "#4ADE80", border: "#52E252" },
  "Haas": { primary: "#E2E8F0", glow: "rgba(226, 232, 240, 0.2)", text: "#F8FAFC", border: "#94A3B8" },
  "Default": { primary: "#E10600", glow: "rgba(225, 6, 0, 0.25)", text: "#F87171", border: "#E10600" },
};

const formatTime = (seconds?: number | null) => {
  if (typeof seconds !== "number" || Number.isNaN(seconds)) {
    return "N/A";
  }
  return `${seconds.toFixed(1)}s`;
};

const formatRaceDuration = (seconds?: number | null) => {
  if (typeof seconds !== "number" || Number.isNaN(seconds)) {
    return "N/A";
  }

  const total = Math.max(0, seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = Math.floor(total % 60);
  const tenths = Math.round((total - Math.floor(total)) * 10);

  const base = hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`
    : `${minutes}:${String(secs).padStart(2, "0")}.${tenths}`;

  return base;
};

const formatRaceTime = (seconds?: number | null) => {
  if (typeof seconds !== "number" || Number.isNaN(seconds)) {
    return "N/A";
  }

  const total = Math.max(0, seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;

  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
  }

  return `${minutes}:${secs.toFixed(1).padStart(4, "0")}`;
};

const getSliceWindow = (grid: ClassificationEntry[] | undefined, targetCode: string) => {
  if (!grid?.length) return [];

  const orderedGrid = [...grid].sort((left, right) => left.position - right.position);
  const targetIndex = orderedGrid.findIndex((driver) => driver.code === targetCode);
  if (targetIndex === -1) return orderedGrid.slice(0, 5);

  let start = Math.max(0, targetIndex - 2);
  const end = Math.min(orderedGrid.length, start + 5);
  if (end - start < 5) {
    start = Math.max(0, end - 5);
  }
  return orderedGrid.slice(start, end);
};

const toWebSocketUrl = (base: string) => {
  try {
    const url = new URL(base);
    const protocol = url.protocol === "https:" ? "wss:" : "ws:";
    url.protocol = protocol;
    url.pathname = "/ws/live";
    return url.toString();
  } catch {
    return "ws://localhost:8000/ws/live";
  }
};

export default function StrategyBuilder() {
  const [totalLaps, setTotalLaps] = useState(0);
  const [startingCompound, setStartingCompound] = useState<(typeof compounds)[number]>("MEDIUM");
  const [pitStops, setPitStops] = useState<PitStop[]>([]);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<StrategyResult | null>(null);
  const [simulatedStrategy, setSimulatedStrategy] = useState<SimulatedStrategy | null>(null);
  const [radioMessage, setRadioMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedDriverNumber, setSelectedDriverNumber] = useState<number>(0);
  const [stagedYear, setStagedYear] = useState<number>(() => Math.max(2024, new Date().getFullYear()));
  const [stagedGrandPrix, setStagedGrandPrix] = useState<string>("");
  const [stagedGrandPrixKey, setStagedGrandPrixKey] = useState<string>("");
  const [stagedDriver, setStagedDriver] = useState<number>(0);
  const [availableGps, setAvailableGps] = useState<Array<{ key: string; label: string; value: string }>>([]);
  const [availableYears, setAvailableYears] = useState<number[]>([]);
  const [availableDrivers, setAvailableDrivers] = useState<DriverRosterEntry[]>([]);
  const [sessionListRetryToken, setSessionListRetryToken] = useState(0);
  const [driverRosterRetryToken, setDriverRosterRetryToken] = useState(0);
  const compoundOptions = availableCompounds.filter((compound): compound is string => Boolean(compound && typeof compound === "string" && compound.trim().length > 0));
  const [sessionMeta, setSessionMeta] = useState<SessionMeta | null>(null);
  const [sessionDataDriverStints, setSessionDataDriverStints] = useState<Record<string, Array<{ start_lap: number; end_lap: number; compound: string }>>>({});
  const [isLoading, setIsLoading] = useState(false);
  const [loadingRaceMeta, setLoadingRaceMeta] = useState(false);
  const [sessionLoadError, setSessionLoadError] = useState<string | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [liveAlerts, setLiveAlerts] = useState<LiveAlert[]>([]);
  const [eventLog, setEventLog] = useState<Array<{ type: string; message: string; ts: string }>>([]);
  const [radarStatus, setRadarStatus] = useState<"live" | "reconnecting" | "offline">("offline");
  const [liveToast, setLiveToast] = useState<LiveAlert | null>(null);
  const [showFullRaceOrder, setShowFullRaceOrder] = useState(false);
  const [showModelInfo, setShowModelInfo] = useState(false);
  const [showWetCompounds, setShowWetCompounds] = useState(false);
  const [expandFullGrid, setExpandFullGrid] = useState(false);
  const [shareToast, setShareToast] = useState(false);
  const [autoSimulationRequest, setAutoSimulationRequest] = useState<{ id: number; strategy: SimulatedStrategy } | null>(null);
  const autoSimulationRequestId = useRef(0);
  const handledAutoSimulationRequestId = useRef(0);
  const sharedStrategy = useRef<{
    year: number;
    grandPrix: string;
    driver: string;
    compound: Compound;
    stops: PitStop[];
  } | null>(null);
  const sharedAutoLoadStarted = useRef(false);
  const autoLoadAttempt = useRef("");
  const sharedReplayApplied = useRef(false);
  const sharedReplayDriverNumber = useRef<number | null>(null);
  const shareToastTimeout = useRef<number | null>(null);
  const stagedGrandPrixIsReady = availableGps.some((gp) => gp.key === stagedGrandPrixKey && gp.key.startsWith(`${stagedYear}-`));
  const simulationRunId = useRef(0);
  const queueAutoSimulation = (strategy: SimulatedStrategy) => {
    autoSimulationRequestId.current += 1;
    setAutoSimulationRequest({
      id: autoSimulationRequestId.current,
      strategy: {
        startingCompound: strategy.startingCompound,
        pitStops: strategy.pitStops.map((stop) => ({ ...stop })),
      },
    });
  };
  useEffect(() => () => {
    if (shareToastTimeout.current !== null) {
      window.clearTimeout(shareToastTimeout.current);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const loadAvailableYears = async () => {
      try {
        const currentYear = new Date().getFullYear();
        const yearsWithRaces = await Promise.all(
          Array.from({ length: currentYear - 2024 + 1 }, (_, index) => 2024 + index)
            .map(async (year) => {
              const response = await fetch(`${backendUrl}/api/sessions/available?year=${year}`);
              if (!response.ok) {
                const payload = await response.json().catch(() => ({}));
                throw new Error(payload.detail || `Unable to load seasons for ${year}.`);
              }
              const data = await response.json();
              const hasRaces = (data.races ?? []).some((race: { grand_prix?: string; label?: string }) => {
                const label = String(race.grand_prix ?? race.label ?? "").trim();
                return label && !/pre-season|testing/i.test(label);
              });
              return hasRaces ? year : null;
            }),
        );
        if (!active) return;
        const years = yearsWithRaces
          .filter((year): year is number => year !== null)
          .sort((left, right) => right - left);
        setAvailableYears(years);
        if (years.length) {
          setStagedYear((current) => years.includes(current) ? current : years[0]);
        } else {
          setSessionLoadError("No race sessions are available for 2024 or later.");
        }
      } catch (loadError) {
        if (!active) return;
        setAvailableYears([]);
        setSessionLoadError(loadError instanceof Error ? loadError.message : "Unable to load available seasons.");
      }
    };

    loadAvailableYears();
    return () => { active = false; };
  }, []);

  const invalidateSimulation = (clearResult = false) => {
    simulationRunId.current += 1;
    setLoading(false);
    setRadioMessage(null);
    if (clearResult) {
      setResult(null);
      setSimulatedStrategy(null);
    }
  };
  const lapLengthKm = sessionMeta?.lap_length_km ?? 0;
  const totalDistanceKm = sessionMeta?.total_distance_km ?? totalLaps * lapLengthKm;
  const greenFlagPitLossSeconds = sessionMeta?.green_flag_pit_loss_seconds ?? 21.0;
  const orderedPitStops = useMemo(() => normalizePitStops(pitStops, totalLaps), [pitStops, totalLaps]);
  const strategyChangedSinceSimulation = Boolean(
    result
    && simulatedStrategy
    && (
      simulatedStrategy.startingCompound !== startingCompound
      || simulatedStrategy.pitStops.length !== orderedPitStops.length
      || simulatedStrategy.pitStops.some(
        (stop, index) => stop.lap !== orderedPitStops[index]?.lap
          || stop.compound !== orderedPitStops[index]?.compound,
      )
    ),
  );
  const compoundLives = useMemo(
    () => Object.fromEntries(compounds.flatMap((compound) => {
      const config = sessionMeta?.compound_config?.[compound];
      return config
        ? [[compound, {
            minLaps: config.min_laps,
            maxLaps: config.max_useful_life,
            maxUsefulLife: config.max_useful_life,
            color: config.color,
          }]]
        : [];
    })) as Partial<Record<Compound, CompoundLife>>,
    [sessionMeta?.compound_config]
  );
  const selectedCompoundLife = compoundLives[startingCompound];

  useEffect(() => {
    let socket: WebSocket | null = null;
    let reconnectDelay = 2000;
    let retryTimer: number | undefined;

    const connect = () => {
      socket = new WebSocket(toWebSocketUrl(backendUrl));

      socket.onopen = () => {
        setRadarStatus("live");
        setBackendOffline(false);
        reconnectDelay = 2000;
      };

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data) as LiveAlert;
          const normalizedAlert: LiveAlert = { ...payload, ts: payload.ts || new Date().toISOString() };
          setLiveAlerts((prev) => [normalizedAlert, ...prev].slice(0, 5));
          setEventLog((prev) => [{ type: normalizedAlert.type, message: normalizedAlert.message, ts: normalizedAlert.ts }, ...prev].slice(0, 5));
          if (normalizedAlert.type === "UNDERCUT_ALERT" || normalizedAlert.type === "TRACK_FLAG") {
            setLiveToast(normalizedAlert);
            window.setTimeout(() => setLiveToast(null), 4500);
          }
        } catch {
          const fallbackAlert: LiveAlert = {
            type: "GAP_COLLAPSE",
            message: "Live race event received.",
            ts: new Date().toISOString(),
          };
          setLiveAlerts((prev) => [fallbackAlert, ...prev].slice(0, 5));
        }
      };

      socket.onclose = () => {
        setRadarStatus("reconnecting");
        setBackendOffline(true);
        retryTimer = window.setTimeout(() => connect(), reconnectDelay);
        reconnectDelay = Math.min(reconnectDelay * 2, 16000);
      };

      socket.onerror = () => {
        setRadarStatus("reconnecting");
        setBackendOffline(true);
      };
    };

    connect();
    return () => {
      if (retryTimer) window.clearTimeout(retryTimer);
      if (socket) socket.close();
    };
  }, []);

  useEffect(() => {
    let active = true;
    const loadAvailableSessions = async () => {
      try {
        const response = await fetch(`${backendUrl}/api/sessions/available?year=${stagedYear}`);
        if (!response.ok) {
          const payload = await response.json().catch(() => ({}));
          throw new Error(payload.detail || `Unable to load races for ${stagedYear}.`);
        }

        const data = await response.json();
        const entries = (data.races ?? [])
          .map((race: { grand_prix?: string; label?: string; round?: number; year?: number }) => {
            const label = String(race.grand_prix ?? race.label ?? "").trim();
            if (!label || /pre-season|testing/i.test(label)) return null;
            return {
              key: `${race.year ?? stagedYear}-${label.replace(/\s+/g, "-")}-${race.round ?? 0}`,
              label,
              value: label,
            };
          })
          .filter(Boolean) as Array<{ key: string; label: string; value: string }>;

        const deduped = entries.length > 0
          ? entries.filter((entry, index, array) => array.findIndex((other) => other.key === entry.key && other.value === entry.value) === index)
          : [];

        if (!active) return;
        setAvailableGps(deduped);

        const currentExists = deduped.some((entry) => entry.key === stagedGrandPrixKey);
        if (!currentExists && deduped[0]) {
          setStagedGrandPrixKey(deduped[0].key);
          setStagedGrandPrix(deduped[0].value);
        } else if (!deduped.length) {
          setStagedGrandPrixKey("");
          setStagedGrandPrix("");
          setSessionLoadError(`No race sessions are available for ${stagedYear}.`);
        }
      } catch (loadError) {
        if (!active) return;
        setAvailableGps([]);
        setSessionLoadError(loadError instanceof Error ? loadError.message : `Unable to load races for ${stagedYear}.`);
      }
    };

    loadAvailableSessions();
    return () => { active = false; };
  }, [stagedYear, sessionListRetryToken]);

  useEffect(() => {
    if (!stagedGrandPrix || !stagedYear) {
      setAvailableDrivers([]);
      setStagedDriver(0);
      return;
    }

    let active = true;
    const loadDrivers = async () => {
      setSessionLoadError(null);
      setAvailableDrivers([]);
      try {
        const params = new URLSearchParams({ year: String(stagedYear), grand_prix: stagedGrandPrix });
        const response = await fetch(`${backendUrl}/api/drivers?${params.toString()}`);
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(payload.detail || `Unable to load drivers for ${stagedGrandPrix}.`);
        }

        const drivers = (payload.drivers ?? []).filter(
          (entry: DriverRosterEntry) => Boolean(entry?.code?.trim() && entry?.number?.trim())
        ) as DriverRosterEntry[];
        if (!active) return;
        setAvailableDrivers(drivers);
        const firstDriver = drivers[0];
        const firstDriverNumber = firstDriver ? Number(firstDriver.number) : 0;
        setStagedDriver(firstDriverNumber);
        setSelectedDriverNumber(firstDriverNumber);
        if (!drivers.length) setSessionLoadError(`No drivers were returned for ${stagedGrandPrix}.`);
      } catch (loadError) {
        if (!active) return;
        setAvailableDrivers([]);
        setStagedDriver(0);
        setSelectedDriverNumber(0);
        setSessionLoadError(loadError instanceof Error ? loadError.message : `Unable to load drivers for ${stagedGrandPrix}.`);
      }
    };

    loadDrivers();
    return () => { active = false; };
  }, [stagedYear, stagedGrandPrix, driverRosterRetryToken]);

  const driverOptions = useMemo(() => {
    const drivers = sessionMeta?.drivers ?? {};
    return Object.values(drivers)
      .map((driver) => ({
        driver_number: Number(driver.driver_number),
        driver_name: driver.driver_name || `Driver ${driver.driver_number}`,
        finish_position: driver.finish_position ?? null,
        total_time_seconds: driver.total_time_seconds ?? null,
      }))
      .sort((a, b) => (a.finish_position ?? 999) - (b.finish_position ?? 999));
  }, [sessionMeta]);

  const driverSelectOptions = useMemo(() => {
    const summaries = sessionMeta?.race_summary ?? [];
    return availableDrivers
      .map((rosterDriver, index) => {
        const driverNumber = Number(rosterDriver.number);
        const driverMeta = sessionMeta?.drivers?.[String(driverNumber)];
        const summary = summaries.find((entry) => Number(entry.driver_number) === driverNumber);
        const status = String(summary?.status ?? driverMeta?.status ?? "").trim().toUpperCase();
        const isDnf = Boolean(
          summary?.is_dnf
          || driverMeta?.is_dnf
          || ["DNF", "RETIRED", "DISQUALIFIED", "WITHDRAWN"].includes(status),
        );
        const rawPosition = summary?.position ?? driverMeta?.finish_position;
        const parsedPosition = Number(rawPosition);
        const finishPosition = Number.isFinite(parsedPosition) && parsedPosition > 0
          ? parsedPosition
          : null;
        const team = driverMeta?.team_name?.trim() || summary?.team?.trim() || rosterDriver.team.trim();
        const dnfLap = summary?.dnf_lap ?? driverMeta?.dnf_lap ?? null;
        return {
          ...rosterDriver,
          driverNumber,
          team,
          finishPosition,
          isDnf,
          dnfLap,
          index,
        };
      })
      .sort((left, right) => {
        if (left.isDnf !== right.isDnf) return left.isDnf ? 1 : -1;
        if (left.finishPosition != null && right.finishPosition != null) {
          return left.finishPosition - right.finishPosition || left.index - right.index;
        }
        if (left.finishPosition != null) return -1;
        if (right.finishPosition != null) return 1;
        return left.index - right.index;
      });
  }, [availableDrivers, sessionMeta]);

  const blockedBySummary = useMemo(() => {
    const windows: Array<{ code: string; start: number; end: number }> = [];
    const blockedLaps = (result?.lap_breakdown ?? [])
      .filter((entry): entry is typeof entry & { lap: number; blocked_by: string } =>
        Number.isInteger(entry.lap) && Boolean(entry.blocked_by?.trim()))
      .sort((left, right) => left.lap - right.lap);

    for (const entry of blockedLaps) {
      const code = entry.blocked_by.trim().toUpperCase();
      const previous = windows[windows.length - 1];
      if (previous?.code === code && previous.end + 1 === entry.lap) {
        previous.end = entry.lap;
      } else {
        windows.push({ code, start: entry.lap, end: entry.lap });
      }
    }

    const drivers = Object.values(sessionMeta?.drivers ?? {});
    return windows.map(({ code, start, end }) => {
      const rival = drivers.find((driver) => driver.code?.toUpperCase() === code);
      const number = rival?.driver_number;
      const lapRange = start === end ? `L${start}` : `L${start}–${end}`;
      return `${code}${number != null ? ` (#${number})` : ""} · ${lapRange}`;
    });
  }, [result?.lap_breakdown, sessionMeta?.drivers]);

  const selectedDriver = driverOptions.find((driver) => driver.driver_number === selectedDriverNumber)
    ?? driverOptions[0]
    ?? (() => {
      const rosterDriver = availableDrivers.find((driver) => Number(driver.number) === stagedDriver);
      return rosterDriver
        ? {
            driver_number: Number(rosterDriver.number),
            driver_name: rosterDriver.name,
            finish_position: null,
            total_time_seconds: null,
          }
        : null;
    })();

  const currentDriver = useMemo(
    () => (sessionMeta?.drivers ? Object.values(sessionMeta.drivers).find((driver) => Number(driver.driver_number) === Number(selectedDriverNumber)) : null) ?? null,
    [sessionMeta, selectedDriverNumber]
  );
  const selectedTeamName = currentDriver?.team_name?.trim()
    || availableDrivers.find((driver) => Number(driver.number) === stagedDriver)?.team?.trim()
    || sessionMeta?.team_name?.trim()
    || "Team data pending";

  const teamColor = useMemo(() => {
    const normalized = selectedTeamName;

    if (normalized === "Team data pending" || normalized === "Official Team") {
      return CONSTRUCTOR_THEMES.Default;
    }

    const exactMatch = CONSTRUCTOR_THEMES[normalized];
    if (exactMatch) return exactMatch;

    const matchKey = Object.keys(CONSTRUCTOR_THEMES).find((name) => {
      const candidate = name.toLowerCase();
      return normalized.toLowerCase().includes(candidate.toLowerCase()) || candidate.toLowerCase().includes(normalized.toLowerCase());
    });

    return matchKey ? CONSTRUCTOR_THEMES[matchKey] : CONSTRUCTOR_THEMES.Default;
  }, [selectedTeamName]);

  const selectedRaceSummary = useMemo(
    () => sessionMeta?.race_summary?.find((driver) => Number(driver.driver_number) === Number(selectedDriverNumber)) ?? null,
    [sessionMeta, selectedDriverNumber]
  );
  const selectedDriverOption = driverSelectOptions.find((driver) => driver.driverNumber === selectedDriverNumber);
  const driverActualTotalTimeSeconds = selectedRaceSummary?.driver_clean_race_time_seconds ?? selectedRaceSummary?.total_time_seconds ?? selectedDriver?.total_time_seconds ?? sessionMeta?.driver_actual_time_seconds ?? sessionMeta?.target_driver_total_time_seconds ?? sessionMeta?.actual_total_time_seconds ?? null;
  const selectedDriverIsDnf = Boolean(selectedRaceSummary?.is_dnf || currentDriver?.is_dnf || selectedDriverOption?.isDnf || sessionMeta?.target_driver_is_dnf);
  const dnfLap = selectedRaceSummary?.dnf_lap ?? currentDriver?.dnf_lap ?? selectedDriverOption?.dnfLap ?? sessionMeta?.target_driver_dnf_lap ?? 1;
  const replayUnavailable = selectedDriverIsDnf || driverActualTotalTimeSeconds == null || !Number.isFinite(Number(driverActualTotalTimeSeconds)) || Number(driverActualTotalTimeSeconds) <= 0;

  const actualStrategySummary = useMemo(() => {
    const stints = sessionMeta?.driver_actual_strategy ?? [];
    if (!stints.length) return "No actual stint data available";
    return stints.map((stint) => `${stint.compound} (L${stint.start_lap}-L${stint.end_lap})`).join(" → ");
  }, [sessionMeta]);

  const raceBriefingFlags = useMemo(() => {
    const ranges: RaceFlag[] = [
      ...(sessionMeta?.race_flags ?? []),
      ...(sessionMeta?.flag_events ?? []).map((event) => ({
        type: event.type,
        lap_start: event.lap_start ?? event.lap,
        lap_end: event.lap_end ?? event.lap_start ?? event.lap,
        pit_loss: event.pit_loss,
      })),
      ...(sessionMeta?.safety_car_laps ?? []).map(([start, end]) => ({
        type: "SAFETY_CAR",
        lap_start: start,
        lap_end: end ?? start,
      })),
      ...(sessionMeta?.vsc_laps ?? []).map(([start, end]) => ({
        type: "VSC",
        lap_start: start,
        lap_end: end ?? start,
      })),
      ...(sessionMeta?.yellow_flag_laps ?? []).map(([start, end]) => ({
        type: "YELLOW_FLAG",
        lap_start: start,
        lap_end: end ?? start,
      })),
      ...(sessionMeta?.track_status_by_lap ?? []).map((type, index) => ({
        type,
        lap_start: index + 1,
        lap_end: index + 1,
      })),
    ];

    const normalized = ranges
      .map((range) => ({
        type: normalizeFlagType(String(range.type ?? "")),
        lap_start: Number(range.lap_start),
        lap_end: Number(range.lap_end),
        pit_loss: typeof range.pit_loss === "number" && Number.isFinite(range.pit_loss)
          ? range.pit_loss
          : undefined,
      }))
      .filter((range): range is RaceFlagPeriod => Boolean(
        range.type
        && Number.isInteger(range.lap_start)
        && Number.isInteger(range.lap_end)
        && range.lap_start > 0
        && range.lap_end >= range.lap_start,
      ))
      .sort((a, b) => a.lap_start - b.lap_start || a.lap_end - b.lap_end);
    const grouped: RaceFlagPeriod[] = [];
    for (const range of normalized) {
      const previous = grouped[grouped.length - 1];
      if (previous && previous.type === range.type && range.lap_start <= previous.lap_end + 1) {
        previous.lap_end = Math.max(previous.lap_end, range.lap_end);
        previous.pit_loss ??= range.pit_loss;
        continue;
      }
      grouped.push({ ...range });
    }

    return grouped;
  }, [sessionMeta]);

  const trackStatusLabel = useMemo(() => {
    return formatTrackStatusLabel(raceBriefingFlags);
  }, [raceBriefingFlags]);

  const activeCompoundSectorProfile = useMemo(() => {
    const profiles = sessionMeta?.compound_sector_profiles ?? {};
    return profiles[startingCompound] ?? null;
  }, [sessionMeta, startingCompound]);

  useEffect(() => {
    if (!sessionMeta || !selectedDriverNumber) {
      setSessionDataDriverStints({});
      return;
    }

    const key = String(selectedDriverNumber);
    const candidateStints = sessionMeta.driver_stints?.[key] ?? sessionMeta.driver_actual_strategy ?? [];
    if (!candidateStints.length) {
      setSessionDataDriverStints((current) => ({ ...current, [key]: [] }));
      return;
    }

    const normalized = candidateStints
      .map((stint) => ({
        start_lap: Number(stint.start_lap ?? stint.end_lap ?? 1),
        end_lap: Number(stint.end_lap ?? stint.start_lap ?? 1),
        compound: String(stint.compound ?? "MEDIUM").toUpperCase(),
      }))
      .filter((stint) => Number.isFinite(stint.start_lap) && Number.isFinite(stint.end_lap));

    setSessionDataDriverStints((current) => ({ ...current, [key]: normalized }));
  }, [sessionMeta, selectedDriverNumber]);

  useEffect(() => {
    if (!sessionMeta || !selectedDriverNumber) {
      return;
    }
    if (sharedReplayDriverNumber.current === selectedDriverNumber) {
      return;
    }

    const driverStints = sessionDataDriverStints[String(selectedDriverNumber)] ?? [];
    const driverStrategy = sessionMeta.race_summary?.find(
      (driver) => Number(driver.driver_number) === Number(selectedDriverNumber),
    )?.strategy;
    const normalizedStints = driverStrategy?.stints ?? driverStints;
    const actualStartCompound = normalizedStints[0]?.compound && compounds.includes(normalizedStints[0].compound as Compound)
      ? (normalizedStints[0].compound as Compound)
      : null;

    const summaryPitStops = driverStrategy?.pit_stops ?? [];
    const actualPitStops = (summaryPitStops.length > 0
      ? summaryPitStops
      : normalizedStints.slice(0, -1).flatMap((stint, index) => {
        const nextCompound = normalizedStints[index + 1]?.compound;
        if (!nextCompound || !compounds.includes(nextCompound as Compound)) {
          return [];
        }
        return [{
          lap: Number(stint.end_lap ?? 1),
          compound: nextCompound,
        }];
      }))
      .flatMap((stop) => {
        const compound = compounds.find((option) => option === stop.compound.toUpperCase());
        const lap = Number(stop.lap);
        return compound && Number.isFinite(lap) ? [{ lap, compound }] : [];
      });

    if (actualStartCompound) {
      setStartingCompound(actualStartCompound);
    }
    setPitStops(normalizePitStops(actualPitStops, totalLaps || sessionMeta.total_laps || 0));
  }, [sessionMeta, selectedDriverNumber, sessionDataDriverStints, totalLaps]);

  const isWetSession = Boolean(
    sessionMeta?.weather_summary?.rainfall
    || sessionMeta?.race_flags?.some((flag) => String(flag.type ?? "").toUpperCase().includes("WET"))
    || sessionMeta?.surface_state?.some((state) => ["DAMP", "WET"].includes(String(state).toUpperCase()))
    || sessionMeta?.driver_actual_strategy?.some((stint) => ["INTERMEDIATE", "WET"].includes(stint.compound.toUpperCase()))
  );
  const raceHadWetTyreStints = Boolean(
    sessionMeta?.race_summary?.some((driver) =>
      driver.strategy?.stints?.some((stint) => ["INTERMEDIATE", "WET"].includes(stint.compound.toUpperCase()))
    )
    || sessionMeta?.driver_actual_strategy?.some((stint) => ["INTERMEDIATE", "WET"].includes(stint.compound.toUpperCase()))
  );
  const violatesDryCompoundRule = (strategy: SimulatedStrategy) => {
    const strategyCompounds = [strategy.startingCompound, ...strategy.pitStops.map((stop) => stop.compound)];
    const usesWetCompound = strategyCompounds.some((compound) => ["INTERMEDIATE", "WET"].includes(compound));
    const usesOnlyDryCompounds = strategyCompounds.every((compound) => ["SOFT", "MEDIUM", "HARD"].includes(compound));
    const distinctDryCompoundCount = new Set(strategyCompounds.filter((compound) => ["SOFT", "MEDIUM", "HARD"].includes(compound))).size;
    return Boolean(sessionMeta)
      && !isWetSession
      && !raceHadWetTyreStints
      && !usesWetCompound
      && usesOnlyDryCompounds
      && distinctDryCompoundCount < 2;
  };
  const dryCompoundRuleWarning = violatesDryCompoundRule({ startingCompound, pitStops: orderedPitStops });
  const hardSetCount = useMemo(() => [startingCompound, ...pitStops.map((stop) => stop.compound)].filter((compound) => compound === "HARD").length, [pitStops, startingCompound]);
  const hardSetWarning = hardSetCount > 2
    ? `Uses >2 HARD stints (${hardSetCount} total; requires scrubbed set or pit-lane drive-through).`
    : null;

  const stintTimeline = useMemo(() => {
    const segments: Array<{ label: Compound; start: number; end: number; laps: number }> = [];
    let currentLap = 1;
    let currentCompound = startingCompound;

    for (const stop of orderedPitStops) {
      if (currentLap <= stop.lap) {
        segments.push({ label: currentCompound, start: currentLap, end: stop.lap, laps: stop.lap - currentLap + 1 });
      }
      currentCompound = stop.compound;
      currentLap = stop.lap + 1;
    }

    if (currentLap <= totalLaps) {
      segments.push({ label: currentCompound, start: currentLap, end: totalLaps, laps: totalLaps - currentLap + 1 });
    }
    return segments;
  }, [orderedPitStops, startingCompound, totalLaps]);

  const addPitStop = () => {
    invalidateSimulation();
    setError(null);
    setPitStops((previous) => {
      const normalized = normalizePitStops(previous, totalLaps);
      const maxStops = Math.max(0, Math.floor((Math.floor(totalLaps) - 4) / 2) + 1);
      if (normalized.length >= maxStops) return normalized;
      return normalizePitStops([...normalized, { lap: Math.round(totalLaps / 2), compound: "SOFT" }], totalLaps);
    });
  };

  const updatePitStop = (index: number, field: "lap" | "compound", value: number | string) => {
    invalidateSimulation();
    setError(null);
    setPitStops((previous) => {
      const normalized = normalizePitStops(previous, totalLaps);
      return normalizePitStops(normalized.map((stop, i) => (i === index ? { ...stop, [field]: value } : stop)), totalLaps);
    });
  };

  const canRemovePitStop = (index: number) => {
    return index >= 0 && index < orderedPitStops.length;
  };

  const removePitStop = (index: number) => {
    if (!canRemovePitStop(index)) return;
    invalidateSimulation();
    setError(null);
    setPitStops((previous) => normalizePitStops(
      normalizePitStops(previous, totalLaps).filter((_, stopIndex) => stopIndex !== index),
      totalLaps
    ));
  };

  const fetchRadioMessage = async (
    driverNumber: number,
    timeDeltaSeconds: number,
    blunderAvoided: boolean,
    simulationContext: Record<string, unknown>,
    requestId: number,
  ) => {
    try {
      const response = await fetch(`${backendUrl}/api/radio`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          driver_number: driverNumber,
          time_delta_seconds: timeDeltaSeconds,
          blunder_avoided: blunderAvoided,
          simulation_context: simulationContext,
        }),
      });

      if (!response.ok) throw new Error(`Radio request failed (${response.status})`);
      const data = await response.json();
      if (requestId === simulationRunId.current) {
        setRadioMessage(data.radio_message || data.message || "No radio transmission available.");
      }
    } catch {
      if (requestId === simulationRunId.current) {
        const driverName = String(simulationContext.driver_name || "").trim();
        const driverLabel = String(
          simulationContext.driver_code
          || driverName.split(/\s+/).pop()
          || "",
        ).trim();
        setRadioMessage(`${driverLabel ? `${driverLabel}, ` : ""}this is the pit wall. We are staying on plan and pushing for the next window.`);
      }
    }
  };

  const handleSubmit = async (strategyOverride?: SimulatedStrategy) => {
    const strategyToRun = strategyOverride ?? { startingCompound, pitStops: orderedPitStops };
    if (replayUnavailable || violatesDryCompoundRule(strategyToRun)) return;
    const requestId = simulationRunId.current + 1;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 120_000);
    simulationRunId.current = requestId;
    setLoading(true);
    setError(null);
    setRadioMessage(null);
    setBackendOffline(false);

    try {
      const pitStopsToRun = normalizePitStops(strategyToRun.pitStops, totalLaps).map((stop) => ({ lap: stop.lap, compound: stop.compound }));
      const response = await fetch(`${backendUrl}/api/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          driver_number: selectedDriverNumber,
          starting_compound: strategyToRun.startingCompound,
          pit_stops: pitStopsToRun,
          year: sessionMeta?.year,
          grand_prix: sessionMeta?.grand_prix ?? sessionMeta?.circuit,
        }),
      });

      if (!response.ok) {
        let serverError = `Request failed (${response.status})`;
        try {
          const payload = await response.json();
          const detail = payload?.detail;
          if (typeof detail === "string") serverError = normalizeApiErrorMessage(detail);
          else if (Array.isArray(detail)) serverError = detail
            .map((item) => normalizeApiErrorMessage(item?.msg || item?.loc?.join(".") || "Validation error"))
            .join("; ");
          else if (payload?.message) serverError = normalizeApiErrorMessage(String(payload.message));
        } catch {
          const text = await response.text().catch(() => "");
          if (text) serverError = text;
        }
        if (requestId === simulationRunId.current) setError(normalizeApiErrorMessage(serverError));
        return;
      }

      if (requestId !== simulationRunId.current) return;
      const data = await response.json() as StrategyResult;
      const deltaSeconds = Number(data.total_net_delta);
      if (!Number.isFinite(deltaSeconds)) {
        throw new Error("Simulation response did not include a valid delta.");
      }
      setResult({ ...data, total_net_delta: deltaSeconds, time_delta_seconds: deltaSeconds });
      setSimulatedStrategy({
        startingCompound: strategyToRun.startingCompound,
        pitStops: pitStopsToRun.map((stop) => ({ ...stop })),
      });
      const radioDelta = Number(data.delta_median ?? deltaSeconds);
      const confidenceBand = Number(data.confidence_band ?? 0);
      const actualStopCount = data.team_strategy?.strategy?.pit_stops?.length ?? 0;
      const skippedActualStop = pitStopsToRun.length < actualStopCount;
      const hasRedFlag = Boolean(data.race_conditions?.red_flag_laps?.length);
      const netPitDelta = (data.lap_breakdown ?? []).reduce(
        (sum, lap) => sum + Number(lap.pit_delta_seconds ?? 0),
        0,
      );
      const radioDriver = availableDrivers.find(
        (entry) => Number(entry.number) === selectedDriverNumber,
      );
      await fetchRadioMessage(
        selectedDriverNumber,
        radioDelta,
        radioDelta < -0.3,
        {
          time_lost_in_traffic: data.time_lost_in_traffic ?? 0,
          laps_in_traffic: data.laps_in_traffic ?? 0,
          pit_loss_applied: data.pit_loss_applied ?? [],
          tyre_cliff_laps_hit: data.tyre_cliff_laps_hit ?? 0,
          tyre_cliff_compounds: data.tyre_cliff_compounds ?? [],
          total_cliff_penalty_seconds: data.total_cliff_penalty_seconds ?? 0,
          blocked_traffic_laps: data.blocked_traffic_laps ?? 0,
          net_pit_loss_diff_seconds:
            data.net_pit_loss_diff_seconds ?? data.net_sc_vsc_pit_loss_diff_seconds ?? 0,
          net_sc_vsc_pit_loss_diff_seconds: data.net_sc_vsc_pit_loss_diff_seconds ?? 0,
          driver_name: radioDriver?.name || radioDriver?.code || selectedRaceSummary?.driver_name,
          driver_code: radioDriver?.code,
          net_pit_lane_advantage_seconds:
            (hasRedFlag || skippedActualStop) && netPitDelta < -1
              ? Math.abs(netPitDelta)
              : 0,
          is_exact_benchmark: data.is_exact_benchmark ?? false,
          confidence_band: confidenceBand,
          confidence_level: confidenceBand <= 1.5 ? "high" : confidenceBand <= 4 ? "moderate" : "low",
          prob_faster: data.prob_faster ?? 0,
        },
        requestId,
      );
    } catch (err) {
      if (requestId !== simulationRunId.current) return;
      if (controller.signal.aborted) {
        setError("Race simulation timed out after 120 seconds. Check the backend logs, then retry.");
      } else if (err instanceof TypeError) {
        setBackendOffline(true);
        setError("The browser could not read the simulation response. Check API connectivity/CORS and the backend logs.");
      } else {
        setError(err instanceof Error ? err.message : "Failed to simulate strategy. Please check the backend.");
      }
    } finally {
      window.clearTimeout(timeoutId);
      if (requestId === simulationRunId.current) setLoading(false);
    }
  };

  const handleLoadSession = async () => {
    const selectedDriver = availableDrivers.find((entry) => Number(entry.number) === stagedDriver);
    if (!stagedGrandPrix || !stagedGrandPrixIsReady || !selectedDriver) {
      setSessionLoadError("Select a race and a driver from the loaded session roster.");
      return;
    }
    if (!sharedStrategy.current) {
      sharedReplayApplied.current = false;
      sharedReplayDriverNumber.current = null;
      setAutoSimulationRequest(null);
    }

    const requestedYear = stagedYear;
    const requestedGrandPrix = stagedGrandPrix;
    const requestedDriverCode = selectedDriver.code;

    const requestId = simulationRunId.current + 1;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 300_000);
    simulationRunId.current = requestId;
    setIsLoading(true);
    setLoadingRaceMeta(true);
    setSessionMeta(null);
    setResult(null);
    setSimulatedStrategy(null);
    setRadioMessage(null);
    setError(null);
    setSessionLoadError(null);
    setBackendOffline(false);
    setLiveToast(null);
    setTotalLaps(0);
    setPitStops([]);

    try {
      const params = new URLSearchParams({
        year: String(requestedYear),
        grand_prix: requestedGrandPrix,
        driver: requestedDriverCode,
      });
      const response = await fetch(`${backendUrl}/api/session?${params.toString()}`, { signal: controller.signal });
      const responseText = await response.text();
      let payload: Record<string, unknown> = {};
      if (responseText) {
        try {
          payload = JSON.parse(responseText) as Record<string, unknown>;
        } catch {
          if (!response.ok) {
            throw new Error(`Unable to load telemetry for ${requestedGrandPrix} (HTTP ${response.status}). The backend returned an unreadable error response.`);
          }
          throw new Error(`Unable to load telemetry for ${requestedGrandPrix}: the backend returned invalid JSON.`);
        }
      }

      if (!response.ok) {
        const detail = payload.detail;
        throw new Error(
          typeof detail === "string" && detail.trim()
            ? detail
            : `Unable to load telemetry for ${requestedGrandPrix} (HTTP ${response.status}).`,
        );
      }

      const data = payload as SessionMeta;
      const lapCount = typeof data.total_laps === "number" ? data.total_laps : 0;
      const driverSet = Object.values(data.drivers ?? {}) as DriverMeta[];
      if (!lapCount || driverSet.length === 0 || !data.race_summary?.length || !data.baseline_classification?.length) {
        throw new Error(`Incomplete telemetry data received for ${requestedGrandPrix}.`);
      }
      if (requestId !== simulationRunId.current) return;

      const loadedDriverNumber = Number(data.target_driver_number) || Number(selectedDriver.number);
      const targetSummary = data.race_summary.find((driver) => Number(driver.driver_number) === loadedDriverNumber);
      const actualStints = targetSummary?.strategy?.stints ?? [];
      const targetLapCount = Math.max(
        1,
        Math.min(
          lapCount,
          Number(targetSummary?.laps_completed)
            || Math.max(0, ...actualStints.map((stint) => Number(stint.end_lap) || 0))
            || lapCount,
        ),
      );
      const firstCompound = actualStints[0]?.compound?.toUpperCase();
      const loadedStartingCompound = compounds.find((compound) => compound === firstCompound) ?? startingCompound;
      let actualPitStops = (targetSummary?.strategy?.pit_stops ?? [])
        .map((stop) => ({
          lap: Number(stop.lap),
          compound: compounds.find((compound) => compound === stop.compound.toUpperCase()),
        }))
        .filter((stop): stop is PitStop => Number.isFinite(stop.lap) && Boolean(stop.compound));

      if (actualPitStops.length === 0 && actualStints.length > 1) {
        actualPitStops = actualStints.slice(0, -1).flatMap((stint, index) => {
          const compound = compounds.find((option) => option === actualStints[index + 1]?.compound.toUpperCase());
          return compound ? [{ lap: stint.end_lap, compound }] : [];
        });
      }

      setSelectedDriverNumber(loadedDriverNumber);
      setStagedDriver(loadedDriverNumber);
      setSessionMeta(data);
      setTotalLaps(targetLapCount);
      setStartingCompound(loadedStartingCompound);
      setPitStops(normalizePitStops(actualPitStops, targetLapCount));
    } catch (loadError) {
      if (requestId === simulationRunId.current) {
        const message = controller.signal.aborted
          ? `Loading ${requestedGrandPrix} timed out after 5 minutes. Check the backend logs, then retry.`
          : loadError instanceof TypeError
          ? "The browser could not read the session response. Check API connectivity/CORS and the backend logs, then retry."
          : loadError instanceof Error
            ? loadError.message
            : `Failed to load ${requestedGrandPrix}.`;
        setBackendOffline(controller.signal.aborted || loadError instanceof TypeError);
        setSessionLoadError(message);
      }
    } finally {
      window.clearTimeout(timeoutId);
      if (requestId === simulationRunId.current) {
        setLoadingRaceMeta(false);
        setIsLoading(false);
      }
    }
  };

  const completeQueuedStrategy = (shared: NonNullable<typeof sharedStrategy.current>, driverNumber: number, raceLaps: number) => {
    sharedReplayApplied.current = true;
    sharedReplayDriverNumber.current = driverNumber;
    setStagedDriver(driverNumber);
    setSelectedDriverNumber(driverNumber);
    setStartingCompound(shared.compound);
    setPitStops(normalizePitStops(shared.stops, raceLaps));
    sharedStrategy.current = null;
    queueAutoSimulation({
      startingCompound: shared.compound,
      pitStops: normalizePitStops(shared.stops, raceLaps),
    });
  };

  const applyFamousWhatIf = (scenario: FamousWhatIf) => {
    const race = availableGps.find((entry) => entry.value.toLowerCase() === scenario.grandPrix.toLowerCase());
    const driver = availableDrivers.find((entry) => entry.code.toLowerCase() === scenario.driver.toLowerCase());
    sharedStrategy.current = {
      year: scenario.year,
      grandPrix: scenario.grandPrix,
      driver: scenario.driver,
      compound: scenario.compound,
      stops: scenario.stops.map((stop) => ({ ...stop })),
    };
    sharedAutoLoadStarted.current = false;
    sharedReplayApplied.current = false;
    sharedReplayDriverNumber.current = null;
    autoLoadAttempt.current = "";
    invalidateSimulation(true);
    setError(null);
    setSessionLoadError(null);
    setAutoSimulationRequest(null);

    if (stagedYear !== scenario.year) {
      setAvailableGps([]);
      setAvailableDrivers([]);
      setSessionMeta(null);
      setStagedGrandPrixKey("");
      setStagedGrandPrix("");
      setStagedDriver(0);
      setSelectedDriverNumber(0);
      setStagedYear(scenario.year);
      return;
    }

    if (!race) return;

    const sameRaceWasSelected = stagedGrandPrix.toLowerCase() === scenario.grandPrix.toLowerCase();
    const driverNumber = driver ? Number(driver.number) : 0;
    const loadedGrandPrix = String(sessionMeta?.grand_prix ?? sessionMeta?.race_name ?? "").trim().toLowerCase();
    const sessionAlreadyLoaded = Boolean(
      driverNumber
      && sessionMeta
      && Number(sessionMeta.year) === scenario.year
      && loadedGrandPrix === scenario.grandPrix.toLowerCase()
      && Number(sessionMeta.target_driver_number) === driverNumber,
    );
    setStagedGrandPrixKey(race.key);
    setStagedGrandPrix(race.value);
    if (!sameRaceWasSelected) {
      setAvailableDrivers([]);
      if (!sessionAlreadyLoaded) {
        setSessionMeta(null);
        setStagedDriver(0);
        setSelectedDriverNumber(0);
      }
    }
    if (!driver) return;

    const queuedStrategy = sharedStrategy.current;
    if (sessionAlreadyLoaded && queuedStrategy) {
      sharedAutoLoadStarted.current = true;
      completeQueuedStrategy(queuedStrategy, driverNumber, totalLaps || sessionMeta?.total_laps || 0);
    }
  };

  useEffect(() => {
    if (
      sharedStrategy.current
      || !stagedGrandPrixIsReady
      || !stagedDriver
      || !availableDrivers.length
      || isLoading
    ) return;

    const selectedDriver = availableDrivers.find((entry) => Number(entry.number) === stagedDriver);
    if (!selectedDriver) return;
    const loadedGrandPrix = String(
      sessionMeta?.grand_prix ?? sessionMeta?.race_name ?? sessionMeta?.circuit ?? "",
    ).trim().toLowerCase();
    const requestedGrandPrix = stagedGrandPrix.trim().toLowerCase();
    if (
      sessionMeta
      && Number(sessionMeta.year) === stagedYear
      && loadedGrandPrix === requestedGrandPrix
      && Number(sessionMeta.target_driver_number) === stagedDriver
    ) return;

    const attemptKey = `${stagedYear}|${stagedGrandPrixKey}|${stagedDriver}`;
    if (autoLoadAttempt.current === attemptKey) return;
    autoLoadAttempt.current = attemptKey;
    void handleLoadSession();
  }, [
    availableDrivers,
    isLoading,
    sessionMeta,
    stagedDriver,
    stagedGrandPrix,
    stagedGrandPrixIsReady,
    stagedGrandPrixKey,
    stagedYear,
  ]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const year = Number(params.get("year"));
    const grandPrix = params.get("gp")?.trim();
    const driver = params.get("driver")?.trim();
    const compoundText = params.get("compound")?.toUpperCase();
    const rawStops = params.get("stops");
    if (!Number.isInteger(year) || year < 2024 || !grandPrix || !driver || !compoundText || rawStops === null) return;

    const validCompound = compounds.find((option) => option === compoundText);
    if (!validCompound) {
      setSessionLoadError(`Invalid shared starting compound: ${compoundText}.`);
      return;
    }
    const stops: PitStop[] = [];
    if (rawStops) {
      for (const stop of rawStops.split(",")) {
        const [lapText, stopCompoundText, ...extra] = stop.split(":");
        const lap = Number(lapText);
        const stopCompound = compounds.find((option) => option === stopCompoundText?.toUpperCase());
        if (extra.length || !Number.isInteger(lap) || lap < 1 || !stopCompound) {
          setSessionLoadError(`Invalid shared pit stop: ${stop}.`);
          return;
        }
        stops.push({ lap, compound: stopCompound });
      }
    }

    sharedStrategy.current = { year, grandPrix, driver, compound: validCompound, stops };
    sharedReplayApplied.current = false;
    sharedReplayDriverNumber.current = null;
    setStagedYear(year);
  }, []);

  useEffect(() => {
    const shared = sharedStrategy.current;
    if (!shared || stagedYear !== shared.year || !availableGps.length) return;
    const race = availableGps.find((entry) => entry.value.toLowerCase() === shared.grandPrix.toLowerCase());
    if (!race) {
      setSessionLoadError(`Shared race "${shared.grandPrix}" is not available for ${shared.year}.`);
      sharedStrategy.current = null;
      return;
    }
    if (stagedGrandPrixKey !== race.key) {
      setStagedGrandPrixKey(race.key);
      setStagedGrandPrix(race.value);
    }
  }, [availableGps, stagedGrandPrixKey, stagedYear]);

  useEffect(() => {
    const shared = sharedStrategy.current;
    if (!shared || !availableDrivers.length || stagedYear !== shared.year
      || stagedGrandPrix.toLowerCase() !== shared.grandPrix.toLowerCase()) return;
    const driver = availableDrivers.find((entry) => entry.code.toLowerCase() === shared.driver.toLowerCase());
    if (!driver) {
      setSessionLoadError(`Shared driver "${shared.driver}" is not available for ${shared.grandPrix}.`);
      sharedStrategy.current = null;
      return;
    }
    const number = Number(driver.number);
    if (stagedDriver !== number) {
      setStagedDriver(number);
      return;
    }
    if (!sharedAutoLoadStarted.current) {
      sharedAutoLoadStarted.current = true;
      const loadedGrandPrix = String(sessionMeta?.grand_prix ?? sessionMeta?.race_name ?? "").trim().toLowerCase();
      if (
        sessionMeta
        && Number(sessionMeta.year) === shared.year
        && loadedGrandPrix === shared.grandPrix.toLowerCase()
        && Number(sessionMeta.target_driver_number) === number
      ) {
        completeQueuedStrategy(shared, number, totalLaps || sessionMeta.total_laps || 0);
      } else {
        void handleLoadSession();
      }
    }
  }, [availableDrivers, sessionMeta, stagedDriver, stagedGrandPrix, stagedYear, totalLaps]);

  useEffect(() => {
    const shared = sharedStrategy.current;
    if (!shared || !sessionMeta || !sharedAutoLoadStarted.current || sharedReplayApplied.current) return;
    const sharedDriver = availableDrivers.find((entry) => entry.code.toLowerCase() === shared.driver.toLowerCase());
    const driverNumber = Number(sharedDriver?.number);
    if (!sharedDriver || !driverNumber || Number(sessionMeta.target_driver_number) !== driverNumber) {
      setSessionLoadError(`The loaded session did not match shared driver "${shared.driver}".`);
      sharedStrategy.current = null;
      return;
    }

    completeQueuedStrategy(shared, driverNumber, totalLaps || sessionMeta.total_laps || 0);
  }, [availableDrivers, sessionMeta, totalLaps]);

  useEffect(() => {
    const request = autoSimulationRequest;
    if (
      !request
      || request.id === handledAutoSimulationRequestId.current
      || !sessionMeta
      || !selectedDriverNumber
      || isLoading
    ) return;
    handledAutoSimulationRequestId.current = request.id;
    setAutoSimulationRequest((current) => current?.id === request.id ? null : current);
    if (replayUnavailable) {
      setError("The selected strategy cannot be simulated because this driver has no valid finish benchmark.");
      return;
    }
    void handleSubmit(request.strategy);
  }, [autoSimulationRequest, handleSubmit, isLoading, replayUnavailable, selectedDriverNumber, sessionMeta]);

  const handleRetrySessionLoad = () => {
    if (!stagedGrandPrix) {
      setSessionListRetryToken((token) => token + 1);
    } else if (availableDrivers.length === 0) {
      setDriverRosterRetryToken((token) => token + 1);
    } else {
      void handleLoadSession();
    }
  };

  type StrategyPreset = "real" | "undercut" | "overcut" | "gamble";
  const getPresetStrategy = (preset: StrategyPreset) => {
    const actual = selectedRaceSummary?.strategy;
    const actualCompound = compounds.find((compound) => compound === actual?.stints?.[0]?.compound?.toUpperCase());
    let actualStops = (actual?.pit_stops ?? [])
      .map((stop) => ({
        lap: Number(stop.lap),
        compound: compounds.find((compound) => compound === stop.compound.toUpperCase()),
      }))
      .filter((stop): stop is PitStop => Number.isFinite(stop.lap) && Boolean(stop.compound));
    if (!actualStops.length && actual?.stints && actual.stints.length > 1) {
      actualStops = actual.stints.slice(0, -1).flatMap((stint, index) => {
        const compound = compounds.find((option) => option === actual.stints?.[index + 1]?.compound.toUpperCase());
        return compound ? [{ lap: Number(stint.end_lap), compound }] : [];
      });
    }

    if (preset === "real") {
      return {
        startingCompound: actualCompound ?? startingCompound,
        pitStops: normalizePitStops(actualStops, totalLaps),
      };
    }
    if (preset === "gamble") {
      return {
        startingCompound: "MEDIUM" as Compound,
        pitStops: normalizePitStops([{ lap: Math.max(2, Math.floor(totalLaps * 0.52)), compound: "HARD" }], totalLaps),
      };
    }
    if (!actualStops.length) return null;
    const offset = preset === "undercut" ? -2 : 3;
    const stops = actualStops.map((stop) => ({ ...stop, lap: stop.lap + offset }));
    return {
      startingCompound: actualCompound ?? startingCompound,
      pitStops: normalizePitStops(stops, totalLaps),
    };
  };

  const isPresetActive = (preset: StrategyPreset) => {
    const plan = getPresetStrategy(preset);
    return Boolean(
      sessionMeta
      && plan
      && startingCompound === plan.startingCompound
      && orderedPitStops.length === plan.pitStops.length
      && orderedPitStops.every(
        (stop, index) => stop.lap === plan.pitStops[index]?.lap
          && stop.compound === plan.pitStops[index]?.compound,
      ),
    );
  };

  const applyPreset = (preset: StrategyPreset) => {
    const plan = getPresetStrategy(preset);
    if (!plan) return;
    invalidateSimulation();
    setError(null);
    setStartingCompound(plan.startingCompound);
    setPitStops(plan.pitStops);
    if (!violatesDryCompoundRule(plan)) {
      void handleSubmit(plan);
    }
  };

  const handleShareCall = async () => {
    const driverCode = availableDrivers.find((entry) => Number(entry.number) === selectedDriverNumber)?.code
      ?? availableDrivers.find((entry) => Number(entry.number) === stagedDriver)?.code;
    if (!stagedGrandPrix || !driverCode) {
      setError("Select a race and driver before sharing a call.");
      return;
    }

    const params = new URLSearchParams({
      year: String(stagedYear),
      gp: stagedGrandPrix,
      driver: driverCode,
      compound: startingCompound,
      stops: orderedPitStops.map((stop) => `${stop.lap}:${stop.compound}`).join(","),
    });
    const url = `${window.location.origin}/?${params.toString()}`;
    setError(null);
    try {
      try {
        if (navigator.clipboard?.writeText) {
          await navigator.clipboard.writeText(url);
        } else {
          throw new Error("Clipboard API is unavailable.");
        }
      } catch {
        const textarea = document.createElement("textarea");
        textarea.value = url;
        textarea.setAttribute("readonly", "");
        textarea.style.position = "fixed";
        textarea.style.left = "-9999px";
        document.body.appendChild(textarea);
        let copied = false;
        try {
          textarea.select();
          copied = document.execCommand("copy");
        } finally {
          textarea.remove();
        }
        if (!copied) throw new Error("Clipboard access and fallback copy both failed.");
      }

      if (shareToastTimeout.current !== null) {
        window.clearTimeout(shareToastTimeout.current);
      }
      setShareToast(true);
      shareToastTimeout.current = window.setTimeout(() => {
        setShareToast(false);
        shareToastTimeout.current = null;
      }, 2500);
    } catch (shareError) {
      setShareToast(false);
      setError(shareError instanceof Error ? `Unable to copy share link: ${shareError.message}` : "Unable to copy share link.");
    }
  };

  const statusBadge = useMemo(() => {
    return formatTrackStatusLabel(raceBriefingFlags);
  }, [raceBriefingFlags]);

  const division = result ? Number(result.delta_median ?? result.total_net_delta) : Number.NaN;
  const hasDivision = Number.isFinite(division);
  const isNeutralDelta = hasDivision && Math.abs(division) < 0.05;
  const isDeadHeat = hasDivision && Math.abs(division) <= 0.3;
  const displayedDivision = isNeutralDelta ? 0 : division;
  const outcomeTone = !hasDivision
    ? { badge: "border-slate-500/30 bg-slate-500/10 text-slate-200", text: "text-slate-200", border: "border-slate-500/30" }
    : isNeutralDelta
    ? { badge: "border-slate-500/30 bg-slate-500/10 text-slate-200", text: "text-slate-200", border: "border-slate-500/30" }
    : division > 0
    ? { badge: "border-red-500/30 bg-red-500/10 text-red-200", text: "text-red-500", border: "border-red-500/30" }
    : division < 0
      ? { badge: "border-emerald-400/30 bg-emerald-500/10 text-emerald-200", text: "text-emerald-400", border: "border-emerald-400/30" }
      : { badge: "border-slate-500/30 bg-slate-500/10 text-slate-200", text: "text-slate-200", border: "border-slate-500/30" };
  const targetDriverCode = result?.baseline_classification?.find(
    (entry) => Number(entry.driver_number) === Number(selectedDriverNumber)
  )?.code ?? "";
  const baselineClassificationWindow = expandFullGrid
    ? [...(result?.baseline_classification ?? [])].sort((a, b) => a.position - b.position)
    : getSliceWindow(result?.baseline_classification, targetDriverCode);
  const simulatedClassificationWindow = expandFullGrid
    ? [...(result?.simulated_classification ?? [])].sort((a, b) => a.position - b.position)
    : getSliceWindow(result?.simulated_classification, targetDriverCode);
  const actualTargetPosition = result?.baseline_classification?.find((entry) => entry.code === targetDriverCode)?.position;
  const simulatedTargetPosition = result?.simulated_classification?.find((entry) => entry.code === targetDriverCode)?.position;
  const renderClassificationRows = (entries: ClassificationEntry[], showPositionChange: boolean) => entries.map((entry) => {
    const isTargetDriver = entry.code === targetDriverCode;
    const positionChange = Number(entry.pos_change ?? 0);
    const changeClass = positionChange > 0
      ? "border border-emerald-500/40 bg-emerald-950/60 text-emerald-400"
      : positionChange < 0
        ? "border border-rose-500/40 bg-rose-950/60 text-rose-400"
        : "border border-zinc-600/40 bg-zinc-800/60 text-zinc-400";

    return (
      <div
        key={`${entry.driver_number}-${entry.position}`}
        className="flex min-w-0 items-center gap-2 rounded-md border px-2 py-2"
        style={isTargetDriver ? { borderColor: `${teamColor.border}99`, backgroundColor: teamColor.glow } : { borderColor: "#25252D", backgroundColor: "#101014" }}
      >
        <span className="w-7 shrink-0 font-mono text-[10px] text-slate-400">P{entry.position}</span>
        <span className="min-w-0 flex-1">
          <span className="font-mono text-[11px] font-bold text-white">{entry.code}</span>
          <span className="ml-2 block truncate text-[9px] text-slate-500">{entry.team}</span>
        </span>
        <span className="shrink-0 font-mono text-[9px] text-slate-400">{entry.gap}</span>
        {showPositionChange && isTargetDriver ? (
          <span className={`shrink-0 rounded-full border px-1.5 py-1 font-mono text-[9px] ${changeClass}`}>
            {positionChange > 0 ? `▲ +${positionChange}` : positionChange < 0 ? `▼ -${Math.abs(positionChange)}` : "─ 0"}
          </span>
        ) : null}
      </div>
    );
  });

  return (
    <div className="space-y-3 text-slate-100">
      <header className="sticky top-0 z-30 -mx-3 flex flex-wrap items-start gap-2 border-b border-white/[0.08] bg-[#0B0D11]/95 px-3 py-2 backdrop-blur-md sm:-mx-5 sm:px-5 lg:-mx-8 lg:px-8 min-[1024px]:flex-nowrap min-[1024px]:items-center min-[1024px]:gap-1">
        <div className="order-1 flex min-w-max items-center gap-1.5 font-mono text-[11px] font-black tracking-[0.14em] text-white min-[1024px]:order-1">
          <span className="h-5 w-1 rounded-full" style={{ backgroundColor: teamColor.primary }} />
          PITWALL <span style={{ color: teamColor.primary }}>AI</span>
        </div>
        <div className="order-3 flex min-w-0 basis-full flex-1 flex-wrap items-center gap-1 min-[1024px]:order-2 min-[1024px]:basis-auto min-[1024px]:flex-nowrap min-[1024px]:justify-center">
          <label className="sr-only" htmlFor="command-year">Year</label>
          <select id="command-year" value={stagedYear} disabled={isLoading} onChange={(e) => {
            autoLoadAttempt.current = "";
            invalidateSimulation(true);
            setAvailableGps([]);
            setAvailableDrivers([]);
            setSessionMeta(null);
            setStagedGrandPrixKey("");
            setStagedGrandPrix("");
            setStagedDriver(0);
            setSelectedDriverNumber(0);
            setStagedYear(Number(e.target.value));
          }} className="command-select w-[68px]">
            {availableYears.map((year) => <option key={year} value={year}>{year}</option>)}
          </select>
          <label className="sr-only" htmlFor="command-gp">Grand Prix</label>
          <select id="command-gp" value={stagedGrandPrixKey} disabled={isLoading || availableGps.length === 0} onChange={(e) => {
            const selected = availableGps.find((gp) => gp.key === e.target.value);
            if (!selected) return;
            autoLoadAttempt.current = "";
            setStagedGrandPrixKey(selected.key);
            setStagedGrandPrix(selected.value);
            invalidateSimulation(true);
            setAvailableDrivers([]);
            setStagedDriver(0);
            setSelectedDriverNumber(0);
            setSessionMeta(null);
            setPitStops([]);
          }} title={stagedGrandPrix} className="command-select w-[145px] min-w-[130px] flex-1 px-1.5 pr-7 min-[1024px]:min-w-[220px] min-[1024px]:flex-[1.15_1_0%]">
            {availableGps.map((gp) => <option key={gp.key} value={gp.key}>{gp.label}</option>)}
          </select>
          <label className="sr-only" htmlFor="command-driver">Driver</label>
          <select id="command-driver" value={availableDrivers.find((driver) => Number(driver.number) === stagedDriver)?.code ?? ""} disabled={isLoading || availableDrivers.length === 0} onChange={(e) => {
            const driver = driverSelectOptions.find((entry) => entry.code === e.target.value);
            if (driver) {
              autoLoadAttempt.current = "";
              invalidateSimulation(true);
              setStagedDriver(driver.driverNumber);
              setSelectedDriverNumber(driver.driverNumber);
            }
          }} title={driverSelectOptions.find((driver) => driver.driverNumber === stagedDriver)?.team} className="command-select w-[138px] min-w-[130px] flex-1 px-1.5 pr-7 min-[1024px]:min-w-[220px] min-[1024px]:flex-[1.3_1_0%]">
            {driverSelectOptions.map((driver) => (
              <option key={driver.code} value={driver.code}>
                {driver.isDnf ? "DNF" : driver.finishPosition != null ? `P${driver.finishPosition}` : "—"} · {driver.code} #{driver.number}{driver.team ? ` · ${driver.team}` : ""}
              </option>
            ))}
          </select>
          <button
            type="button"
            aria-label={sessionLoadError ? "Retry loading session" : "Reload selected session"}
            title={sessionLoadError ? "Retry loading session" : "Reload selected session"}
            onClick={() => {
              autoLoadAttempt.current = `${stagedYear}|${stagedGrandPrixKey}|${stagedDriver}`;
              void handleLoadSession();
            }}
            disabled={isLoading || !stagedGrandPrixIsReady || driverSelectOptions.length === 0 || !stagedDriver}
            className={`command-button inline-flex h-8 w-8 shrink-0 items-center justify-center p-0 ${sessionLoadError ? "border-amber-400/50 text-amber-200" : ""}`}
            style={{ borderColor: sessionLoadError ? undefined : `${teamColor.primary}66`, color: sessionLoadError ? undefined : teamColor.text }}
          >
            {isLoading ? <LoaderCircle className="h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
          </button>
        </div>
        <div className="order-2 ml-auto flex items-center gap-1 min-[1024px]:order-3 min-[1024px]:shrink-0">
          <button type="button" onClick={() => setShowModelInfo(true)} className="command-button px-1.5 min-[1280px]:px-2" aria-label="Model information" title="Model Info"><Info className="h-3.5 w-3.5" /><span className="hidden min-[1280px]:inline">Model Info</span></button>
          <button type="button" onClick={handleShareCall} className="command-button px-1.5 min-[1280px]:px-2" aria-label="Share call" title="Share Call"><Share2 className="h-3.5 w-3.5" /><span className="hidden min-[1280px]:inline">Share Call</span></button>
        </div>
      </header>

      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1 border-y border-white/[0.07] bg-[#10141b] px-3 py-2 font-mono text-[9px] uppercase tracking-[0.12em] text-slate-400 sm:text-[10px]">
        <span className="max-w-full break-words text-slate-200">{sessionMeta?.race_name ?? stagedGrandPrix ?? "No session loaded"}</span>
        <span>Air / Track <b className="text-slate-200">{sessionMeta?.weather_summary?.air_temp_c != null ? `${sessionMeta.weather_summary.air_temp_c.toFixed(0)}°` : "—"} / {sessionMeta?.weather_summary?.track_temp_c != null ? `${sessionMeta.weather_summary.track_temp_c.toFixed(0)}°C` : "—"}</b></span>
        <span>Humidity <b className="text-slate-200">{sessionMeta?.weather_summary?.humidity_pct != null ? `${sessionMeta.weather_summary.humidity_pct.toFixed(0)}%` : "—"}</b></span>
        <span>Laps / Distance <b className="text-slate-200 tabular-nums">{totalLaps || "—"} / {totalDistanceKm ? `${totalDistanceKm.toFixed(0)} km` : "—"}</b></span>
        <span className="inline-flex items-center gap-1">Base pit delta <MetricInfo label="Base Pit Delta" description="Estimated time lost during a standard green-flag pit stop." /><b className="text-slate-200 tabular-nums">~{greenFlagPitLossSeconds.toFixed(1)}s</b></span>
        <span className="flex min-w-0 basis-full flex-wrap gap-1 break-words md:basis-auto">Executed <b className="font-normal normal-case tracking-normal text-slate-200">{actualStrategySummary}</b></span>
        <span className="ml-auto flex max-w-full flex-wrap items-center justify-end gap-1.5">
          {(["SC", "VSC", "YELLOW"] as const).map((flag) => {
            const periods = raceBriefingFlags.filter((entry) => entry.type === flag);
            const lapSummary = periods.map((entry) => formatLapRange(entry.lap_start, entry.lap_end)).join(", ");
            const compactYellow = flag === "YELLOW" && periods.length > 3;
            const label = compactYellow
              ? `YELLOW (${periods.length})`
              : periods.length
                ? `${flag} ${lapSummary}`
                : flag;
            const title = periods.length
              ? `${flag === "YELLOW" ? "Yellow flag" : flag} laps: ${lapSummary}`
              : `No ${flag === "YELLOW" ? "yellow flag" : flag} periods recorded`;
            const activeColor = flag === "VSC"
              ? "border-sky-400/40 bg-sky-400/10 text-sky-200"
              : flag === "YELLOW"
                ? "border-yellow-400/40 bg-yellow-400/10 text-yellow-200"
                : "border-amber-400/40 bg-amber-400/10 text-amber-200";
            return (
              <span
                key={flag}
                title={title}
                aria-label={label}
                className={`rounded border px-1.5 py-0.5 ${periods.length ? activeColor : "border-white/10 text-slate-600"}`}
              >
                {label}
              </span>
            );
          })}
        </span>
      </div>
      {sessionLoadError ? <div role="alert" className="flex items-center justify-between gap-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-100"><span className="min-w-0 flex-1">{sessionLoadError}</span><button type="button" onClick={handleRetrySessionLoad} disabled={isLoading} className="rounded border border-amber-400/40 px-2 py-1 uppercase">Retry</button><button type="button" aria-label="Dismiss session error" onClick={() => setSessionLoadError(null)} className="rounded p-1 text-amber-100 hover:bg-amber-400/10"><X className="h-4 w-4" /></button></div> : null}
      {shareToast ? <div role="status" className="fixed right-4 top-16 z-50 rounded-lg border border-emerald-400/30 bg-[#131720] px-4 py-2 text-xs text-emerald-200 shadow-xl">LINK COPIED</div> : null}

      <div className="grid min-w-0 gap-3 xl:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)] xl:items-start">
        <aside className="hidden">
          <div className="grid gap-3">
            <label className="block font-mono text-xs font-medium uppercase tracking-[0.18em] text-neutral-400">
              Year
              <select value={stagedYear} disabled={isLoading} onChange={(e) => {
                autoLoadAttempt.current = "";
                invalidateSimulation(true);
                setAvailableGps([]);
                setAvailableDrivers([]);
                setSessionMeta(null);
                setStagedGrandPrixKey("");
                setStagedGrandPrix("");
                setStagedDriver(0);
                setSelectedDriverNumber(0);
                setStagedYear(Number(e.target.value));
              }} className="mt-2 w-full rounded-xl border border-[#22222C] bg-[#08080A] px-3 py-2.5 text-sm text-white outline-none transition focus:ring-0 disabled:cursor-wait disabled:opacity-60" style={{ borderColor: `${teamColor.border}88`, boxShadow: `0 0 0 1px ${teamColor.border}20` }}>
                {availableYears.filter((year) => Number.isFinite(year)).map((year) => <option key={year} value={year}>{year}</option>)}
              </select>
            </label>

            <label className="block font-mono text-xs font-medium uppercase tracking-[0.18em] text-neutral-400">
              Grand Prix
              <select value={stagedGrandPrixKey} disabled={isLoading || availableGps.length === 0} onChange={(e) => {
                const selected = availableGps.find((gp) => gp.key === e.target.value);
                if (!selected) return;
                autoLoadAttempt.current = "";
                setStagedGrandPrixKey(selected.key);
                setStagedGrandPrix(selected.value);
                invalidateSimulation(true);
                setAvailableDrivers([]);
                setStagedDriver(0);
                setSelectedDriverNumber(0);
                setSessionMeta(null);
                setPitStops([]);
              }} className="mt-2 w-full rounded-xl border border-[#22222C] bg-[#08080A] px-3 py-2.5 text-sm text-white outline-none transition focus:ring-0 disabled:cursor-wait disabled:opacity-60" style={{ borderColor: `${teamColor.border}88`, boxShadow: `0 0 0 1px ${teamColor.border}20` }}>
                {availableGps
                  .filter((gp) => Boolean(gp?.key?.trim() && String(gp?.label ?? "").trim() && String(gp?.value ?? "").trim()))
                  .map((gp) => <option key={gp.key} value={gp.key}>{gp.label}</option>)}
              </select>
            </label>

            <label className="block font-mono text-xs font-medium uppercase tracking-[0.18em] text-neutral-400">
              Driver benchmark
              <select
                value={availableDrivers.find((driver) => Number(driver.number) === stagedDriver)?.code ?? ""}
                disabled={isLoading || availableDrivers.length === 0}
                onChange={(e) => {
                  const driver = driverSelectOptions.find((entry) => entry.code === e.target.value);
                  if (driver) {
                    autoLoadAttempt.current = "";
                    invalidateSimulation(true);
                    setStagedDriver(driver.driverNumber);
                    setSelectedDriverNumber(driver.driverNumber);
                  }
                }}
                className="mt-2 w-full rounded-xl border border-[#22222C] bg-[#08080A] px-3 py-2.5 text-sm text-white outline-none transition focus:ring-0 disabled:cursor-wait disabled:opacity-60"
                style={{ borderColor: `${teamColor.border}88`, boxShadow: `0 0 0 1px ${teamColor.border}20` }}
              >
                {driverSelectOptions.map((driver) => (
                  <option key={driver.code} value={driver.code}>
                    {driver.isDnf ? "DNF" : driver.finishPosition != null ? `P${driver.finishPosition}` : "—"} · {driver.code} #{driver.number}{driver.team ? ` · ${driver.team}` : ""}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {sessionLoadError ? (
            <div role="alert" className="flex items-start justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-100">
              <span>{sessionLoadError}</span>
              <button
                type="button"
                onClick={handleRetrySessionLoad}
                disabled={isLoading}
                className="shrink-0 rounded-md border border-amber-400/40 px-2 py-1 text-xs font-semibold uppercase tracking-wide text-amber-100 hover:bg-amber-400/10 disabled:cursor-not-allowed disabled:opacity-50"
              >Retry</button>
            </div>
          ) : null}
          {loadingRaceMeta ? <div className="rounded-xl border border-[#00D26A]/30 bg-[#00D26A]/10 p-3 text-[10px] uppercase tracking-[0.24em] text-[#8FF5BE]">Downloading telemetry…</div> : null}

          <div className="rounded-[18px] border border-[#1F1F28] bg-[#08080A] p-3">
            <div className="flex items-center justify-between gap-3 border-b border-[#1F1F28] pb-2">
              <div className="text-[10px] uppercase tracking-[0.24em] text-slate-400">Track weather</div>
              <span className="font-mono text-[11px] text-slate-300">{sessionMeta?.circuit ?? "Circuit"}</span>
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px] text-slate-200">
              <div className="rounded-lg border border-[#1F1F28] bg-[#121217] px-2 py-2"><div className="text-[9px] uppercase tracking-[0.2em] text-slate-500">Air</div><div className="mt-1 text-white">{sessionMeta?.weather_summary?.air_temp_c != null ? `${sessionMeta.weather_summary.air_temp_c.toFixed(1)}°C` : "—"}</div></div>
              <div className="rounded-lg border border-[#1F1F28] bg-[#121217] px-2 py-2"><div className="text-[9px] uppercase tracking-[0.2em] text-slate-500">Track</div><div className="mt-1 text-white">{sessionMeta?.weather_summary?.track_temp_c != null ? `${sessionMeta.weather_summary.track_temp_c.toFixed(1)}°C` : "—"}</div></div>
              <div className="rounded-lg border border-[#1F1F28] bg-[#121217] px-2 py-2"><div className="text-[9px] uppercase tracking-[0.2em] text-slate-500">Humidity</div><div className="mt-1 text-white">{sessionMeta?.weather_summary?.humidity_pct != null ? `${sessionMeta.weather_summary.humidity_pct.toFixed(0)}%` : "—"}</div></div>
              <div className="rounded-lg border border-[#1F1F28] bg-[#121217] px-2 py-2"><div className="text-[9px] uppercase tracking-[0.2em] text-slate-500">Pit delta</div><div className="mt-1 text-[#00D26A]">~{greenFlagPitLossSeconds.toFixed(1)}s</div></div>
            </div>
            <div className="mt-3 rounded-lg border border-[#1F1F28] bg-[#121217] px-3 py-2 font-mono text-[9px] uppercase tracking-[0.14em] text-slate-300">
              Circuit {sessionMeta?.lap_length_km != null ? `${lapLengthKm.toFixed(2)} km` : "—"} <span className="text-slate-500">•</span> {sessionMeta?.total_laps ?? "—"} laps <span className="text-slate-500">•</span> {sessionMeta?.total_distance_km != null ? `${totalDistanceKm.toFixed(1)} km total distance` : "—"}
            </div>
          </div>

          <div className="rounded-[18px] border border-[#1F1F28] bg-[#08080A] p-3">
            <div className="mb-3 flex items-center justify-between gap-2 border-b border-[#1F1F28] pb-2">
              <div className="text-[10px] uppercase tracking-[0.24em] text-slate-400">Race context</div>
              <span className="font-mono text-[10px] text-[#00D26A]">{selectedTeamName}</span>
            </div>
            <div className="space-y-3 text-sm text-slate-200">
              <div className="rounded-xl border border-[#1F1F28] bg-[#121217] px-3 py-2">
                <div className="text-[9px] uppercase tracking-[0.22em] text-slate-500">Team call</div>
                <div className="mt-1 font-mono text-white">{selectedTeamName}</div>
              </div>
              <div className="rounded-xl border border-[#1F1F28] bg-[#121217] px-3 py-2">
                <div className="text-[9px] uppercase tracking-[0.22em] text-slate-500">Executed plan</div>
                <div className="mt-1 text-white">{actualStrategySummary}</div>
              </div>
              <div className="rounded-xl border border-[#1F1F28] bg-[#121217] px-3 py-2">
                <div className="text-[9px] uppercase tracking-[0.22em] text-slate-500">Pit stop</div>
                <div className="mt-1 font-mono text-white">{(selectedRaceSummary?.strategy?.pit_stops ?? []).map((stop) => `L${stop.lap} ${stop.compound}`).join(" • ") || "No stops recorded"}</div>
              </div>
              {selectedDriverIsDnf ? (
                <div role="alert" className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-amber-100">
                  <div className="text-[9px] font-semibold uppercase tracking-[0.2em] text-amber-300">Replay unavailable</div>
                  <div className="mt-1 text-[11px]">⚠ Driver retired on Lap {dnfLap}. Please select a classified driver to simulate strategy.</div>
                </div>
              ) : null}
              <div className={`rounded-xl border px-3 py-2 ${selectedRaceSummary?.pit_anomalies?.length ? "border-amber-500/35 bg-amber-500/10" : "border-emerald-500/25 bg-emerald-500/5"}`}>
                <div className={`text-[9px] uppercase tracking-[0.22em] ${selectedRaceSummary?.pit_anomalies?.length ? "text-amber-300" : "text-emerald-300"}`}>
                  {selectedRaceSummary?.pit_anomalies?.length ? "Incidents" : "Race condition"}
                </div>
                <div className={`mt-1 font-mono text-[10px] ${selectedRaceSummary?.pit_anomalies?.length ? "text-amber-100" : "text-emerald-100"}`}>
                  {selectedRaceSummary?.pit_anomalies?.length
                    ? `INCIDENTS: ${selectedRaceSummary.pit_anomalies.map((anomaly) => `${anomaly.lap ? `L${anomaly.lap} Pit Stop ` : ""}(${anomaly.label})`).join(" • ")}`
                    : "CLEAN RACE (No Pit Anomalies)"}
                </div>
              </div>
              <div className="rounded-xl border border-[#FFD000]/35 bg-[#2A2A17] px-3 py-2">
                <div className="text-[9px] uppercase tracking-[0.22em] text-[#FFD000]">FIA flag</div>
                <div className="mt-1 font-mono text-[#FFD000]">{statusBadge}</div>
              </div>
              {hardSetWarning ? (
                <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-amber-100">
                  <div className="text-[9px] uppercase tracking-[0.22em] text-amber-300">Compliance</div>
                  <div className="mt-1 text-[11px]">⚠ {hardSetWarning}</div>
                </div>
              ) : null}
            </div>
          </div>
        </aside>

        <main className="flex min-w-0 flex-col gap-3 overflow-hidden rounded-xl border border-white/[0.08] bg-[#131720] p-3 sm:p-4 xl:sticky xl:top-[116px] xl:col-start-1 xl:row-start-1 xl:max-h-[calc(100vh-132px)]">
          <div className="min-w-0 space-y-3 pitwall-scrollbar xl:min-h-0 xl:flex-1 xl:overflow-y-auto xl:pr-1">
          <section aria-label="Famous strategy what-if presets" className="rounded-xl border border-sky-400/20 bg-sky-400/[0.04] p-2.5">
            <div className="mb-2 font-mono text-[9px] font-semibold uppercase tracking-[0.18em] text-sky-200">Try a famous what-if</div>
            <div className="flex gap-2 overflow-x-auto pb-1">
              {famousWhatIfs.map((scenario) => (
                <button
                  key={scenario.label}
                  type="button"
                  title={`Load ${scenario.year} ${scenario.grandPrix}, select ${scenario.driver}, apply this alternate plan, and simulate`}
                  disabled={isLoading}
                  onClick={() => applyFamousWhatIf(scenario)}
                  className="shrink-0 rounded-full border border-white/10 bg-[#121923] px-3 py-2 font-mono text-[9px] uppercase tracking-[0.08em] text-slate-300 transition hover:border-sky-300/50 hover:bg-sky-400/10 hover:text-white disabled:cursor-wait disabled:opacity-50"
                >
                  {scenario.label}
                </button>
              ))}
            </div>
          </section>
          <div className="rounded-[18px] border border-[#1F1F28] bg-[#08080A] p-3">
            <div className="mb-3 flex items-center justify-between gap-3">
              <div><div className="text-[10px] uppercase tracking-[0.2em] text-slate-500">Strategy builder</div><div className="mt-1 font-mono text-sm font-bold text-white">{selectedDriver?.driver_name ?? "Select a driver"} <span className="text-slate-500">· {selectedTeamName}</span></div></div>
              <div className="font-mono text-[10px] text-slate-300 tabular-nums">{totalLaps} laps</div>
            </div>
            <div className="mb-4 flex flex-wrap gap-1.5">
              {([
                ["real", "Reset to Real"],
                ["undercut", "Undercut (-2L)"],
                ["overcut", "Overcut (+3L)"],
                ["gamble", "1-Stop Gamble"],
              ] as const).map(([preset, label]) => {
                const active = isPresetActive(preset);
                const canApply = getPresetStrategy(preset) !== null;
                const tooltip = preset === "real"
                  ? "Restores the driver's executed strategy."
                  : preset === "undercut"
                    ? "Shifts executed pit stops 2 laps earlier from the real plan; repeated clicks do not stack."
                    : preset === "overcut"
                      ? "Shifts executed pit stops 3 laps later from the real plan; repeated clicks do not stack."
                      : "Replaces the executed plan with a one-stop MEDIUM-to-HARD strategy at 52% of race distance.";
                return (
                  <button
                    key={preset}
                    type="button"
                    aria-pressed={active}
                    title={tooltip}
                    onClick={() => applyPreset(preset)}
                    disabled={!sessionMeta || !canApply}
                    className={`rounded-full border px-2.5 py-1.5 font-mono text-[9px] uppercase tracking-wide transition disabled:opacity-40 ${active ? "border-emerald-400/50 bg-emerald-400/10 text-emerald-200" : "border-white/[0.1] bg-[#1A202C] text-slate-300 hover:border-white/25 hover:text-white"}`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
            <div className="mb-4">
              <div className="mb-2 flex items-center justify-between gap-2">
                <div className="text-[10px] font-semibold uppercase tracking-[0.22em] text-slate-400">Grid starting tyre</div>
                <div className="font-mono text-[9px] uppercase tracking-[0.14em] text-slate-400">
                  Life window: {selectedCompoundLife
                    ? `${selectedCompoundLife.minLaps}-${selectedCompoundLife.maxLaps} L`
                    : "—"}
                </div>
              </div>
              <div className="grid grid-cols-3 gap-2">
                {compounds.filter((compound) => showWetCompounds || isWetSession || !["INTERMEDIATE", "WET"].includes(compound)).map((compound) => {
                  const life = compoundLives[compound];
                  const selected = startingCompound === compound;
                  return (
                    <button
                      key={compound}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => { setStartingCompound(compound); invalidateSimulation(); setError(null); }}
                      className={`flex min-h-9 items-center justify-between gap-2 rounded-lg border px-2 py-2 text-left font-mono text-[9px] uppercase text-white transition ${selected ? "bg-white/10" : "bg-[#121217] hover:bg-white/5"}`}
                      style={{ borderColor: selected ? COMPOUND_RING_COLORS[compound] : "#292933" }}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <span className="h-3 w-3 shrink-0 rounded-full border-2" style={{ borderColor: COMPOUND_RING_COLORS[compound] }} />
                        <span className="font-semibold">{compound}</span>
                      </span>
                      <span className="hidden whitespace-nowrap text-[8px] text-slate-500 xl:inline">{life ? `${life.minLaps}-${life.maxLaps}L` : ""}</span>
                    </button>
                  );
                })}
              </div>
              {!isWetSession ? <button type="button" aria-expanded={showWetCompounds} onClick={() => setShowWetCompounds((shown) => !shown)} className="mt-2 text-[9px] font-mono uppercase tracking-[0.12em] text-slate-500 hover:text-slate-200">{showWetCompounds ? "− Hide wet tyres" : "+ Wet tyres"}</button> : null}
            </div>

            <div className="relative flex h-10 overflow-hidden rounded-lg border border-[#1F1F28] bg-[#0a0a0c]">
              {stintTimeline.map((segment, index) => {
                return (
                <div
                  key={`${segment.label}-${segment.start}-${index}`}
                  title={`${segment.label}: laps ${segment.start}-${segment.end}`}
                  className={`relative flex min-w-0 items-center justify-between gap-1 px-2 text-[9px] font-semibold uppercase text-[#08080A] ${index < stintTimeline.length - 1 ? "border-r-2 border-[#08080A]" : ""}`}
                  style={{
                    flex: `${segment.laps} 1 0%`,
                    backgroundColor: COMPOUND_RING_COLORS[segment.label],
                  }}
                >
                  <span className="truncate">{segment.label}</span>
                  {segment.laps >= 5 ? <span className="shrink-0 font-mono">L{segment.start}-{segment.end}</span> : null}
                </div>
                );
              })}
            </div>
            <div className="relative mt-1 h-2 overflow-hidden rounded-sm border border-white/10 bg-slate-950" aria-label="Track status ribbon">
              {raceBriefingFlags
                .filter((flag) => totalLaps > 0 && flag.lap_start <= totalLaps && flag.type !== "RED")
                .map((flag) => {
                  const greenFlagLoss = greenFlagPitLossSeconds;
                  const lossMultiplier = flag.type === "SC"
                    ? 0.52
                    : flag.type === "VSC"
                      ? 0.62
                      : 1;
                  const pitLossEstimate = greenFlagLoss * lossMultiplier;
                  const flagName = flag.type === "SC"
                    ? "Safety Car"
                    : flag.type === "VSC"
                      ? "Virtual Safety Car"
                      : "Yellow Flag";
                  const period = formatLapRange(flag.lap_start, flag.lap_end);
                  const colorClass = flag.type === "SC"
                    ? "bg-amber-400"
                    : flag.type === "VSC"
                      ? "bg-sky-400"
                      : "bg-yellow-300";
                  return (
                    <span
                      key={`track-ribbon-${flag.type}-${flag.lap_start}-${flag.lap_end}`}
                      title={`${flagName} · ${period} · Pit-loss estimate: ${pitLossEstimate.toFixed(1)}s (green flag: ${greenFlagLoss.toFixed(1)}s)`}
                      aria-label={`${flagName}, ${period}, estimated pit loss ${pitLossEstimate.toFixed(1)} seconds`}
                      className={`absolute inset-y-0 border-r border-slate-950 ${colorClass}`}
                      style={{
                        left: `${((flag.lap_start - 1) / totalLaps) * 100}%`,
                        width: `${((Math.min(flag.lap_end, totalLaps) - flag.lap_start + 1) / totalLaps) * 100}%`,
                      }}
                    />
                  );
                })}
            </div>
            <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[8px] text-slate-500">
              <span className="shrink-0">L1</span>
              <div className="flex flex-wrap items-center justify-center gap-x-2 font-mono text-[8px] uppercase tracking-[0.08em] text-slate-400" aria-label="Track status legend">
                <span className="inline-flex items-center gap-1"><i className="h-1.5 w-2.5 rounded-sm bg-amber-400" />SC</span>
                <span className="inline-flex items-center gap-1"><i className="h-1.5 w-2.5 rounded-sm bg-sky-400" />VSC</span>
                <span className="inline-flex items-center gap-1"><i className="h-1.5 w-2.5 rounded-sm bg-yellow-300" />YELLOW</span>
              </div>
              <span className="shrink-0">L{totalLaps || "—"}</span>
            </div>
            <div className={`mt-3 grid gap-2 ${stintTimeline.length >= 3 ? "md:grid-cols-3" : "md:grid-cols-2"}`}>
              {stintTimeline.map((segment, index) => {
                const life = compoundLives[segment.label];
                const lapsOverUsefulLife = life ? Math.max(0, segment.laps - life.maxUsefulLife) : 0;
                const pastCliff = lapsOverUsefulLife > 0;
                return (
                  <div
                    key={`stint-life-${segment.start}-${index}`}
                    className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[9px] font-mono uppercase ${pastCliff ? lapsOverUsefulLife >= 4 ? "border-rose-500/60 bg-rose-500/[0.08]" : "border-amber-500/60 bg-amber-500/[0.06]" : "border-[#1F1F28] bg-[#121217]"}`}
                  >
                    <span className="text-slate-300">Stint {index + 1} · {segment.label} · {segment.laps} laps ({(segment.laps * lapLengthKm).toFixed(1)} km)</span>
                    {pastCliff ? (
                      <span className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-1 ${lapsOverUsefulLife >= 4 ? "border-rose-400/40 bg-rose-400/10 text-rose-200" : "border-amber-500/30 bg-amber-500/10 text-amber-200"}`}>
                        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                        TYRE CLIFF (+{lapsOverUsefulLife}L OVER)
                      </span>
                    ) : life ? (
                      <span className="text-slate-500">Useful life to {life.maxUsefulLife} laps</span>
                    ) : (
                      <span className="text-slate-500">Useful life unavailable</span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="rounded-[18px] border border-[#1F1F28] bg-[#08080A] p-3">
            <div className="mb-3 flex items-center justify-between">
              <div className="text-[10px] uppercase tracking-[0.26em] text-slate-400">Pit stop config</div>
              <button type="button" onClick={addPitStop} disabled={orderedPitStops.length >= Math.max(0, Math.floor((Math.floor(totalLaps) - 4) / 2) + 1)} className="rounded-full border px-2 py-1 text-[9px] uppercase tracking-[0.18em] transition disabled:cursor-not-allowed disabled:opacity-40" style={{ borderColor: `${teamColor.primary}55`, backgroundColor: teamColor.glow, color: teamColor.text }}>+ Stop</button>
            </div>

            <div className="space-y-3">
              {orderedPitStops.map((stop, index) => {
                const stint = stintTimeline[index];
                const appliedStop = result?.pit_loss_applied?.find((entry) => entry.lap === stop.lap);
                const rawStatus = String(sessionMeta?.track_status_by_lap?.[stop.lap - 1] ?? "").toUpperCase();
                const pitStatus = appliedStop?.track_status ?? (rawStatus.includes("RED") ? "RED_FLAG" : rawStatus.includes("VSC") ? "VSC" : rawStatus.includes("SC") || rawStatus.includes("SAFETY_CAR") ? "SC" : "GREEN");
                const pitLossMultiplier = pitStatus === "RED_FLAG" ? 0 : pitStatus === "SC" ? 0.52 : pitStatus === "VSC" ? 0.62 : 1;
                const pitLossBadgeSeconds = appliedStop?.pit_loss_seconds ?? greenFlagPitLossSeconds * pitLossMultiplier;
                const minLap = index === 0 ? 2 : orderedPitStops[index - 1].lap + 2;
                const maxLap = index === orderedPitStops.length - 1 ? Math.floor(totalLaps) - 2 : orderedPitStops[index + 1].lap - 2;
                return (
                  <div key={`stop-${index}`} className="min-w-0 rounded-xl border border-[#1F1F28] bg-[#121217] p-3">
                    <div className="flex min-w-0 items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-2">
                        <span className="whitespace-nowrap font-mono text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-300">
                          Stop {index + 1}
                        </span>
                        <span className={`shrink-0 whitespace-nowrap rounded-full border px-2 py-1 font-mono text-[8px] uppercase tracking-[0.04em] ${pitStatus === "GREEN" ? "border-white/10 bg-white/5 text-slate-400" : "border-amber-400/30 bg-amber-400/10 text-amber-200"}`}>
                        {pitStatus} · {pitLossBadgeSeconds.toFixed(1)}s
                        </span>
                      </div>
                      <button
                        type="button"
                        aria-label={`Remove stop ${index + 1}`}
                        title="Remove pit stop"
                        disabled={!canRemovePitStop(index)}
                        onClick={() => removePitStop(index)}
                        className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-red-500/30 bg-red-500/5 text-red-300 transition hover:bg-red-500/15 disabled:cursor-not-allowed disabled:border-slate-700 disabled:bg-transparent disabled:text-slate-600"
                      >
                        <Trash2 className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </div>
                    <div className="mt-2.5 flex min-w-0 flex-col gap-2 sm:flex-row sm:items-center">
                      <div className="flex shrink-0 items-center gap-1 font-mono text-[10px] uppercase tracking-[0.08em] text-slate-300">
                        <span>Lap</span>
                        <button type="button" aria-label={`Move stop ${index + 1} earlier`} disabled={stop.lap <= minLap} onClick={() => updatePitStop(index, "lap", stop.lap - 1)} className="h-7 w-7 rounded-md border border-[#292933] bg-[#08080A] text-base text-white disabled:opacity-35">-</button>
                        <span className="min-w-7 text-center font-semibold tabular-nums text-white">{stop.lap}</span>
                        <button type="button" aria-label={`Move stop ${index + 1} later`} disabled={stop.lap >= maxLap} onClick={() => updatePitStop(index, "lap", stop.lap + 1)} className="h-7 w-7 rounded-md border border-[#292933] bg-[#08080A] text-base text-white disabled:opacity-35">+</button>
                      </div>
                      <label className="flex min-w-0 flex-1 items-center gap-2">
                        <span className="h-2.5 w-2.5 shrink-0 rounded-full border border-black/20" style={{ backgroundColor: compoundLives[stop.compound]?.color ?? "#64748b" }} />
                        <select aria-label={`Tyre fitted at stop ${index + 1}`} value={compounds.includes(stop.compound) ? stop.compound : "MEDIUM"} onChange={(e) => {
                          const compound = compounds.find((option) => option === e.target.value);
                          if (compound) updatePitStop(index, "compound", compound);
                        }} className="w-full min-w-0 flex-1 rounded-md border border-[#292933] bg-[#08080A] px-2 py-2 pr-8 font-mono text-[10px] uppercase text-white outline-none focus:border-[#00D26A]">
                          {compoundOptions
                            .filter((compound): compound is string => Boolean(compound && typeof compound === "string" && compound.trim().length > 0))
                            .map((compound) => {
                              const life = compoundLives[compound as Compound];
                              return <option key={compound} value={compound}>{compound} · {life ? `${life.minLaps}-${life.maxLaps}L` : "life unavailable"}</option>;
                            })}
                        </select>
                      </label>
                    </div>
                    {stint ? <div className="mt-2 truncate text-[11px] uppercase tracking-[0.1em] text-slate-400">{stint.label} · {stint.laps} LAPS BEFORE BOX</div> : null}
                  </div>
                );
              })}
            </div>
          </div>

          </div>
          {selectedDriverIsDnf ? (
            <div role="status" className="shrink-0 rounded-lg border border-amber-400/35 bg-amber-400/[0.08] px-3 py-2 font-mono text-[10px] text-amber-200">
              DNF · Retired on Lap {dnfLap}. Strategy replay is unavailable for this driver.
            </div>
          ) : null}
          {dryCompoundRuleWarning ? (
            <div role="status" className="shrink-0 rounded-lg border border-amber-400/40 bg-amber-400/10 px-3 py-2 font-mono text-[10px] leading-5 text-amber-200">
              FIA Rule: Dry races require at least 2 different slick compounds — switch a compound to simulate.
            </div>
          ) : null}
          <button type="button" onClick={() => void handleSubmit()} disabled={loading || replayUnavailable || dryCompoundRuleWarning} className="flex w-full shrink-0 items-center justify-center gap-2 rounded-lg border px-4 py-3 text-[10px] font-bold uppercase tracking-[0.2em] text-white shadow-lg transition disabled:cursor-not-allowed disabled:border-slate-600 disabled:text-slate-400 disabled:opacity-60" style={{ backgroundColor: dryCompoundRuleWarning ? "#334155" : teamColor.primary, borderColor: dryCompoundRuleWarning ? "#475569" : `${teamColor.primary}99` }}>
            {loading ? <><LoaderCircle className="h-4 w-4 animate-spin" aria-hidden="true" /> Simulating...</> : selectedDriverIsDnf ? "Driver Retired - Replay Unavailable" : replayUnavailable ? "Benchmark Unavailable" : "Simulate Race Strategy"}
          </button>
        </main>

        <aside className="pitwall-scrollbar flex min-w-0 flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#131720] p-3 sm:p-4 xl:sticky xl:top-[116px] xl:col-start-2 xl:row-start-1 xl:max-h-[calc(100vh-132px)] xl:overflow-y-auto">
          {strategyChangedSinceSimulation ? (
            <div role="status" className="order-0 rounded-lg border border-amber-400/30 bg-amber-400/[0.08] px-3 py-2 font-mono text-[10px] text-amber-200">
              Strategy changed — click Simulate Race Strategy to update results.
            </div>
          ) : null}
          <div className={`order-1 rounded-[18px] border border-white/[0.08] bg-[#0B0D11] p-4 transition-opacity ${strategyChangedSinceSimulation ? "opacity-60" : ""}`} style={{ borderLeft: `3px solid ${teamColor.primary}`, boxShadow: `inset 0 1px 0 ${teamColor.glow}` }}>
            <div className="mb-3 flex items-center justify-between gap-3">
              <div className="text-[10px] uppercase tracking-[0.26em] text-slate-400">Outcome</div>
              <div className={`rounded-full border px-2 py-1 text-[9px] uppercase tracking-[0.22em] ${isDeadHeat ? "border-slate-500/30 bg-slate-500/10 text-slate-200" : outcomeTone.badge}`}>
                {!hasDivision
                  ? "Awaiting simulation"
                  : isDeadHeat
                    ? `Dead heat · ${result?.prob_faster?.toFixed(0) ?? 0}%`
                  : result?.is_exact_benchmark
                    ? "Exact benchmark"
                  : result?.prob_faster !== undefined
                    ? `${result.prob_faster.toFixed(0)}% Chance faster`
                    : division < 0
                      ? "Faster"
                      : division > 0
                        ? "Slower"
                        : "On target"}
                {result?.prob_faster !== undefined ? <MetricInfo label="Monte Carlo / Chance Faster" description="Chance Faster estimates how often simulated race outcomes beat the historical result." /> : null}
              </div>
            </div>
            <div className="font-mono text-[15px] uppercase tracking-[0.22em] text-slate-400">Delta</div>
            <div className="mt-2 flex flex-wrap items-baseline gap-x-2 gap-y-1">
              <span className={`font-mono text-5xl font-black leading-none tabular-nums ${isNeutralDelta ? outcomeTone.text : division < 0 ? "text-emerald-300" : division > 0 ? "text-rose-400" : outcomeTone.text}`}>
                {hasDivision ? `${displayedDivision > 0 ? "+" : ""}${displayedDivision.toFixed(1)}s` : loading ? "..." : "--"}
              </span>
              {hasDivision && result?.confidence_band !== undefined ? (
                <span className="font-mono text-xs text-slate-400">
                  (±{result.confidence_band.toFixed(1)}s)
                </span>
              ) : null}
            </div>
            {hasDivision && result?.total_net_delta !== undefined ? (
              <div className="mt-1 font-mono text-[9px] uppercase tracking-[0.12em] text-slate-500">
                <span className="inline-flex items-center gap-1">
                  Deterministic baseline
                  <MetricInfo label="Deterministic Baseline" description="One fixed run anchors classification and may differ slightly from the Monte Carlo median." />
                  {result.total_net_delta > 0 ? "+" : ""}{result.total_net_delta.toFixed(1)}s
                </span>
              </div>
            ) : null}
            {result && actualTargetPosition != null && simulatedTargetPosition != null ? (
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <span className="font-mono text-2xl font-bold text-white tabular-nums">P{actualTargetPosition} <span className="text-slate-600">→</span> P{simulatedTargetPosition}</span>
                <span className={`rounded-full border px-2 py-1 font-mono text-[10px] font-bold tabular-nums ${simulatedTargetPosition < actualTargetPosition ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-200" : simulatedTargetPosition > actualTargetPosition ? "border-rose-400/30 bg-rose-400/10 text-rose-200" : "border-white/10 bg-white/5 text-slate-300"}`}>
                  {simulatedTargetPosition < actualTargetPosition ? `▲ +${actualTargetPosition - simulatedTargetPosition}` : simulatedTargetPosition > actualTargetPosition ? `▼ -${simulatedTargetPosition - actualTargetPosition}` : "— 0"}
                </span>
              </div>
            ) : null}
            <div className="mt-4 grid grid-cols-2 gap-3 text-[10px] uppercase tracking-[0.2em] text-slate-400">
              <div className="rounded-xl border border-[#22222C] bg-[#121217] p-2"><div>Driver</div><div className="mt-1 font-mono text-sm text-white">{selectedDriver ? `#${selectedDriver.driver_number}` : "—"}</div></div>
              <div className="rounded-xl border border-[#22222C] bg-[#121217] p-2"><div>Team</div><div className="mt-1 break-words font-mono text-sm text-white">{selectedTeamName}</div></div>
            </div>
            {result?.position_distribution ? (
              <div className="mt-4" aria-label="Finishing position probabilities">
                <div className="mb-1.5 flex items-center justify-between font-mono text-[8px] uppercase tracking-[0.15em] text-slate-500"><span>Position distribution</span><span>Monte Carlo</span></div>
                <div className="flex h-2.5 overflow-hidden rounded-full bg-[#252b35]">
                  {getPositionProbabilityBars(result.position_distribution).map(({ label, percent }, index) => (
                    <span key={label} title={`${label} ${percent}%`} className="h-full border-r border-[#0B0D11]" style={{ width: `${percent}%`, backgroundColor: index === 0 ? teamColor.primary : index === 1 ? "#64748b" : "#374151" }} />
                  ))}
                </div>
                <div className="mt-1 flex flex-wrap gap-x-3 font-mono text-[9px] text-slate-300">{getPositionProbabilityBars(result.position_distribution).map(({ label, percent }) => <span key={label}>{label} {percent}%</span>)}</div>
              </div>
            ) : null}
          </div>

          {result ? (
            <div className={`order-4 rounded-[18px] border border-white/[0.08] bg-[#0B0D11] p-3 transition-opacity ${strategyChangedSinceSimulation ? "opacity-60" : ""}`}>
              <div className="mb-2 text-[10px] uppercase tracking-[0.2em] text-slate-400">Traffic & pit loss</div>
              <div className="grid grid-cols-2 gap-2 font-mono text-[9px] uppercase tracking-[0.1em] sm:grid-cols-4">
                <div className="rounded-lg border border-white/[0.07] bg-[#131720] p-2 text-slate-400">Traffic laps <b className="mt-1 block text-sm text-white tabular-nums">{result.laps_in_traffic ?? 0}</b></div>
                <div className="rounded-lg border border-white/[0.07] bg-[#131720] p-2 text-slate-400">Passes <b className="mt-1 block text-sm text-emerald-300 tabular-nums">{result.overtakes_completed ?? 0}</b></div>
                <div className="rounded-lg border border-white/[0.07] bg-[#131720] p-2 text-slate-400">Blocked <b className="mt-1 block text-sm text-amber-300 tabular-nums">{result.overtakes_blocked ?? 0}</b></div>
                <div className="rounded-lg border border-white/[0.07] bg-[#131720] p-2 text-slate-400">Rejoin cars <b className="mt-1 block text-sm text-white tabular-nums">{result.pit_rejoin_traffic_cars ?? 0}</b></div>
              </div>
              <div className="mt-2 flex flex-wrap justify-between gap-2 font-mono text-[9px] uppercase text-slate-500">
                <span className="inline-flex items-center gap-1">
                  Dirty-air loss
                  <MetricInfo label="Dirty-Air Loss" description="Estimated time lost following another car closely through turbulent air." />
                  <b className="text-slate-200 tabular-nums">{(result.dirty_air_loss_seconds ?? 0).toFixed(1)}s</b>
                </span>
                <span>Pit loss by status {result.pit_loss_applied?.map((stop) => `${stop.track_status} ${stop.pit_loss_seconds.toFixed(1)}s`).join(" · ") || "—"}</span>
              </div>
              {blockedBySummary.length ? (
                <div className="mt-2 border-t border-white/[0.06] pt-2 font-mono text-[9px] uppercase tracking-[0.08em] text-slate-500">
                  <span className="text-slate-400">Blocking rivals</span>
                  <span className="ml-2 normal-case tracking-normal text-slate-200">{blockedBySummary.join(" · ")}</span>
                </div>
              ) : null}
            </div>
          ) : null}

          {baselineClassificationWindow.length > 0 && simulatedClassificationWindow.length > 0 ? (
            <div className={`order-3 rounded-[18px] border border-white/[0.08] bg-[#0B0D11] p-3 transition-opacity ${strategyChangedSinceSimulation ? "opacity-60" : ""}`}>
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <div className="text-[10px] uppercase tracking-[0.26em] text-slate-400">Classification impact</div>
                  <p className="mt-1 font-mono text-[9px] text-slate-500">Grid order uses the deterministic baseline; Monte Carlo median may differ by 0.1s.</p>
                </div>
                <button type="button" onClick={() => setExpandFullGrid((expanded) => !expanded)} className="font-mono text-[9px] uppercase tracking-[0.12em] text-slate-400 hover:text-white">{expandFullGrid ? "Collapse grid" : "Expand full grid"}</button>
              </div>
              <div className="grid gap-4 md:grid-cols-2">
                <section aria-label="Actual result" className="min-w-0">
                  <h3 className="mb-2 font-mono text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-300">Actual result</h3>
                  <div className="space-y-1.5">{renderClassificationRows(baselineClassificationWindow, false)}</div>
                </section>
                <section aria-label="Simulated strategy" className="min-w-0">
                  <h3 className="mb-2 font-mono text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-300">Simulated strategy</h3>
                  <div className="space-y-1.5">{renderClassificationRows(simulatedClassificationWindow, true)}</div>
                </section>
              </div>
            </div>
          ) : null}

          {result?.lap_series?.length && simulatedStrategy ? <div className={`order-2 transition-opacity ${strategyChangedSinceSimulation ? "opacity-60" : ""}`}><StrategyTelemetryChart result={result} accent={teamColor.primary} strategy={simulatedStrategy} /></div> : null}

          {radioMessage ? (
            <div className="order-6 rounded-[18px] border border-white/[0.08] bg-[#0B0D11] p-3" style={{ borderLeft: `4px solid ${teamColor.primary}`, boxShadow: `inset 0 1px 0 ${teamColor.glow}` }}>
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2 text-[10px] uppercase tracking-[0.2em] text-slate-300"><Radio className="h-4 w-4" style={{ color: teamColor.primary }} /> Pitwall radio</div>
                <div className="flex items-center gap-3"><AudioLines className="h-4 w-4 text-slate-500" /><div className="rounded-full border px-2 py-1 text-[9px] uppercase tracking-[0.16em]" style={{ borderColor: `${teamColor.primary}55`, color: teamColor.text }}>{selectedDriver?.driver_name} · #{selectedDriver?.driver_number}</div></div>
              </div>
              <div className="rounded-xl border border-white/[0.07] bg-[#131720] p-3 text-sm leading-6 text-slate-100 italic">“{radioMessage}”</div>
            </div>
          ) : null}

          {error ? (
            <div role="alert" className="fixed bottom-16 right-4 z-[100] flex max-w-[calc(100vw-2rem)] items-start gap-3 rounded-xl border border-red-500/40 bg-[#1b0b0e] p-4 text-sm text-red-100 shadow-xl sm:max-w-md md:bottom-4">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-300" aria-hidden="true" />
              <span className="min-w-0 flex-1 break-words">{error}</span>
              <button type="button" aria-label="Dismiss error" onClick={() => setError(null)} className="rounded p-1 text-red-200 hover:bg-red-500/15">
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          ) : null}
        </aside>
      </div>
      <footer className="pb-3 text-center font-mono text-[9px] tracking-wide text-slate-600">Unofficial fan-built strategy simulator. Not affiliated with Formula 1 or any F1 team.</footer>
      <div className={`fixed inset-x-0 bottom-0 z-40 flex items-center justify-between gap-3 border-t border-white/[0.1] bg-[#0B0D11]/95 px-3 py-2 backdrop-blur-md transition-opacity md:hidden ${strategyChangedSinceSimulation ? "opacity-60" : ""}`}>
        <div className="min-w-0">
          <div className="font-mono text-[8px] uppercase tracking-[0.12em] text-slate-500">Latest delta · Predicted</div>
          <div className="font-mono text-sm font-bold tabular-nums">
            <span className={isNeutralDelta ? "text-slate-300" : division > 0 ? "text-rose-300" : "text-emerald-300"}>{hasDivision ? `${displayedDivision > 0 ? "+" : ""}${displayedDivision.toFixed(1)}s` : "—"}</span>
            <span className="ml-2 text-slate-400">{simulatedTargetPosition ? `P${simulatedTargetPosition}` : "P—"}</span>
          </div>
        </div>
        <button type="button" onClick={() => void handleSubmit()} disabled={loading || replayUnavailable || dryCompoundRuleWarning} className="rounded-md px-4 py-2 font-mono text-[9px] font-bold uppercase tracking-[0.1em] text-white disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400 disabled:opacity-60" style={{ backgroundColor: dryCompoundRuleWarning ? "#334155" : teamColor.primary }}>Simulate</button>
      </div>
      {showModelInfo ? (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setShowModelInfo(false); }}>
          <section role="dialog" aria-modal="true" aria-labelledby="model-info-title" className="w-full max-w-lg rounded-xl border border-white/[0.12] bg-[#131720] p-5 shadow-2xl">
            <div className="flex items-start justify-between gap-4">
              <div><p className="font-mono text-[9px] uppercase tracking-[0.18em] text-slate-500">Engine notes</p><h2 id="model-info-title" className="mt-1 text-lg font-bold text-white">Model information</h2></div>
              <button type="button" aria-label="Close model information" onClick={() => setShowModelInfo(false)} className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-white"><X className="h-4 w-4" /></button>
            </div>
            <ul className="mt-4 space-y-3 text-sm leading-6 text-slate-300">
              <li><b className="text-white">Residual anchoring</b> keeps strategy estimates tied to the observed race benchmark.</li>
              <li><b className="text-white">Huber session calibration</b> calibrates the physics model to session telemetry.</li>
              <li><b className="text-white">Traffic model</b> accounts for 19-car traffic, DRS, and passing constraints.</li>
              <li><b className="text-white">Uncertainty</b> is estimated with 250 Monte Carlo runs.</li>
              <li>Rival cars follow their historical race strategies; the selected driver’s strategy is the variable being simulated.</li>
            </ul>
            <div className="mt-5 border-t border-white/[0.08] pt-4">
              <p className="font-mono text-[9px] uppercase tracking-[0.18em] text-slate-500">Verified backtest snapshot</p>
              <dl className="mt-3 grid grid-cols-1 gap-2 text-sm sm:grid-cols-3">
                <div className="rounded-lg border border-white/[0.07] bg-[#0B0D11] p-3">
                  <dt className="text-xs text-slate-500">Zero-Delta</dt>
                  <dd className="mt-1 font-mono font-bold tabular-nums text-white">0.00s</dd>
                  <dd className="text-[10px] text-slate-500">53/53 finishers</dd>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-[#0B0D11] p-3">
                  <dt className="text-xs text-slate-500">Guardrails</dt>
                  <dd className="mt-1 font-mono font-bold tabular-nums text-white">9/9</dd>
                  <dd className="text-[10px] text-slate-500">passed</dd>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-[#0B0D11] p-3">
                  <dt className="text-xs text-slate-500">Blind dry pace</dt>
                  <dd className="mt-1 font-mono font-bold tabular-nums text-white">0.364 s/lap</dd>
                  <dd className="text-[10px] text-slate-500">clean-lap MAE</dd>
                </div>
              </dl>
              <p className="mt-3 text-xs leading-5 text-slate-500">Bahrain incident-clean full-race MAE: <span className="font-mono tabular-nums text-slate-300">8.98s</span>. Full-race and position thresholds are not all met; see the repository scorecard for scope and limitations.</p>
            </div>
          </section>
        </div>
      ) : null}
    </div>
  );
}
