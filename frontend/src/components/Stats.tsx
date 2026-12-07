import { acceptanceRate, tokensPerSecond, type GenerationState } from "../state";

// 1 decimal for small numbers; none from 100 up (e.g. "348", not "348.0")
const fmt = (x: number | null, digits = 1) =>
  x === null ? "–" : x.toFixed(x >= 100 && digits === 1 ? 0 : digits);

/** Speed and acceptance numbers, plus a bar comparison with XL working alone. */
export function StatsPanel({
  state,
  baselineTps,
  targetName,
}: {
  state: GenerationState;
  baselineTps: number | null;
  targetName: string;
}) {
  const tps = tokensPerSecond(state);
  const rate = acceptanceRate(state);
  const speculative = state.start?.mode === "speculative" || state.rounds.length > 0;
  const perPass = state.stats?.tokens_per_target_pass ?? (state.rounds.length ? state.generated / state.rounds.length : null);
  const max = Math.max(tps ?? 0, baselineTps ?? 0, 1);
  const speedup = tps !== null && baselineTps ? tps / baselineTps : null;

  return (
    <aside className="stats" aria-label="Statistics">
      <div className="stat-main">
        <span className="stat-number">{fmt(tps)}</span>
        <span className="stat-unit">tokens per second{state.status === "running" ? ", so far" : ""}</span>
      </div>

      {baselineTps !== null && (
        <div className="race" aria-label="Speed compared with XL alone">
          <div className="race-row">
            <span className="race-label">{speculative ? "With the draft" : "This run"}</span>
            <span className="race-track"><span className="race-bar race-bar-spec" style={{ width: `${((tps ?? 0) / max) * 100}%` }} /></span>
            <span className="race-value">{fmt(tps)}</span>
          </div>
          <div className="race-row">
            <span className="race-label">{targetName} alone</span>
            <span className="race-track"><span className="race-bar race-bar-base" style={{ width: `${(baselineTps / max) * 100}%` }} /></span>
            <span className="race-value">{fmt(baselineTps)}</span>
          </div>
          {speedup !== null && state.status === "done" && (
            <p className="race-verdict">{speedup >= 1 ? `${speedup.toFixed(2)}× faster, same words.` : `${speedup.toFixed(2)}× the speed of ${targetName} alone.`}</p>
          )}
        </div>
      )}

      {speculative && (
        <dl className="stat-list">
          <div><dt>Guesses accepted</dt><dd>{rate === null ? "–" : `${Math.round(rate * 100)}%`}</dd></div>
          <div><dt>Tokens per {targetName} pass</dt><dd>{fmt(perPass, 2)}</dd></div>
          <div><dt>{targetName} passes</dt><dd>{state.rounds.length || "–"}</dd></div>
        </dl>
      )}
      <p className="sr-only" aria-live="polite">
        {state.status === "done" && tps !== null ? `Finished: ${fmt(tps)} tokens per second.` : ""}
      </p>
    </aside>
  );
}
