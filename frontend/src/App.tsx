import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { checkHealth, streamGenerate } from "./api";
import { Legend, ProofText } from "./components/ProofText";
import { RoundStrip } from "./components/RoundStrip";
import { StatsPanel } from "./components/Stats";
import { loadRecordings, replay, type Recordings } from "./replay";
import { initialState, reduce } from "./state";
import type { Health, Mode, ServerEvent } from "./types";

const REPO = "https://github.com/rayha-m/specdec-engine";
const PRESETS = [
  "The best thing about Texas A&M is",
  "In 1969, Neil Armstrong became the first person to",
  'def fibonacci(n):\n    """Return the nth Fibonacci number."""\n',
  "The stock market fell sharply on Monday after",
];

type Source = "recorded" | "live";

// Greedy GPT-2 tends to loop ("It's a great school. It's a great school.").
// These standard rules stop that; they're applied to XL's scores the same way
// with or without the draft, so the output stays identical.
const AVOID_REPETITION = { repetition_penalty: 1.2, no_repeat_ngram: 3 };
const ALLOW_REPETITION = { repetition_penalty: 1, no_repeat_ngram: 0 };

export default function App() {
  const [state, dispatch] = useReducer(reduce, initialState);
  const [source, setSource] = useState<Source>("recorded");
  const [recordings, setRecordings] = useState<Recordings | null>(null);
  const [runIndex, setRunIndex] = useState(0);
  const [slowMotion, setSlowMotion] = useState(false);

  const [serverUrl, setServerUrl] = useState("http://localhost:8000");
  const [health, setHealth] = useState<Health | null>(null);
  const [connectError, setConnectError] = useState<string | null>(null);

  const [prompt, setPrompt] = useState(PRESETS[0]);
  const [mode, setMode] = useState<Mode>("speculative");
  const [k, setK] = useState(2);  // fastest k on varied text (README)
  const [maxTokens, setMaxTokens] = useState(60);
  const [temperature, setTemperature] = useState(0);
  const [avoidRepetition, setAvoidRepetition] = useState(true);
  const rules = avoidRepetition ? AVOID_REPETITION : ALLOW_REPETITION;
  const [showRejected, setShowRejected] = useState(true);
  const [baselineTps, setBaselineTps] = useState<number | null>(null);
  const [timingBaseline, setTimingBaseline] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const onEvent = useCallback((event: ServerEvent) => dispatch({ type: "event", event, now: performance.now() }), []);

  const recorded = recordings?.runs[runIndex] ?? null;
  const targetName = (source === "live" ? health?.target.name : recordings?.target) ?? "XL";
  const draftName = (source === "live" ? health?.draft?.name : recordings?.draft) ?? "the draft model";

  const playRecorded = useCallback(
    async (index: number, slow: boolean, recs: Recordings) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const run = recs.runs[index];
      dispatch({ type: "begin", prompt: run.prompt, now: performance.now() });
      setBaselineTps(run.baseline?.stats.tokens_per_second ?? null);
      await replay(run, onEvent, { speed: slow ? 0.25 : 1, signal: ctrl.signal });
    },
    [onEvent],
  );

  // On load: if this page is served by the API server itself (e.g. from Colab),
  // go live on the same address. Otherwise replay a recorded GPU run.
  useEffect(() => {
    const ctrl = new AbortController();
    (async () => {
      const [same, recs] = await Promise.all([
        checkHealth("", ctrl.signal).catch(() => null),
        loadRecordings(),
      ]);
      if (ctrl.signal.aborted) return;
      setRecordings(recs);
      if (same) {
        setSource("live");
        setServerUrl("");
        setHealth(same);
        if (!same.speculative_available) setMode("target");
      } else if (recs) {
        void playRecorded(0, false, recs);
      } else {
        setSource("live");
      }
    })();
    return () => ctrl.abort();
  }, [playRecorded]);

  async function connect() {
    setConnectError(null);
    setHealth(null);
    try {
      const h = await checkHealth(serverUrl);
      setHealth(h);
      if (!h.speculative_available) setMode("target");
    } catch (e) {
      setConnectError((e as Error).message);
    }
  }

  async function generateLive() {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    dispatch({ type: "begin", prompt, now: performance.now() });
    setBaselineTps(null);
    try {
      await streamGenerate(serverUrl, { prompt, mode, k, max_tokens: maxTokens, temperature, ...rules },
        onEvent, ctrl.signal);
      if (ctrl.signal.aborted) dispatch({ type: "stopped" });
    } catch (e) {
      dispatch({ type: "fail", message: (e as Error).message });
    }
  }

  /** Runs the same prompt on the target model alone, to show the speedup. */
  async function timeBaseline() {
    setTimingBaseline(true);
    try {
      let tps: number | null = null;
      await streamGenerate(serverUrl, { prompt: state.prompt, mode: "target", k, max_tokens: maxTokens, temperature, ...rules },
        (ev) => { if (ev.event === "done") tps = ev.data.stats.tokens_per_second; });
      setBaselineTps(tps);
    } catch (e) {
      dispatch({ type: "fail", message: (e as Error).message });
    } finally {
      setTimingBaseline(false);
    }
  }

  function stop() {
    abortRef.current?.abort();
    dispatch({ type: "stopped" });
  }

  const running = state.status === "running";
  const liveReady = source === "live" && health !== null;
  const speculativeView = state.start ? state.start.mode === "speculative" : mode === "speculative";

  return (
    <div className="page">
      <header className="masthead">
        <h1>GPT-2 small drafts. GPT-2 XL proofreads.</h1>
        <p className="lede">
          Speculative decoding: a small model guesses the next few words, and the big model checks all of its
          guesses in a single pass. The text is word-for-word what XL writes alone, about 1.3× faster. Running on{" "}
          <a href={REPO}>an inference engine written from scratch in C++ and CUDA</a>.
        </p>
      </header>

      <section className="source" aria-label="Where the text comes from">
        <div className="switch" role="radiogroup" aria-label="Source">
          <button role="radio" aria-checked={source === "recorded"} disabled={!recordings}
            title={recordings ? undefined : "No recordings yet: scripts/record_demo.py makes them"}
            onClick={() => { setSource("recorded"); if (recordings) void playRecorded(runIndex, slowMotion, recordings); }}>
            Recorded on {recordings?.device ?? "a GPU"}
          </button>
          <button role="radio" aria-checked={source === "live"} onClick={() => { stop(); setSource("live"); }}>
            Live server
          </button>
        </div>
        {source === "recorded" && recordings && (
          <p className="source-note">
            Real runs of {recordings.target} with {recordings.draft} drafting, recorded on {recordings.device} and
            replayed at their original speed.
          </p>
        )}
        {source === "live" && (
          <div className="connect">
            {serverUrl !== "" && (
              <form onSubmit={(e) => { e.preventDefault(); void connect(); }}>
                <label htmlFor="server">Server address</label>
                <input id="server" value={serverUrl} onChange={(e) => setServerUrl(e.target.value)}
                  placeholder="http://localhost:8000" spellCheck={false} />
                <button type="submit">Connect</button>
              </form>
            )}
            {health && (
              <p className="source-note">
                Connected: {health.target.name} ({(health.target.parameters / 1e6).toFixed(0)}M parameters)
                {health.draft ? ` with ${health.draft.name} drafting` : ""}, on {health.device === "cpu" ? "the CPU" : health.device}.
              </p>
            )}
            {connectError && <p className="error" role="alert">{connectError}</p>}
            {!health && !connectError && (
              <p className="source-note">
                Start the server (see the <a href={`${REPO}#api-server`}>README</a>), then connect.
              </p>
            )}
          </div>
        )}
      </section>

      <section className="controls" aria-label="Prompt">
        {source === "recorded" && recordings ? (
          <>
            <div className="presets" role="radiogroup" aria-label="Recorded prompts">
              {recordings.runs.map((run, i) => (
                <button key={i} role="radio" aria-checked={i === runIndex}
                  onClick={() => { setRunIndex(i); void playRecorded(i, slowMotion, recordings); }}>
                  {run.prompt.split("\n")[0].replace(/"""/g, "")}
                </button>
              ))}
            </div>
            <div className="control-row">
              <label className="check">
                <input type="checkbox" checked={slowMotion} onChange={(e) => setSlowMotion(e.target.checked)} />
                Slow motion (4× slower)
              </label>
              {recorded && (
                <span className="hint">
                  k = {recorded.options.k} guesses per round
                  {(recorded.options.repetition_penalty ?? 1) > 1 ? ", avoiding repetition" : ""}
                </span>
              )}
              <button className="primary" onClick={() => void playRecorded(runIndex, slowMotion, recordings)}>
                Replay
              </button>
            </div>
          </>
        ) : (
          <form onSubmit={(e) => { e.preventDefault(); if (!running) void generateLive(); }}>
            <div className="presets" role="group" aria-label="Example prompts">
              {PRESETS.map((p) => (
                <button type="button" key={p} aria-pressed={p === prompt} onClick={() => setPrompt(p)}>
                  {p.split("\n")[0].replace(/"""/g, "")}
                </button>
              ))}
            </div>
            <label htmlFor="prompt" className="sr-only">Prompt</label>
            <textarea id="prompt" rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
            <div className="control-row">
              <label>
                Mode
                <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
                  <option value="speculative" disabled={health?.speculative_available === false}>Draft + proofread</option>
                  <option value="target">{targetName} alone</option>
                  <option value="draft" disabled={health?.speculative_available === false}>Draft model alone</option>
                </select>
              </label>
              <label>
                Guesses per round: {k}
                <input type="range" min={1} max={7} value={k} disabled={mode !== "speculative"}
                  onChange={(e) => setK(Number(e.target.value))} />
              </label>
              <label>
                Length
                <input type="number" min={1} max={health?.max_tokens_limit ?? 512} value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))} />
              </label>
              <label className="check" title="Repetition penalty 1.2 and no repeated 3-word phrases">
                <input type="checkbox" checked={avoidRepetition} onChange={(e) => setAvoidRepetition(e.target.checked)} />
                Avoid repetition
              </label>
              <label>
                Temperature
                <input type="number" min={0} max={2} step={0.1} value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))} />
              </label>
              {running ? (
                <button type="button" onClick={stop}>Stop</button>
              ) : (
                <button type="submit" className="primary" disabled={!liveReady || !prompt.trim()}>Generate</button>
              )}
            </div>
          </form>
        )}
      </section>

      <main className="workspace">
        <div className="sheet">
          <ProofText state={state} showRejected={showRejected} />
          {state.error && <p className="error" role="alert">{state.error}</p>}
          <div className="sheet-foot">
            <Legend speculative={speculativeView} draft={draftName} target={targetName} />
            {speculativeView && (
              <label className="check">
                <input type="checkbox" checked={showRejected} onChange={(e) => setShowRejected(e.target.checked)} />
                Show rejected guesses
              </label>
            )}
          </div>
          <RoundStrip rounds={state.rounds} targetName={targetName} />
        </div>
        <div className="side">
          <StatsPanel state={state} baselineTps={baselineTps} targetName={targetName} />
          {source === "live" && state.status === "done" && speculativeView && baselineTps === null && (
            <button className="secondary" disabled={timingBaseline} onClick={() => void timeBaseline()}>
              {timingBaseline ? `Timing ${targetName} alone…` : `Time ${targetName} alone on this prompt`}
            </button>
          )}
        </div>
      </main>

      <section className="how" aria-labelledby="how">
        <h2 id="how">What happens in each round</h2>
        <ol>
          <li>GPT-2 small (124M parameters) guesses the next {k} tokens, one at a time. It's 12× cheaper than XL, so this is quick.</li>
          <li>GPT-2 XL (1.5B) reads all {k} guesses in one pass. Reading XL's 6 GB of weights is the slow part, and checking {k} guesses costs about the same as writing 1 token.</li>
          <li>Guesses are kept up to the first one XL disagrees with. XL's own choice is inserted there, or, if every guess was right, XL adds one extra token for free.</li>
          <li>Both models roll their memory back to the kept text, and the next round starts. A guess is only kept if it's exactly what XL would have written, so the text never changes.</li>
        </ol>
        <p>
          Left to itself, GPT-2 tends to repeat a sentence over and over. So by default it's steered away from
          repetition: words it has already used get a small penalty, and it may never repeat a three-word phrase.
          Both rules adjust XL's own scores the same way whether or not the draft is helping, so the speedup still
          never changes a word.
        </p>
        <p className="foot">
          Engine, CUDA kernels, API and this page: <a href={REPO}>github.com/rayha-m/specdec-engine</a>
        </p>
      </section>
    </div>
  );
}
