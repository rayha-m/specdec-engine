import { describe, expect, it } from "vitest";

import { apiUrl, errorMessage } from "./api";
import { replay, type RecordedRun } from "./replay";
import { SSEParser } from "./sse";
import { acceptanceRate, initialState, outputText, reduce, tokensPerSecond, type GenerationState } from "./state";
import type { ServerEvent } from "./types";

const tok = (id: number, text: string) => ({ id, text });

const STREAM =
  'event: start\ndata: {"mode": "speculative", "prompt_tokens": 3, "target": "gpt2-xl", "draft": "gpt2", "k": 3}\n\n' +
  'event: round\ndata: {"accepted": [{"id": 1, "text": " that"}], "rejected": [{"id": 2, "text": " it"}, {"id": 3, "text": "\'s"}], "next": {"id": 4, "text": " they"}, "bonus": false}\n\n' +
  'event: round\ndata: {"accepted": [{"id": 5, "text": " are"}, {"id": 6, "text": " a"}, {"id": 7, "text": " great"}], "rejected": [], "next": {"id": 8, "text": " team"}, "bonus": true}\n\n' +
  'event: done\ndata: {"text": " that they are a great team", "tokens": [1,4,5,6,7,8], "stopped": false, "stats": {"generated": 6, "seconds": 0.12, "tokens_per_second": 50.0, "drafted": 6, "accepted": 4, "acceptance_rate": 0.6667, "target_passes": 2, "tokens_per_target_pass": 3.0}}\n\n';

describe("SSEParser", () => {
  it("parses a whole stream", () => {
    const events = new SSEParser().push(STREAM);
    expect(events.map((e) => e.event)).toEqual(["start", "round", "round", "done"]);
  });

  it("handles chunks that split lines and events anywhere", () => {
    const whole = new SSEParser().push(STREAM);
    for (const size of [1, 3, 7, 50]) {
      const parser = new SSEParser();
      const events: ServerEvent[] = [];
      for (let i = 0; i < STREAM.length; i += size) events.push(...parser.push(STREAM.slice(i, i + size)));
      expect(events).toEqual(whole);
    }
  });

  it("accepts \\r\\n line endings and ignores comments", () => {
    const events = new SSEParser().push(': keep-alive\r\nevent: token\r\ndata: {"id": 1, "text": "x"}\r\n\r\n');
    expect(events).toEqual([{ event: "token", data: { id: 1, text: "x" } }]);
  });
});

describe("reduce", () => {
  const run = (events: ServerEvent[]): GenerationState => {
    let s = reduce(initialState, { type: "begin", prompt: "The best", now: 1000 });
    events.forEach((event, i) => (s = reduce(s, { type: "event", event, now: 1000 + 100 * (i + 1) })));
    return s;
  };

  it("marks accepted, rejected, corrected and bonus tokens", () => {
    const s = run(new SSEParser().push(STREAM));
    expect(s.status).toBe("done");
    expect(s.pieces.map((p) => [p.kind, p.text])).toEqual([
      ["accepted", " that"],
      ["rejected", " it's"],
      ["correction", " they"],
      ["accepted", " are"],
      ["accepted", " a"],
      ["accepted", " great"],
      ["bonus", " team"],
    ]);
    expect(s.rounds).toEqual([
      { guesses: 3, accepted: 1, bonus: false },
      { guesses: 3, accepted: 3, bonus: true },
    ]);
  });

  it("the shown text equals the server's text (rejected guesses left out)", () => {
    const s = run(new SSEParser().push(STREAM));
    expect(outputText(s)).toBe(" that they are a great team");
  });

  it("gives live statistics while running, final ones when done", () => {
    const events = new SSEParser().push(STREAM);
    const mid = run(events.slice(0, 3));
    expect(mid.status).toBe("running");
    expect(mid.generated).toBe(6);
    expect(tokensPerSecond(mid)).toBeCloseTo(6 / 0.3);
    expect(acceptanceRate(mid)).toBeCloseTo(4 / 6);
    const done = run(events);
    expect(tokensPerSecond(done)).toBe(50);
  });

  it("plain (non-speculative) tokens", () => {
    const s = run([{ event: "token", data: tok(1, "Hi") }, { event: "token", data: tok(2, "!") }]);
    expect(outputText(s)).toBe("Hi!");
    expect(acceptanceRate(s)).toBeNull();
  });

  it("errors", () => {
    expect(run([{ event: "error", data: { message: "out of memory" } }]).error).toBe("out of memory");
    const s = reduce(initialState, { type: "fail", message: "no server" });
    expect(s.status).toBe("error");
  });

  it("stopping keeps what was generated", () => {
    const s = reduce(run(new SSEParser().push(STREAM).slice(0, 2)), { type: "stopped" });
    expect(s.status).toBe("done");
    expect(outputText(s)).toBe(" that they");
  });
});

describe("replay", () => {
  const recorded: RecordedRun = {
    prompt: "x",
    options: { max_tokens: 6, k: 3, temperature: 0, mode: "speculative" },
    events: new SSEParser().push(STREAM).map((e, i) => ({ t: 40 * i, event: e.event, data: e.data })),
    baseline: null,
  };

  it("plays every event, in order, at the recorded pace", async () => {
    const seen: string[] = [];
    const t0 = Date.now();
    await replay(recorded, (e) => seen.push(e.event), { speed: 2 });
    expect(seen).toEqual(["start", "round", "round", "done"]);
    expect(Date.now() - t0).toBeGreaterThan(50); // 120 ms recorded at 2x = 60 ms
  });

  it("stops when aborted", async () => {
    const seen: string[] = [];
    const ctrl = new AbortController();
    setTimeout(() => ctrl.abort(), 50);
    await replay(recorded, (e) => seen.push(e.event), { signal: ctrl.signal });
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.length).toBeLessThan(4);
  });
});

describe("api helpers", () => {
  it("builds URLs", () => {
    expect(apiUrl("", "health")).toBe("health");
    expect(apiUrl("http://localhost:8000/", "health")).toBe("http://localhost:8000/health");
    expect(apiUrl("  https://x.example ", "generate")).toBe("https://x.example/generate");
  });

  it("turns FastAPI errors into one sentence", () => {
    expect(errorMessage(400, { detail: "the prompt is empty" })).toBe("the prompt is empty");
    expect(errorMessage(422, { detail: [{ loc: ["body", "k"], msg: "Input should be less than or equal to 7" }] }))
      .toBe("k: Input should be less than or equal to 7");
    expect(errorMessage(500, null)).toBe("The server answered with HTTP 500.");
  });
});
