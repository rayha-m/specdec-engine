// Turns the stream of server events into what the page shows. A pure
// function (a "reducer"): same inputs, same output, easy to test, and the
// same code serves live generations and demo replays.

import type { ServerEvent, StartEvent, Stats } from "./types";

/** One stretch of displayed text and what kind of mark it gets. */
export interface Piece {
  kind: "accepted" | "rejected" | "correction" | "bonus" | "plain";
  text: string;
  round: number;
}

export interface RoundSummary {
  guesses: number;
  accepted: number;
  bonus: boolean;
}

export interface GenerationState {
  status: "idle" | "running" | "done" | "error";
  prompt: string;
  pieces: Piece[];
  rounds: RoundSummary[];
  start: StartEvent | null;
  stats: Stats | null;
  error: string | null;
  generated: number;
  startedAt: number | null;
  /** Time of the latest event, for a live tokens-per-second figure. */
  lastAt: number | null;
}

export const initialState: GenerationState = {
  status: "idle",
  prompt: "",
  pieces: [],
  rounds: [],
  start: null,
  stats: null,
  error: null,
  generated: 0,
  startedAt: null,
  lastAt: null,
};

export type Action =
  | { type: "begin"; prompt: string; now: number }
  | { type: "event"; event: ServerEvent; now: number }
  | { type: "fail"; message: string }
  | { type: "stopped" };

export function reduce(state: GenerationState, action: Action): GenerationState {
  switch (action.type) {
    case "begin":
      return { ...initialState, status: "running", prompt: action.prompt, startedAt: action.now };
    case "fail":
      return { ...state, status: "error", error: action.message };
    case "stopped":
      return state.status === "running" ? { ...state, status: "done" } : state;
    case "event":
      return applyEvent(state, action.event, action.now);
  }
}

function applyEvent(state: GenerationState, ev: ServerEvent, now: number): GenerationState {
  switch (ev.event) {
    case "start":
      return { ...state, start: ev.data, lastAt: now };
    case "token":
      return {
        ...state,
        pieces: [...state.pieces, { kind: "plain", text: ev.data.text, round: -1 }],
        generated: state.generated + 1,
        lastAt: now,
      };
    case "round": {
      const r = ev.data;
      const round = state.rounds.length;
      const pieces: Piece[] = r.accepted.map((t) => ({ kind: "accepted", text: t.text, round }));
      if (!r.bonus && r.rejected.length > 0)
        pieces.push({ kind: "rejected", text: r.rejected.map((t) => t.text).join(""), round });
      if (r.next) pieces.push({ kind: r.bonus ? "bonus" : "correction", text: r.next.text, round });
      return {
        ...state,
        pieces: [...state.pieces, ...pieces],
        rounds: [
          ...state.rounds,
          { guesses: r.accepted.length + r.rejected.length, accepted: r.accepted.length, bonus: r.bonus },
        ],
        generated: state.generated + r.accepted.length + (r.next ? 1 : 0),
        lastAt: now,
      };
    }
    case "done":
      return { ...state, status: "done", stats: ev.data.stats, generated: ev.data.stats.generated, lastAt: now };
    case "error":
      return { ...state, status: "error", error: ev.data.message };
  }
}

/** Tokens per second so far: final figure once done, live estimate while running. */
export function tokensPerSecond(s: GenerationState): number | null {
  if (s.stats) return s.stats.tokens_per_second;
  if (s.startedAt === null || s.lastAt === null || s.generated === 0) return null;
  const seconds = (s.lastAt - s.startedAt) / 1000;
  return seconds > 0 ? s.generated / seconds : null;
}

/** Share of guesses accepted so far (null outside speculative mode). */
export function acceptanceRate(s: GenerationState): number | null {
  if (s.stats?.acceptance_rate != null) return s.stats.acceptance_rate;
  const guesses = s.rounds.reduce((n, r) => n + r.guesses, 0);
  return guesses ? s.rounds.reduce((n, r) => n + r.accepted, 0) / guesses : null;
}

/** The text produced so far, without the rejected guesses. */
export function outputText(s: GenerationState): string {
  return s.pieces.filter((p) => p.kind !== "rejected").map((p) => p.text).join("");
}
