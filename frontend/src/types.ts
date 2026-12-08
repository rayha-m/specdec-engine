// The shapes of what the API server sends (python/specdec/service.py).

export type Mode = "speculative" | "target" | "draft";

export interface Token {
  id: number;
  text: string;
}

export interface StartEvent {
  mode: Mode;
  prompt_tokens: number;
  target: string;
  draft: string | null;
  k: number | null;
}

/** One speculative round: the draft's guesses and what the target made of them. */
export interface RoundEvent {
  accepted: Token[];
  rejected: Token[];
  /** The target's own token after the accepted guesses (null if the length ran out). */
  next: Token | null;
  /** All guesses accepted, so `next` is a free extra token rather than a correction. */
  bonus: boolean;
}

export interface Stats {
  generated: number;
  seconds: number;
  tokens_per_second: number;
  drafted: number;
  accepted: number;
  acceptance_rate: number | null;
  target_passes: number;
  tokens_per_target_pass: number | null;
}

export interface DoneEvent {
  text: string;
  tokens: number[];
  stopped: boolean;
  stats: Stats;
}

export type ServerEvent =
  | { event: "start"; data: StartEvent }
  | { event: "round"; data: RoundEvent }
  | { event: "token"; data: Token }
  | { event: "done"; data: DoneEvent }
  | { event: "error"; data: { message: string } };

export interface GenerateOptions {
  prompt: string;
  max_tokens: number;
  k: number;
  temperature: number;
  mode: Mode;
  /** Makes already-used tokens less likely. 1 = off. */
  repetition_penalty?: number;
  /** Never repeat a phrase of this many tokens. 0 = off. */
  no_repeat_ngram?: number;
}

export interface ModelDescription {
  name: string;
  parameters: number;
  layers: number;
}

export interface Health {
  status: string;
  device: string;
  speculative_available: boolean;
  max_tokens_limit: number;
  target: ModelDescription;
  draft: ModelDescription | null;
}
