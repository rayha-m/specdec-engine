// Talks to the specdec API server.

import { SSEParser } from "./sse";
import type { GenerateOptions, Health, ServerEvent } from "./types";

export class ApiError extends Error {}

/**
 * Joins the server address and an endpoint. An empty base means "the same
 * site this page came from" (when the API server serves this page itself).
 */
export function apiUrl(base: string, path: string): string {
  const trimmed = base.trim().replace(/\/+$/, "");
  return trimmed ? `${trimmed}/${path}` : path;
}

/** Turns FastAPI's error bodies into one readable sentence. */
export function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    // Validation errors (HTTP 422): [{loc: ["body", "k"], msg: "..."}]
    const first = detail[0] as { loc?: unknown[]; msg?: string };
    const field = first.loc?.[first.loc.length - 1];
    return field ? `${String(field)}: ${first.msg ?? "invalid"}` : first.msg ?? "invalid request";
  }
  return `The server answered with HTTP ${status}.`;
}

export async function checkHealth(base: string, signal?: AbortSignal): Promise<Health> {
  let resp: Response;
  try {
    resp = await fetch(apiUrl(base, "health"), { signal });
  } catch {
    throw new ApiError("No server answered at that address. Check that it's running and the address is right.");
  }
  if (!resp.ok) throw new ApiError(`The server answered with HTTP ${resp.status}.`);
  const body = (await resp.json()) as Health;
  if (body.status !== "ok") throw new ApiError("That address answered, but it isn't a specdec server.");
  return body;
}

/** Starts a generation and calls onEvent for every event as it arrives. */
export async function streamGenerate(
  base: string,
  options: GenerateOptions,
  onEvent: (event: ServerEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let resp: Response;
  try {
    resp = await fetch(apiUrl(base, "generate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...options, stream: true }),
      signal,
    });
  } catch {
    if (signal?.aborted) return;
    throw new ApiError("Lost the connection to the server.");
  }
  if (!resp.ok || !resp.body) {
    const body = await resp.json().catch(() => null);
    throw new ApiError(errorMessage(resp.status, body));
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SSEParser();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const event of parser.push(decoder.decode(value, { stream: true }))) onEvent(event);
    }
  } catch {
    if (signal?.aborted) return; // stopped on purpose
    throw new ApiError("The stream was cut off before it finished.");
  }
}
