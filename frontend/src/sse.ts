// Parses a Server-Sent Events stream.
//
// The browser's built-in EventSource can only make GET requests, and
// /generate is a POST (it has a JSON body), so the page reads the response
// with fetch() and parses the event format itself:
//
//   event: round
//   data: {"accepted": [...], ...}
//   <blank line ends the event>
//
// Network chunks can end anywhere, even mid-line, so the parser keeps the
// unfinished tail and waits for the rest.

import type { ServerEvent } from "./types";

export class SSEParser {
  private buffer = "";
  private eventName = "message";
  private dataLines: string[] = [];

  /** Feeds in a chunk of text; returns every event it completed. */
  push(chunk: string): ServerEvent[] {
    this.buffer += chunk;
    const events: ServerEvent[] = [];
    let newline: number;
    while ((newline = this.buffer.indexOf("\n")) >= 0) {
      let line = this.buffer.slice(0, newline);
      this.buffer = this.buffer.slice(newline + 1);
      if (line.endsWith("\r")) line = line.slice(0, -1);
      const event = this.line(line);
      if (event) events.push(event);
    }
    return events;
  }

  private line(line: string): ServerEvent | null {
    if (line === "") {
      // A blank line ends the event.
      if (this.dataLines.length === 0) return null;
      const event = {
        event: this.eventName,
        data: JSON.parse(this.dataLines.join("\n")),
      } as ServerEvent;
      this.eventName = "message";
      this.dataLines = [];
      return event;
    }
    if (line.startsWith(":")) return null; // a comment
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") this.eventName = value;
    else if (field === "data") this.dataLines.push(value);
    return null;
  }
}
