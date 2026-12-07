import type { ReactNode } from "react";

import type { GenerationState } from "../state";

/**
 * GPT-2 tokens usually start with a space (" school"). The space goes outside
 * the mark, so highlights and the caret start at the word itself.
 */
function marked(text: string, key: number, wrap: (word: string) => ReactNode): ReactNode {
  const lead = text.match(/^\s*/)![0];
  if (lead.length === text.length) return <span key={key}>{wrap(text)}</span>;
  return <span key={key}>{lead}{wrap(text.slice(lead.length))}</span>;
}

/**
 * The generated text as a proofread manuscript: the draft's accepted guesses
 * in ink, rejected guesses struck through in red pencil, and XL's own token
 * inserted in indigo with a caret, the proofreader's "insert here" mark.
 */
export function ProofText({ state, showRejected }: { state: GenerationState; showRejected: boolean }) {
  const empty = state.status === "idle";
  return (
    <div className="proof" aria-busy={state.status === "running"}>
      {empty ? (
        <p className="proof-empty">Pick a prompt and press Generate to watch the draft get proofread.</p>
      ) : (
        <p className="proof-text">
          <span className="prompt">{state.prompt}</span>
          {state.pieces.map((piece, i) => {
            switch (piece.kind) {
              case "accepted":
                return marked(piece.text, i, (w) => <span className="mark-accepted">{w}</span>);
              case "rejected":
                return showRejected ? (
                  <del key={i} className="mark-rejected" title="Draft guess XL rejected">{piece.text}</del>
                ) : null;
              case "correction":
                return marked(piece.text, i, (w) => (
                  <ins className="mark-xl" title="The big model's own token, replacing the rejected guess">{w}</ins>
                ));
              case "bonus":
                return marked(piece.text, i, (w) => (
                  <ins className="mark-xl mark-bonus" title="Every guess was right: the big model adds one more token for free">{w}</ins>
                ));
              default:
                return <span key={i}>{piece.text}</span>;
            }
          })}
          {state.status === "running" && <span className="cursor" aria-hidden="true" />}
        </p>
      )}
    </div>
  );
}

export function Legend({ speculative, draft, target }: { speculative: boolean; draft: string; target: string }) {
  if (!speculative) return <p className="legend">Each token comes from one model, one at a time.</p>;
  return (
    <ul className="legend" aria-label="What the marks mean">
      <li><span className="mark-accepted">drafted</span> guessed by {draft}, approved by {target}</li>
      <li><del className="mark-rejected">rejected</del> guessed by {draft}, struck out by {target}</li>
      <li><ins className="mark-xl">inserted</ins> {target}'s own word after a rejection</li>
      <li><ins className="mark-xl mark-bonus">bonus</ins> {target}'s free extra word when every guess was right</li>
    </ul>
  );
}
