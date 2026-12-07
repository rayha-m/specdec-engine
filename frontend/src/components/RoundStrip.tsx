import type { RoundSummary } from "../state";

/**
 * One column per XL pass. Bottom cells are the draft's guesses (filled =
 * accepted, outlined = rejected); the top cell is the token XL added itself.
 * Tall columns of filled cells are where the speedup comes from.
 */
export function RoundStrip({ rounds, targetName }: { rounds: RoundSummary[]; targetName: string }) {
  if (rounds.length === 0) return null;
  const k = Math.max(...rounds.map((r) => r.guesses));
  return (
    <figure className="strip">
      <figcaption>
        Each column is one {targetName} pass: the draft's guesses from the bottom up, then {targetName}'s own token on top.
      </figcaption>
      <div className="strip-cols" role="img" aria-label={`${rounds.length} passes; ${rounds.filter((r) => r.bonus).length} accepted every guess`}>
        {rounds.map((r, i) => (
          <div className="strip-col" key={i} style={{ height: `${(k + 1) * 10}px` }}>
            {Array.from({ length: r.guesses }, (_, g) => (
              <span key={g} className={g < r.accepted ? "cell cell-accepted" : "cell cell-rejected"} />
            ))}
            <span className={r.bonus ? "cell cell-xl cell-bonus" : "cell cell-xl"} />
          </div>
        ))}
      </div>
    </figure>
  );
}
