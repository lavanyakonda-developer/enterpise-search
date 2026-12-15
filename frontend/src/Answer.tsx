import type { CitedAnswer } from "./api";

interface Props {
  answer: CitedAnswer;
  selected: number | null;
  onSelect: (n: number) => void;
}

/** Claims with their citation markers; abstentions and validator outcomes are shown, not hidden. */
export function Answer({ answer, selected, onSelect }: Props) {
  const { claims, abstained, check } = answer;
  return (
    <section className="answer">
      {abstained && (
        <p className="abstain">
          {claims.length
            ? "Partial answer: the documents don't cover the rest of the question."
            : "I don't have enough information in the available documents to answer this."}
        </p>
      )}
      {claims.length > 0 && (
        <ul className="claims">
          {claims.map((c, i) => (
            <li key={i}>
              {c.text}{" "}
              {c.citations.map((n) => (
                <button
                  key={n}
                  className={`cite${selected === n ? " active" : ""}`}
                  onClick={() => onSelect(n)}
                  title={`Show passage ${n}`}
                >
                  {n}
                </button>
              ))}
            </li>
          ))}
        </ul>
      )}
      <footer className="check">
        <span>
          {check.retried
            ? `Citations fixed on retry (${check.first_problems.length} problem${check.first_problems.length === 1 ? "" : "s"})`
            : "Citations valid on first try"}
        </span>
        {check.dropped_claims.length > 0 && (
          <span>{check.dropped_claims.length} uncited claim(s) dropped</span>
        )}
        <span>
          retrieve {Math.round(answer.latency_ms.retrieve)} ms · generate{" "}
          {(answer.latency_ms.generate / 1000).toFixed(1)} s{answer.cached ? " (cached)" : ""}
        </span>
      </footer>
    </section>
  );
}
