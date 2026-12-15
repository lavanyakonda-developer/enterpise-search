import type { RetrievedChunk } from "./api";
import { sourceLabel } from "./retrievers";

interface Props {
  passages: RetrievedChunk[];
  cited: Set<number>;
  selected: number | null;
  onSelect: (n: number) => void;
}

/** The ranked passages the answer was written from, numbered as the model cites them. */
export function Passages({ passages, cited, selected, onSelect }: Props) {
  return (
    <ol className="passages">
      {passages.map((p, i) => {
        const n = i + 1;
        const cls = ["passage", cited.has(n) && "cited", selected === n && "selected"]
          .filter(Boolean)
          .join(" ");
        return (
          <li key={p.chunk.chunk_id} className={cls}>
            <button onClick={() => onSelect(n)}>
              <span className="num">{n}</span>
              <span className="meta">
                <span className="src">{sourceLabel(p.chunk.source, p.chunk.metadata.title)}</span>
                <span className="score">
                  {p.retriever} · {p.score.toFixed(3)}
                </span>
              </span>
              <span className="snippet">{p.chunk.text.slice(0, 220)}…</span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}
