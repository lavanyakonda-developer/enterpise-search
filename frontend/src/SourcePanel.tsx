import { useEffect, useState } from "react";
import { type ChunkContext, getChunk, type RetrievedChunk } from "./api";
import { sourceLabel } from "./retrievers";

interface Props {
  n: number;
  passage: RetrievedChunk;
  onClose: () => void;
}

/** The cited passage in place, with its neighbouring chunks from the same document. */
export function SourcePanel({ n, passage, onClose }: Props) {
  const id = passage.chunk.chunk_id;
  const [ctx, setCtx] = useState<{ id: string; data?: ChunkContext; error?: string }>({ id });

  useEffect(() => {
    let live = true;
    getChunk(id)
      .then((data) => live && setCtx({ id, data }))
      .catch((e: Error) => live && setCtx({ id, error: e.message }));
    return () => {
      live = false;
    };
  }, [id]);

  const data = ctx.id === id ? ctx.data : undefined;
  const { chunk } = passage;
  return (
    <aside className="panel">
      <header>
        <span className="num">{n}</span>
        <div>
          <div className="src">{sourceLabel(chunk.source, chunk.metadata.title)}</div>
          <div className="path">{chunk.doc_key}</div>
        </div>
        <button className="close" onClick={onClose} aria-label="Close source">
          ×
        </button>
      </header>
      <div className="doc">
        {data?.before.map((c) => (
          <p key={c.chunk_id} className="context">
            {c.text}
          </p>
        ))}
        <mark className="hit">{chunk.text}</mark>
        {data?.after.map((c) => (
          <p key={c.chunk_id} className="context">
            {c.text}
          </p>
        ))}
        {ctx.error && <p className="error">Could not load the surrounding text: {ctx.error}</p>}
      </div>
    </aside>
  );
}
