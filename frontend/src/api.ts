// Types mirror the Pydantic models in src/entsearch/models.py and the API in api/main.py.

export type Mode = "dense" | "bm25" | "hybrid";

export interface Chunk {
  chunk_id: string;
  doc_key: string;
  doc_id: string;
  source: string;
  text: string;
  position: number;
  metadata: Record<string, string>;
  header: string;
}

export interface RetrievedChunk {
  chunk: Chunk;
  score: number;
  rank: number;
  retriever: string;
}

export interface Claim {
  text: string;
  citations: number[]; // 1-based positions in `retrieved`
}

export interface CitedAnswer {
  question: string;
  abstained: boolean;
  claims: Claim[];
  answer_text: string;
  retrieved: RetrievedChunk[];
  model: string;
  latency_ms: { retrieve: number; generate: number; total: number };
  check: {
    retried: boolean;
    first_problems: string[];
    final_problems: string[];
    dropped_claims: string[];
  };
  cached: boolean;
}

export interface ChunkContext {
  chunk: Chunk;
  before: Chunk[];
  after: Chunk[];
}

export interface Health {
  experiment: string;
  collection: string;
  k: number;
  mode: Mode;
  rerank: string;
  generator: string;
}

export interface Query {
  question: string;
  mode?: Mode;
  rerank?: boolean;
}

export type StreamEvent =
  | { event: "retrieved"; data: { passages: RetrievedChunk[]; retrieve_ms: number } }
  | { event: "answer"; data: CitedAnswer }
  | { event: "error"; data: { detail: string } };

const BASE = "/api";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const getHealth = () => fetch(`${BASE}/health`).then((r) => json<Health>(r));

export const getChunk = (chunkId: string, context = 1) =>
  fetch(`${BASE}/chunks/${encodeURIComponent(chunkId)}?context=${context}`).then((r) =>
    json<ChunkContext>(r),
  );

/** POST /answer/stream and yield its server-sent events as they arrive. */
export async function* streamAnswer(q: Query, signal: AbortSignal): AsyncGenerator<StreamEvent> {
  const res = await fetch(`${BASE}/answer/stream`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(q),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`${res.status} ${await res.text()}`);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const event = block.match(/^event: (.*)$/m)?.[1];
      const data = block.match(/^data: (.*)$/m)?.[1];
      if (event && data) yield { event, data: JSON.parse(data) } as StreamEvent;
    }
  }
}
