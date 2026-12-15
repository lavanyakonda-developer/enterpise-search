import { type FormEvent, useEffect, useRef, useState } from "react";
import { Answer } from "./Answer";
import { type CitedAnswer, getHealth, type Health, type RetrievedChunk, streamAnswer } from "./api";
import { Passages } from "./Passages";
import { RETRIEVERS } from "./retrievers";
import { SourcePanel } from "./SourcePanel";

const EXAMPLES = [
  "What are the default size limits for file uploads and total request size for the new multipart upload support on the OpenAI-compatible API endpoints?",
  "What must `--deterministic true` enforce in the eval runner (decoding settings)?",
  "What is the complete mapping of `billing_tag` → Finance GL code (and cost center owner) used for chargebacks in the Eval Budget Ledger, and where is that mapping source-of-truth maintained?",
];

type Stage = "idle" | "retrieving" | "generating" | "done" | "error";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [question, setQuestion] = useState("");
  const [retriever, setRetriever] = useState(RETRIEVERS[0].id);
  const [stage, setStage] = useState<Stage>("idle");
  const [passages, setPassages] = useState<RetrievedChunk[]>([]);
  const [answer, setAnswer] = useState<CitedAnswer | null>(null);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  // ?q=<question> asks on load, so a question can be shared as a link.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get("q");
    if (q) {
      setQuestion(q);
      void ask(q);
    }
    return () => abort.current?.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // A running clock while waiting: generation takes ~20 s on a laptop, so say so.
  useEffect(() => {
    if (stage !== "retrieving" && stage !== "generating") return;
    const start = performance.now();
    const t = setInterval(() => setElapsed((performance.now() - start) / 1000), 100);
    return () => clearInterval(t);
  }, [stage]);

  async function ask(q: string) {
    if (!q.trim()) return;
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    const opt = RETRIEVERS.find((r) => r.id === retriever)!;
    setStage("retrieving");
    setPassages([]);
    setAnswer(null);
    setError("");
    setSelected(null);
    setElapsed(0);
    try {
      for await (const ev of streamAnswer(
        { question: q, mode: opt.mode, rerank: opt.rerank },
        ctrl.signal,
      )) {
        if (ev.event === "retrieved") {
          setPassages(ev.data.passages);
          setStage("generating");
        } else if (ev.event === "answer") {
          setAnswer(ev.data);
          setStage("done");
        } else {
          setError(ev.data.detail);
          setStage("error");
        }
      }
    } catch (e) {
      if (!ctrl.signal.aborted) {
        setError((e as Error).message);
        setStage("error");
      }
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  const cited = new Set(answer?.claims.flatMap((c) => c.citations) ?? []);
  const shown = answer?.retrieved ?? passages;
  const busy = stage === "retrieving" || stage === "generating";

  return (
    <div className={`app${selected ? " with-panel" : ""}`}>
      <main>
        <header className="top">
          <h1>Enterprise Search</h1>
          <p className="sub">
            Cited answers over a company's Slack, email, tickets and docs.
            {health && (
              <span className="config">
                {health.experiment} · {health.generator} · top {health.k}
              </span>
            )}
          </p>
        </header>

        <form onSubmit={submit} className="ask">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void ask(question);
              }
            }}
            placeholder="Ask a question about the company…"
            rows={2}
          />
          <div className="controls">
            <div className="toggle" role="radiogroup" aria-label="Retriever">
              {RETRIEVERS.map((r) => (
                <button
                  type="button"
                  key={r.id}
                  role="radio"
                  aria-checked={retriever === r.id}
                  className={retriever === r.id ? "on" : ""}
                  onClick={() => setRetriever(r.id)}
                >
                  {r.label}
                </button>
              ))}
            </div>
            <button type="submit" className="go" disabled={busy || !question.trim()}>
              {busy ? "Working…" : "Ask"}
            </button>
          </div>
        </form>

        {stage === "idle" && (
          <div className="examples">
            <span>Try:</span>
            {EXAMPLES.map((q) => (
              <button
                key={q}
                onClick={() => {
                  setQuestion(q);
                  void ask(q);
                }}
              >
                {q}
              </button>
            ))}
          </div>
        )}

        {busy && (
          <p className="status">
            {stage === "retrieving" ? "Searching documents" : "Writing a cited answer"} ·{" "}
            {elapsed.toFixed(1)} s
          </p>
        )}
        {stage === "error" && <p className="error">Something went wrong: {error}</p>}

        {answer && <Answer answer={answer} selected={selected} onSelect={setSelected} />}

        {shown.length > 0 && (
          <section>
            <h2>Passages</h2>
            <Passages passages={shown} cited={cited} selected={selected} onSelect={setSelected} />
          </section>
        )}
      </main>

      {selected && shown[selected - 1] && (
        <SourcePanel n={selected} passage={shown[selected - 1]} onClose={() => setSelected(null)} />
      )}
    </div>
  );
}
