import { useEffect, useState } from "react";
import type { PipelineId as Method } from "./api";
import "./benchmark.css";

type Captions = Record<string, string>;

const METHODS = {
  cross_modal: { name: "Cross-modal", score: "Điểm cosine" },
  keyword: { name: "keyword", score: "Điểm BM25" },
  dense: { name: "Dense vector", score: "Điểm cosine" },
  cross_dense: { name: "Cross + Dense", score: "Điểm RRF" },
} as const;
const FUSION_INPUTS = ["cross_modal", "dense"] as const;

interface Summary {
  method: Method;
  hits: number;
  hit_at_5: number;
  precision_at_5: number;
  recall_at_5: number;
  mrr: number;
  mean_ms: number;
  median_ms: number;
  p95_ms: number;
}

interface Run {
  method: Method;
  hit_at_5: 0 | 1;
  precision_at_5: number;
  recall_at_5: number;
  reciprocal_rank: number;
  latency_ms: number;
  results: { image_id: string; score: number }[];
  relevant_ranks: Record<string, number | null>;
  keyword_overlap?: Record<string, string[]>;
}

interface Query {
  id: string;
  query: string;
  criteria: string;
  relevant_ids: string[];
  runs: Run[];
}

interface Report {
  generated_at: string;
  device: string;
  model: string;
  dense_model: string;
  top_k: 5;
  trials: 3;
  image_count: number;
  summary: Summary[];
  queries: Query[];
  captions: Captions;
  observations: Record<string, string>;
}

type ReportState = { status: "loading" | "missing" | "stale" | "error" } | { status: "ready"; report: Report };

const messages = {
  missing: "Chưa có báo cáo. Hãy tạo báo cáo ngoại tuyến theo hướng dẫn trong README, rồi thử lại.",
  stale: "Báo cáo không còn khớp với dữ liệu hiện tại. Hãy tạo lại báo cáo ngoại tuyến theo hướng dẫn trong README, rồi thử lại.",
  error: "Không tải được báo cáo. Hãy kiểm tra kết nối với máy chủ, rồi thử lại.",
};
const milliseconds = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const percentage = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 1 });
const score = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 4 });
const timestamp = new Intl.DateTimeFormat("vi-VN", { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" });

async function loadReport(signal: AbortSignal): Promise<ReportState> {
  const response = await fetch("/api/benchmark", { signal });
  if (response.status === 404) return { status: "missing" };
  if (response.status === 409) return { status: "stale" };
  if (!response.ok) return { status: "error" };
  return { status: "ready", report: await response.json() };
}

function Photo({ id, caption }: { id: string; caption?: string }) {
  const url = `/images/${encodeURIComponent(id)}.jpg`;
  return (
    <a className="result-image" href={url} target="_blank" rel="noreferrer"
      aria-label={`Mở ảnh ${id} ở tab mới${caption ? `: ${caption}` : ""}`}>
      <img src={url} alt="" loading="lazy" decoding="async" />
    </a>
  );
}

function Preview({ report }: { report: Report }) {
  const total = report.queries.length;
  return (
    <>
      <p className="bench-scroll-note">Cuộn ngang để xem tất cả các cột.</p>
      <div className="bench-table-wrap" role="region" aria-label="Bảng tổng hợp kết quả" tabIndex={0}>
        <table className="bench-table" aria-describedby="bench-quality-scope bench-timing-scope">
          <thead>
            <tr>
              <th scope="col">Phương pháp</th>
              <th scope="col">Số truy vấn đạt</th>
              <th scope="col">Hit@5</th>
              <th scope="col">Precision@5</th>
              <th scope="col">Recall@5</th>
              <th scope="col">MRR</th>
              <th scope="col">Trung bình (ms)</th>
            </tr>
          </thead>
          <tbody>
            {report.summary.map(row => (
              <tr key={row.method}>
                <th scope="row">{METHODS[row.method].name}</th>
                <td>{row.hits}/{total}</td>
                <td className="bench-table-hit">{percentage.format(row.hit_at_5)}</td>
                <td>{percentage.format(row.precision_at_5)}</td>
                <td>{percentage.format(row.recall_at_5)}</td>
                <td>{score.format(row.mrr)}</td>
                <td>{milliseconds.format(row.mean_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function QueryRun({ run, query, captions, topK }: { run: Run; query: Query; captions: Captions; topK: number }) {
  const method = METHODS[run.method];
  const bestRank = Object.values(run.relevant_ranks).reduce<number>(
    (best, rank) => Math.min(best, rank ?? Infinity), Infinity,
  );
  return (
    <section className="pipeline-results" aria-labelledby={`bench-run-${run.method}`}>
      <div className="bench-run-head">
        <h3 id={`bench-run-${run.method}`}>{method.name}</h3>
        <div className="bench-run-stats">
          <strong className={`bench-hit${run.hit_at_5 ? " bench-hit--matched" : ""}`}>
            Hit@5 = {run.hit_at_5} · {run.hit_at_5 ? "Đạt" : "Không đạt"}
          </strong>
          <span>P@5: {percentage.format(run.precision_at_5)}</span>
          <span>R@5: {percentage.format(run.recall_at_5)}</span>
          <span>RR: {score.format(run.reciprocal_rank)}</span>
          <span>Ảnh đúng cao nhất: {Number.isFinite(bestRank) ? `#${bestRank}` : "không được xếp hạng"}</span>
          <span>Trung vị: {milliseconds.format(run.latency_ms)} ms</span>
        </div>
      </div>
      {run.results.length > 0 ? (
        <ol className="result-grid" role="list" aria-label={`Xếp hạng ${method.name}`}>
          {run.results.slice(0, topK).map(({ image_id: id, score: value }, index) => {
            const matched = query.relevant_ids.includes(id);
            return (
              <li className={`result-card${matched ? " bench-result--matched" : ""}`} key={id}>
                <Photo id={id} caption={captions[id]} />
                <div className="result-meta">
                  <div className="result-order"><strong>#{index + 1}</strong><span>{id}</span></div>
                  <div className="bench-result-score">{method.score}: <strong>{score.format(value)}</strong></div>
                  {matched && <span className="bench-match-label">Ảnh đúng</span>}
                </div>
              </li>
            );
          })}
        </ol>
      ) : <p className="notice">Phương pháp này không trả về ảnh nào.</p>}
    </section>
  );
}

function QueryBreakdown({ report }: { report: Report }) {
  const [queryId, setQueryId] = useState(report.queries[0].id);
  const query = report.queries.find(item => item.id === queryId)!;

  return (
    <section className="bench-section" aria-labelledby="bench-query-title">
      <h2 id="bench-query-title">Per Query Breakdown</h2>
      <div className="bench-query-picker">
        <label htmlFor="bench-query">Chọn truy vấn</label>
        <select id="bench-query" value={query.id} onChange={event => setQueryId(event.target.value)} aria-controls="bench-query-content">
          {report.queries.map(item => <option key={item.id} value={item.id} lang="en">{item.id}: {item.query}</option>)}
        </select>
      </div>
      <div id="bench-query-content">
        <p className="bench-query-text" lang="en">{query.query}</p>
        <p className="bench-note"><strong>Tiêu chí:</strong> {query.criteria}</p>
        <h3 className="bench-answers-title">Ảnh đúng ({query.relevant_ids.length})</h3>
        <ul className="bench-answers" role="list" aria-label="Ảnh đúng theo bộ đáp án">
          {query.relevant_ids.map(id => (
            <li className="result-card" key={id}>
              <Photo id={id} caption={report.captions[id]} />
              <div className="result-meta">{id}</div>
            </li>
          ))}
        </ul>
        {query.runs.map(run => <QueryRun key={run.method} run={run} query={query} captions={report.captions} topK={report.top_k} />)}
      </div>
    </section>
  );
}

function KeywordEvidence({ query, run, first }: { query: Query; run: Run; first?: string }) {
  const overlaps = run.keyword_overlap;
  const ids = first === undefined ? query.relevant_ids : [first, ...query.relevant_ids];
  return (
    <div className="bench-evidence">
      <p>Đối chiếu từ/cụm từ trùng giữa bản tiếng Anh của truy vấn và mô tả ảnh:</p>
      <dl>
        {ids.map(id => {
          const terms = overlaps?.[id];
          return (
            <div key={id}>
              <dt>{id} ({id === first ? "ảnh sai" : "ảnh đúng"})</dt>
              <dd>{terms === undefined ? "Không có dữ liệu" : terms.length ? terms.map(term => `“${term}”`).join(", ") : "Không có mục trùng"}</dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}

function FusionEvidence({ query, best, first }: { query: Query; best?: string; first?: string }) {
  return (
    <div className="bench-evidence">
      <p>Thứ hạng trong hai danh sách đầu vào của RRF:</p>
      <dl>
        {FUSION_INPUTS.map(method => {
          const upstream = query.runs.find(run => run.method === method);
          if (!upstream) return null;
          const relevantRank = best === undefined ? undefined : upstream.relevant_ranks[best];
          const wrongIndex = first === undefined ? -1 : upstream.results.findIndex(result => result.image_id === first);
          return (
            <div key={method}>
              <dt>{METHODS[method].name}</dt>
              <dd>
                {best !== undefined && <span>{best}: {relevantRank === null ? "không được xếp hạng" : relevantRank === undefined ? "không có dữ liệu" : `#${relevantRank}`}</span>}
                {first !== undefined && <span>{first}: {wrongIndex < 0 ? "ngoài 5 kết quả đầu đã lưu" : `#${wrongIndex + 1}`}</span>}
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}

function Miss({ query, run, captions, observations }: {
  query: Query; run: Run; captions: Captions; observations: Report["observations"];
}) {
  const first = run.results[0]?.image_id;
  let best: { id: string; rank: number } | undefined;
  for (const id of query.relevant_ids) {
    const rank = run.relevant_ranks[id];
    if (rank != null && (!best || rank < best.rank)) best = { id, rank };
  }
  const reviewed = first !== undefined && best ? observations[`${query.id}:${run.method}:${first}:${best.id}`] : undefined;
  const explanation = run.method === "keyword"
    ? best
      ? "BM25 xếp mô tả của các ảnh sai lên trước. Các từ trùng bên dưới cho thấy vì sao khớp từ không đồng nghĩa với khớp cả tình huống."
      : "Không mô tả nào của ảnh đúng có từ hoặc cặp từ trùng truy vấn, nên BM25 không đưa ảnh đúng vào danh sách."
    : run.method === "cross_modal"
      ? "SigLIP 2 ưu tiên các ảnh khác theo điểm tương đồng ảnh–truy vấn. So ảnh đứng đầu với tiêu chí để thấy chi tiết bị nhầm hoặc bỏ qua."
      : run.method === "dense"
        ? "MiniLM xếp ảnh bằng độ tương đồng giữa câu truy vấn và mô tả BLIP. So mô tả của ảnh đứng đầu với tiêu chí để xem chi tiết nào bị bỏ sót."
        : "Tổng điểm RRF từ hai bảng xếp hạng không đủ đưa ảnh đúng vào top 5. Đối chiếu hai đầu vào bên dưới.";

  return (
    <div className="bench-miss">
      <h4>{METHODS[run.method].name} <span className="bench-hit">Hit@5 = 0</span></h4>
      <div className="bench-miss-evidence">
        {first !== undefined ? (
          <figure className="bench-wrong-photo">
            <Photo id={first} />
            <figcaption>
              <strong>Ảnh sai đứng đầu: {first}</strong>
              <p lang="en">{captions[first]}</p>
            </figcaption>
          </figure>
        ) : <p className="bench-note">Không có ảnh trả về để đối chiếu.</p>}
        <div>
          <p><strong>Ảnh đúng xếp cao nhất:</strong> {best ? `${best.id} ở hạng #${best.rank}` : "Không có ảnh đúng trong toàn bộ danh sách trả về"}.</p>
          <p className="bench-note">{reviewed ?? explanation}</p>
          {run.method === "keyword" && <KeywordEvidence query={query} run={run} first={first} />}
          {run.method === "cross_dense" && (best || first !== undefined) && <FusionEvidence query={query} best={best?.id} first={first} />}
        </div>
      </div>
    </div>
  );
}

function ErrorAnalysis({ report }: { report: Report }) {
  const missed = report.queries.filter(query => query.runs.some(run => run.hit_at_5 === 0));
  return (
    <section className="bench-section" aria-labelledby="bench-errors-title">
      <h2 id="bench-errors-title">Error Analysis</h2>
      {missed.length ? (
        <>
          <p className="bench-intro">Các trường hợp Hit@5 = 0. Thứ hạng, mô tả và từ trùng là bằng chứng quan sát được, không chứng minh nguyên nhân khiến phương pháp xếp sai.</p>
          {missed.map(query => (
            <section className="bench-missed-query" key={query.id} aria-labelledby={`bench-miss-${query.id}`}>
              <h3 id={`bench-miss-${query.id}`} lang="en"><span>{query.id}</span> {query.query}</h3>
              <p className="bench-note"><strong>Tiêu chí:</strong> {query.criteria}</p>
              {query.runs.map(run => run.hit_at_5 === 0 && (
                <Miss key={run.method} query={query} run={run} captions={report.captions} observations={report.observations} />
              ))}
            </section>
          ))}
        </>
      ) : <p className="notice bench-status">Mọi phương pháp đều tìm được ít nhất một ảnh đúng trong 5 kết quả đầu cho từng truy vấn.</p>}
    </section>
  );
}

export function Benchmark() {
  const [state, setState] = useState<ReportState>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    loadReport(signal).then(
      next => { if (!signal.aborted) setState(next); },
      () => { if (!signal.aborted) setState({ status: "error" }); },
    );
    return () => controller.abort();
  }, [attempt]);

  function retry() {
    setState({ status: "loading" });
    setAttempt(current => current + 1);
  }

  return (
    <div className="benchmark">
      <section aria-labelledby="bench-preview-title">
        <h1 id="bench-preview-title" className="bench-title">Benchmark Preview</h1>
        {state.status === "ready" ? <Preview report={state.report} /> : state.status === "loading" ? (
          <p className="notice bench-status" role="status">Đang tải báo cáo đánh giá…</p>
        ) : (
          <div className="notice bench-status bench-status--error">
            <p role="alert">{messages[state.status]}</p>
            <button className="bench-retry" type="button" onClick={retry}>Thử lại</button>
          </div>
        )}
      </section>
      {state.status === "ready" && <>
        <QueryBreakdown report={state.report} />
      </>}
    </div>
  );
}
