import {
  ArrowRightIcon, ArrowUpRightIcon, GitMergeIcon, ImageSquareIcon,
  MagnifyingGlassIcon, SoccerBallIcon, TextAaIcon, WarningCircleIcon,
} from "@phosphor-icons/react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { getBenchmarkQueries, getGalleryImages, getMethods, searchImages, type BenchmarkQuery, type GalleryImage, type PipelineId, type SearchImage, type SearchOutput } from "./api";
import { Benchmark } from "./Benchmark";

const PIPELINES = [
  { id: "cross_modal", name: "Cross-modal", detail: "SigLIP 2 · Ảnh và văn bản", Icon: ImageSquareIcon },
  { id: "keyword", name: "keyword", detail: "BM25 · Mô tả tiếng Anh", Icon: MagnifyingGlassIcon },
  { id: "dense", name: "Dense vector", detail: "MiniLM · Mô tả tiếng Anh", Icon: TextAaIcon },
  { id: "cross_dense", name: "Cross + Dense", detail: "Ảnh + mô tả · RRF 1:1", Icon: GitMergeIcon },
] as const;

const COVER_SOURCE = "https://commons.wikimedia.org/wiki/File:Belgium_goalkeeper_Thibaut_Courtois_making_a_save_during_the_match_against_Brazil,_6_July_2018.jpg";
const VIEWS = [
  { id: "search", label: "Tìm ảnh" },
  { id: "benchmark", label: "Benchmark" },
  { id: "gallery", label: "Gallery" },
] as const;

function viewFromHash() {
  const id = window.location.hash.slice(1);
  return VIEWS.find(view => view.id === id)?.id ?? "search";
}

type Catalog<T> = { status: "loading" | "error" } | { status: "ready"; items: T[] };
type Panel = { status: "loading" } | { status: "ready"; output: SearchOutput } | { status: "error"; reason: string };
type SearchRun = { query: string; panels: { method: (typeof PIPELINES)[number]; panel: Panel }[] };

function ImageCard({ image }: { image: GalleryImage | SearchImage }) {
  const ranked = "rank" in image;
  return (
    <li className="result-card">
      <a className="result-image" href={image.image_url} target="_blank" rel="noreferrer"
        aria-label={`Mở ảnh ${image.image_id} ở tab mới`}>
        <img src={image.image_url} alt={image.caption_en} lang="en" decoding="async" loading={ranked ? undefined : "lazy"} />
      </a>
      <div className="result-meta">
        <div className="result-order">
          {ranked ? (
            <>
              <strong>#{image.rank.toString().padStart(2, "0")}</strong>
              <span>{image.image_id}</span>
              <span className="result-score">Điểm <strong>{image.score.toFixed(3)}</strong></span>
            </>
          ) : <strong>{image.image_id}</strong>}
        </div>
        <p className="result-caption" lang="en">{image.caption_en}</p>
        <p className="credit">
          <a href={image.source_url} target="_blank" rel="noreferrer" title={image.author}>{image.author}</a>
          <span aria-hidden="true"> · </span>
          {image.license_url
            ? <a href={image.license_url} target="_blank" rel="noreferrer">{image.license}</a>
            : image.license}
        </p>
      </div>
    </li>
  );
}

function ResultPanel({ method, panel }: { method: (typeof PIPELINES)[number]; panel: Panel }) {
  const { Icon, name, id } = method;
  const summary = panel.status === "loading" ? "Đang tìm ảnh…" : panel.status === "error" ? "Không thành công" : `${panel.output.results.length} ảnh`;
  return (
    <section className="pipeline-results" aria-labelledby={`results-${id}`} aria-busy={panel.status === "loading"}>
      <div className="pipeline-results-head">
        <h3 id={`results-${id}`}><Icon size={20} aria-hidden="true" />{name}</h3>
        <span role="status">{summary}</span>
      </div>
      {panel.status === "loading" && (
        <div className="result-grid" aria-hidden="true">
          {Array.from({ length: 5 }, (_, index) => <div key={index} className="skeleton" />)}
        </div>
      )}
      {panel.status === "error" && (
        <p className="notice" role="alert"><WarningCircleIcon size={20} aria-hidden="true" />{panel.reason} Bạn có thể tìm lại.</p>
      )}
      {panel.status === "ready" && (panel.output.results.length ? (
        <ol className="result-grid" aria-label={`Xếp hạng ${name}`}>
          {panel.output.results.map(image => <ImageCard key={image.image_id} image={image} />)}
        </ol>
      ) : <p className="notice">Không tìm thấy ảnh. Hãy thử mô tả khác.</p>)}
    </section>
  );
}

function Gallery() {
  const [catalog, setCatalog] = useState<Catalog<GalleryImage>>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getGalleryImages(controller.signal).then(
      items => { if (!controller.signal.aborted) setCatalog({ status: "ready", items }); },
      () => { if (!controller.signal.aborted) setCatalog({ status: "error" }); },
    );
    return () => controller.abort();
  }, [attempt]);

  return (
    <section className="gallery" aria-labelledby="gallery-title" aria-busy={catalog.status === "loading"}>
      <h1 id="gallery-title">Gallery</h1>
      {catalog.status === "loading" && <p className="notice" role="status">Đang tải thư viện ảnh…</p>}
      {catalog.status === "error" && (
        <div className="notice connection-error" role="alert">
          <WarningCircleIcon size={20} aria-hidden="true" />
          <span>Không tải được thư viện ảnh.</span>
          <button type="button" onClick={() => { setCatalog({ status: "loading" }); setAttempt(n => n + 1); }}>Thử lại</button>
        </div>
      )}
      {catalog.status === "ready" && (
        <>
          <p className="gallery-summary">{catalog.items.length} ảnh trong bộ tìm kiếm. Chọn ảnh để mở kích thước đầy đủ.</p>
          <ul className="result-grid" aria-label="Toàn bộ ảnh trong bộ tìm kiếm">
            {catalog.items.map(image => <ImageCard key={image.image_id} image={image} />)}
          </ul>
        </>
      )}
    </section>
  );
}

export function App() {
  const [view, setView] = useState(viewFromHash);
  const [catalog, setCatalog] = useState<Catalog<string>>({ status: "loading" });
  const [queryCatalog, setQueryCatalog] = useState<Catalog<BenchmarkQuery>>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<PipelineId[]>(["cross_modal"]);
  const [run, setRun] = useState<SearchRun | null>(null);
  const resultsHeading = useRef<HTMLHeadingElement>(null);
  const pending = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getMethods(controller.signal).then(
      items => { if (!controller.signal.aborted) setCatalog({ status: "ready", items }); },
      () => { if (!controller.signal.aborted) setCatalog({ status: "error" }); },
    );
    getBenchmarkQueries(controller.signal).then(
      items => { if (!controller.signal.aborted) setQueryCatalog({ status: "ready", items }); },
      () => { if (!controller.signal.aborted) setQueryCatalog({ status: "error" }); },
    );
    return () => controller.abort();
  }, [attempt]);

  useEffect(() => () => pending.current?.abort(), []);

  useEffect(() => {
    const syncTab = () => setView(viewFromHash());
    window.addEventListener("hashchange", syncTab);
    return () => window.removeEventListener("hashchange", syncTab);
  }, []);

  const available = catalog.status === "ready" ? catalog.items : [];
  const benchmarkQueries = queryCatalog.status === "ready" ? queryCatalog.items : [];
  const requested = PIPELINES.filter(method => available.includes(method.id) && selected.includes(method.id));
  const hasMethods = PIPELINES.some(method => available.includes(method.id));
  const connection = catalog.status === "ready" ? "API đã kết nối" : catalog.status === "error" ? "API chưa kết nối" : "Đang kết nối API";

  const loadError = catalog.status === "error" ? "Không kết nối được với API. Kiểm tra FastAPI ở cổng 8000."
    : queryCatalog.status === "error" ? "Không tải được truy vấn benchmark." : null;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const term = query.trim();
    if (!term || !requested.length) return;
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setRun({ query: term, panels: requested.map(method => ({ method, panel: { status: "loading" } })) });
    requestAnimationFrame(() => {
      if (controller.signal.aborted) return;
      resultsHeading.current?.focus({ preventScroll: true });
      resultsHeading.current?.scrollIntoView({ block: "start" });
    });

    function complete(id: PipelineId, panel: Panel) {
      if (controller.signal.aborted) return;
      setRun(current => current && ({
        ...current,
        panels: current.panels.map(entry => entry.method.id === id ? { ...entry, panel } : entry),
      }));
    }

    for (const { id } of requested) {
      searchImages(term, id, controller.signal).then(
        output => complete(id, { status: "ready", output }),
        error => complete(id, {
          status: "error",
          reason: error instanceof TypeError ? "Không kết nối được với máy chủ."
            : error instanceof Error ? error.message : "Máy chủ không trả kết quả.",
        }),
      );
    }
  }

  return (
    <>
      <header className="site-header">
        <div className="wrap header-inner">
          <a className="brand" href="/" aria-label="Foot Moment, trang chủ">
            <span className="brand-icon"><SoccerBallIcon weight="bold" size={23} aria-hidden="true" /></span>
            <span>Foot<span className="brand-accent">Moment</span></span>
          </a>
          <nav className="site-tabs" aria-label="Chế độ">
            {VIEWS.map(({ id, label }) => (
              <a key={id} href={`#${id}`} aria-current={view === id ? "page" : undefined}>{label}</a>
            ))}
          </nav>
          <span className={`connection connection--${catalog.status}`} role="status"><i aria-hidden="true" />{connection}</span>
        </div>
      </header>

      <main className="wrap">
        {view === "benchmark" ? <Benchmark /> : view === "gallery" ? <Gallery /> : <>
        <section className="hero" aria-labelledby="page-title">
          <div className="hero-copy">
            <p className="eyebrow">Kho ảnh bóng đá · CS336</p>
            <h1 id="page-title">Tìm ảnh<br /><em>bóng đá.</em></h1>
          </div>
          <figure className="hero-figure">
            <div className="hero-media">
              {catalog.status !== "error" && <img src="/images/F001.jpg" alt="Thủ môn Thibaut Courtois bay người cản bóng" fetchPriority="high" />}
            </div>
            <figcaption>
              <span>F001 <span className="separator">/</span> Pha cứu thua</span>
              <span className="hero-credit">
                <a href={COVER_SOURCE} target="_blank" rel="noreferrer">Эдгар Брещанов <ArrowUpRightIcon size={12} aria-hidden="true" /></a>
                <a href="https://creativecommons.org/licenses/by-sa/3.0/" target="_blank" rel="noreferrer">CC BY-SA 3.0</a>
              </span>
            </figcaption>
          </figure>
        </section>

        <form className="search-form" onSubmit={submit}>
          <label className="field-title" htmlFor="query">Bạn muốn tìm pha bóng nào?</label>
          <div className="query-row">
            <div className="query-field">
              <MagnifyingGlassIcon size={22} aria-hidden="true" />
              <input id="query" type="search" lang="en" value={query} onChange={event => setQuery(event.currentTarget.value)}
                placeholder="e.g. A goalkeeper dives to save the ball" maxLength={500} required />
            </div>
            <button type="submit" className="find-button" disabled={!query.trim() || !requested.length}>
              Tìm ảnh <ArrowRightIcon weight="bold" size={18} aria-hidden="true" />
            </button>
          </div>
          <label className="benchmark-picker">
            <span>Truy vấn benchmark</span>
            <select disabled={!benchmarkQueries.length}
              value={benchmarkQueries.find(option => option.query === query)?.id ?? ""}
              onChange={event => {
                const option = benchmarkQueries.find(item => item.id === event.currentTarget.value);
                if (option) setQuery(option.query);
              }}>
              <option value="" disabled>{queryCatalog.status === "loading" ? "Đang tải…" : "Chọn một truy vấn"}</option>
              {benchmarkQueries.map(({ id, query }) => <option key={id} value={id} lang="en">{id} · {query}</option>)}
            </select>
          </label>

          <fieldset className="methods" aria-describedby="method-hint">
            <legend>Pipeline tìm kiếm</legend>
            <div className="method-grid">
              {PIPELINES.map(({ id, name, detail, Icon }) => {
                const canSelect = available.includes(id);
                const unsupported = catalog.status === "ready" && !canSelect;
                return (
                  <label key={id} className="method-option">
                    <input type="checkbox" checked={canSelect && selected.includes(id)} disabled={!canSelect}
                      onChange={event => {
                        const checked = event.currentTarget.checked;
                        setSelected(previous => checked ? [...previous, id] : previous.filter(method => method !== id));
                      }}
                      aria-label={name} aria-describedby={`method-${id}${unsupported ? ` state-${id}` : ""}`} />
                    <Icon size={22} aria-hidden="true" />
                    <span className="method-copy"><strong>{name}</strong><span id={`method-${id}`}>{detail}</span></span>
                    {unsupported && <span id={`state-${id}`} className="method-state">Chưa hỗ trợ</span>}
                  </label>
                );
              })}
            </div>
          </fieldset>
          {loadError && (
            <div className="notice connection-error" role="alert">
              <WarningCircleIcon size={20} aria-hidden="true" />
              <span>{loadError}</span>
              <button type="button" onClick={() => {
                if (catalog.status === "error") setCatalog({ status: "loading" });
                if (queryCatalog.status === "error") setQueryCatalog({ status: "loading" });
                setAttempt(n => n + 1);
              }}>Thử lại</button>
            </div>
          )}
        </form>

        <section className="results" aria-labelledby="results-title">
          <h2 id="results-title" ref={resultsHeading} tabIndex={-1}>Kết quả tìm kiếm</h2>
          {run ? (
            <>
              {run.panels.map(({ method, panel }) => (
                <ResultPanel key={method.id} method={method} panel={panel} />
              ))}
            </>
          ) : (
            <div className="empty-results">
              <ImageSquareIcon size={27} aria-hidden="true" />
              <div><p>Chưa có kết quả</p><span>Nhập mô tả, chọn pipeline rồi bấm Tìm ảnh.</span></div>
            </div>
          )}
        </section>
        </>}
      </main>
      <footer className="wrap site-footer"><span>Foot Moment</span><span>CS336 · Truy xuất thông tin đa phương tiện</span></footer>
    </>
  );
}
