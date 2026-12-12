export type PipelineId = "cross_modal" | "keyword" | "dense" | "cross_dense";

export interface BenchmarkQuery {
  id: string;
  query: string;
}

export interface GalleryImage {
  image_id: string;
  image_url: string;
  caption_en: string;
  source_url: string;
  author: string;
  license: string;
  license_url: string | null;
}

export interface SearchImage extends GalleryImage {
  rank: number;
  score: number;
}

export async function getGalleryImages(signal: AbortSignal): Promise<GalleryImage[]> {
  const response = await fetch("/api/gallery", { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

export interface SearchOutput {
  results: SearchImage[];
}

export async function getMethods(signal: AbortSignal): Promise<string[]> {
  const response = await fetch("/api/methods", { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return (await response.json()).methods;
}

export async function getBenchmarkQueries(signal: AbortSignal): Promise<BenchmarkQuery[]> {
  const response = await fetch("/api/benchmark/queries", { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

export async function searchImages(
  query: string, method: PipelineId, signal: AbortSignal,
): Promise<SearchOutput> {
  const response = await fetch("/api/search", {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, method, top_k: 5 }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : `Yêu cầu thất bại (HTTP ${response.status}).`);
  }
  return response.json();
}
