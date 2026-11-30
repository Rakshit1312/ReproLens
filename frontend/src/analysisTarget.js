// What the dashboard asks the API to analyse, and how results are labelled.

export const DEFAULT_TARGET = {
  repository: ".",
  question: "",
  sourcegraph: false,
};

export const EXAMPLE_REPOSITORIES = [
  { label: "This project", repository: "." },
  { label: "pallets/flask", repository: "https://github.com/pallets/flask" },
  { label: "psf/requests", repository: "https://github.com/psf/requests" },
];

export function buildAnalyzeBody(target, llm) {
  const repository = String(target?.repository ?? "").trim() || ".";
  const question = String(target?.question ?? "").trim();
  return {
    repository,
    question: question || null,
    top_k: 5,
    sourcegraph: Boolean(target?.sourcegraph),
    llm: Boolean(llm),
  };
}

export function isGithubUrl(repository) {
  return /^(https?:\/\/)?(www\.)?github\.com\/[^/\s]+\/[^/\s]+\/?$/i.test(
    String(repository ?? "").trim()
  );
}

export function repositoryLabel(analysis) {
  const url = analysis?.repository_url;
  if (url) {
    return url.replace(/^https:\/\/github\.com\//, "");
  }
  const parts = String(analysis?.repository ?? "")
    .split(/[\\/]/)
    .filter(Boolean);
  return parts[parts.length - 1] || "repository";
}

export async function apiErrorMessage(response, label) {
  let detail = "";
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") {
      detail = body.detail;
    }
  } catch {
    // Not a JSON error body; fall back to the status code.
  }
  return detail
    ? `${label}: ${detail}`
    : `${label} returned HTTP ${response.status}`;
}

export function friendlyError(error) {
  if (error instanceof TypeError) {
    return "Cannot reach the ReproLens API on 127.0.0.1:8000. Start it with scripts/start-api.ps1 (or python -m uvicorn api.app:app --port 8000).";
  }
  return error?.message || "The request failed.";
}

export function describeViolation(violation) {
  const runtime = String(violation?.runtime ?? "runtime");
  const name = runtime.charAt(0).toUpperCase() + runtime.slice(1);
  const source = violation?.requirement_source
    ? ` (${violation.requirement_source})`
    : "";
  const values = (violation?.violating || []).join(", ") || "a CI value";
  return `${name} requirement ${violation?.requirement ?? "?"}${source} is violated by CI ${values}`;
}

// Shareable links: ?repo=...&q=...&sg=1 open the dashboard on that analysis.
export function targetFromSearch(search) {
  const params = new URLSearchParams(search || "");
  return {
    repository: params.get("repo") || DEFAULT_TARGET.repository,
    question: params.get("q") || "",
    sourcegraph: params.get("sg") === "1",
  };
}

export function searchFromTarget(target) {
  const params = new URLSearchParams();
  const body = buildAnalyzeBody(target, false);
  if (body.repository !== DEFAULT_TARGET.repository) {
    params.set("repo", body.repository);
  }
  if (body.question) {
    params.set("q", body.question);
  }
  if (body.sourcegraph) {
    params.set("sg", "1");
  }
  const query = params.toString();
  return query ? `?${query}` : "";
}
