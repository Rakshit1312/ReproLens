// What the dashboard asks the API to analyse, and how results are labelled.

// Opens on a built-in demo repository with a real finding, so the dashboard
// shows a failing gate without any input. "." analyses ReproLens itself.
export const DEFAULT_TARGET = {
  repository: "demo:python-version-mismatch",
  question: "Does the CI Python version satisfy requires-python?",
  sourcegraph: true,
  // Use the machine running the API as the development environment.
  local: false,
};

export function isDemoSpec(repository) {
  return /^demo:/i.test(String(repository ?? "").trim());
}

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
    local: Boolean(target?.local),
  };
}

export function isGithubUrl(repository) {
  return /^(https?:\/\/)?(www\.)?github\.com\/[^/\s]+\/[^/\s]+\/?$/i.test(
    String(repository ?? "").trim()
  );
}

export function repositoryLabel(analysis) {
  if (isDemoSpec(analysis?.requested_repository)) {
    return `demo · ${analysis.requested_repository.trim().slice(5)}`;
  }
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
    question: params.has("q") ? params.get("q") : DEFAULT_TARGET.question,
    sourcegraph: params.has("sg")
      ? params.get("sg") === "1"
      : DEFAULT_TARGET.sourcegraph,
    local: params.get("local") === "1",
  };
}

export function searchFromTarget(target) {
  const params = new URLSearchParams();
  const body = buildAnalyzeBody(target, false);
  if (body.repository !== DEFAULT_TARGET.repository) {
    params.set("repo", body.repository);
  }
  if ((body.question || "") !== DEFAULT_TARGET.question) {
    params.set("q", body.question || "");
  }
  if (body.sourcegraph !== DEFAULT_TARGET.sourcegraph) {
    params.set("sg", body.sourcegraph ? "1" : "0");
  }
  if (body.local) {
    params.set("local", "1");
  }
  const query = params.toString();
  return query ? `?${query}` : "";
}
