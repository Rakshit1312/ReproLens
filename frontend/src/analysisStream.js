// The live analysis pipeline: reading the API's streamed steps and the order
// in which the dashboard shows them.

// Every stage the API reports, in the order it runs ("local" only when
// "Compare with this computer" is ticked).
export const PIPELINE_STEPS = [
  { id: "resolve", title: "Resolve repository", what: "Find the folder, demo or clone the GitHub repository" },
  { id: "dev_fingerprint", title: "Development fingerprint", what: "Read pyproject.toml, package.json, .nvmrc, Dockerfile, requirements.txt" },
  { id: "ci_fingerprint", title: "CI fingerprint", what: "Read the GitHub Actions workflows: runtimes, runners, environment" },
  { id: "local", title: "This computer", what: "Observe this machine's OS and installed runtimes" },
  { id: "compare", title: "Compare and check compatibility", what: "Mismatch and compatibility per family; unknown stays unknown" },
  { id: "predict", title: "Risk prediction (prototype model)", what: "Logistic Regression on the ten benchmark features" },
  { id: "retrieve", title: "Evidence retrieval (RAG)", what: "Find the repository files that support the result" },
  { id: "llm", title: "AI explanation and claim validation", what: "The model writes claims; the validator checks each one" },
  { id: "sourcegraph", title: "Sourcegraph public code search", what: "How other open-source projects declare the same thing" },
  { id: "gate", title: "CI gate (deterministic rule)", what: "Fail only when a CI version breaks a declared requirement" },
];

export function plannedSteps(request) {
  return PIPELINE_STEPS.filter((step) => step.id !== "local" || request?.local);
}

// Apply one streamed step record to the list shown on screen.
export function applyStep(steps, record) {
  const next = steps.filter((step) => step.id !== record.id);
  const index = steps.findIndex((step) => step.id === record.id);
  const merged = { ...(index >= 0 ? steps[index] : {}), ...record };
  if (index >= 0) {
    next.splice(index, 0, merged);
  } else {
    next.push(merged);
  }
  return next;
}

// Read a newline-delimited JSON response, calling onLine for each object.
export async function readNdjson(response, onLine) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) {
        onLine(JSON.parse(line));
      }
      newline = buffer.indexOf("\n");
    }
    if (done) {
      break;
    }
  }
  if (buffer.trim()) {
    onLine(JSON.parse(buffer.trim()));
  }
}

export function formatDuration(ms) {
  if (ms === undefined || ms === null) {
    return "";
  }
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}
