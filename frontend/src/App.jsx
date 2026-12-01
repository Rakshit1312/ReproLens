import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  BookOpen,
  Box,
  CheckCircle2,
  ChevronRight,
  CircleDot,
  Cpu,
  Database,
  ExternalLink,
  FileCode2,
  GitBranch,
  GitCommitHorizontal,
  Layers3,
  LayoutDashboard,
  Network,
  RefreshCw,
  Play,
  Rocket,
  Search,
  Server,
  ShieldCheck,
  Sparkles,
  Terminal,
  Workflow,
  XCircle,
  Zap,
} from "lucide-react";

import { CompatibilityStatus } from "./CompatibilityStatus.js";
import {
  PIPELINE_STEPS,
  applyStep,
  formatDuration,
  plannedSteps,
  readNdjson,
} from "./analysisStream.js";
import {
  DEFAULT_TARGET,
  EXAMPLE_REPOSITORIES,
  apiErrorMessage,
  buildAnalyzeBody,
  describeViolation,
  developmentFacts,
  hasNoCi,
  friendlyError,
  isGithubUrl,
  repositoryLabel,
  searchFromTarget,
  targetFromSearch,
} from "./analysisTarget.js";
import {
  buildRuntimeComparisonRows,
  compatibilityStatuses,
} from "./runtimeComparison.js";

const API = "/api";

// Static deployment (GitHub Pages): read the analysis CI generated for the
// deployed commit instead of calling the API.
const STATIC_DATA = import.meta.env.VITE_STATIC_DATA === "true";

// The analysis to open with: from the page URL in live mode (shareable links).
const INITIAL_TARGET = STATIC_DATA
  ? DEFAULT_TARGET
  : targetFromSearch(window.location.search);
const DATA_BASE = `${import.meta.env.BASE_URL}data`;

async function fetchJson(url, label) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${label} returned ${response.status}`);
  }
  return response.json();
}

async function fetchStaticData(llm) {
  const meta = await fetchJson(`${DATA_BASE}/meta.json`, "Snapshot metadata").catch(
    () => null
  );
  if (llm && !meta?.llm_snapshot) {
    throw new Error(
      "No LLM explanation was generated for this deployment."
    );
  }
  const [analysisData, modelsData] = await Promise.all([
    fetchJson(
      `${DATA_BASE}/${llm ? "analysis-llm.json" : "analysis.json"}`,
      "Analysis snapshot"
    ),
    fetchJson(`${DATA_BASE}/models.json`, "Models snapshot"),
  ]);
  return { analysisData, modelsData, meta };
}

const NAV = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "analysis", label: "Analysis", icon: Activity },
  { id: "models", label: "Models", icon: BarChart3 },
  { id: "evidence", label: "Evidence", icon: BookOpen },
  { id: "ci", label: "CI Runs", icon: Workflow },
  { id: "pipeline", label: "CI/CD Pipeline", icon: Rocket },
];

const SECONDARY = [
  { id: "prediction", label: "Prediction", icon: Sparkles },
  { id: "retrieval", label: "Retrieval", icon: Search },
  { id: "developer", label: "Developer Tools", icon: Terminal },
];

function featureLabel(name) {
  const text = name.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// A compatibility feature as [text, tone] for the Prediction page.
function describeFeature(name, value) {
  if (value === null || value === undefined) {
    return ["unknown (no evidence)", "unknown"];
  }
  if (name.endsWith("_requirement_violation")) {
    return value === 1 ? ["VIOLATED", "bad"] : ["satisfied", "good"];
  }
  if (name.endsWith("_match")) {
    return value === 1 ? ["match", "good"] : ["DIFFERS", "warn"];
  }
  if (name.endsWith("_declared")) {
    return value === 1 ? ["declared", "good"] : ["not declared", "unknown"];
  }
  if (name.endsWith("_major_difference")) {
    return value === 0
      ? ["0 (same major version)", "good"]
      : [`${value} major version(s) apart`, "warn"];
  }
  return [String(value), ""];
}

function formatPercent(value) {
  if (
    value === undefined ||
    value === null ||
    Number.isNaN(Number(value))
  ) {
    return "—";
  }

  return `${Math.round(Number(value) * 100)}%`;
}

function riskLabel(score) {
  if (score >= 0.7) return "HIGH";
  if (score >= 0.45) return "MEDIUM";
  return "LOW";
}

function riskClass(score) {
  if (score >= 0.7) return "risk-high";
  if (score >= 0.45) return "risk-medium";
  return "risk-low";
}

/*
 * The backend fingerprints are nested objects:
 *
 * {
 *   python: {
 *     value: "3.11",
 *     evidence: [...]
 *   }
 * }
 *
 * These helpers make the frontend display the actual value
 * instead of rendering "[object Object]".
 */

function unwrapValue(value, fallback = "Not detected") {
  if (value === undefined || value === null || value === "") {
    return fallback;
  }

  if (
    typeof value === "object" &&
    !Array.isArray(value) &&
    Object.prototype.hasOwnProperty.call(value, "value")
  ) {
    return unwrapValue(value.value, fallback);
  }

  if (Array.isArray(value)) {
    return value.length ? value.join(", ") : fallback;
  }

  if (typeof value === "object") {
    return Object.entries(value)
      .map(([key, item]) => {
        const readable = unwrapValue(item, "");
        return readable ? `${key}: ${readable}` : key;
      })
      .join(" · ");
  }

  return String(value);
}

function firstValue(section, keys, fallback = "Not detected") {
  if (!section || typeof section !== "object") {
    return fallback;
  }

  for (const key of keys) {
    if (
      section[key] !== undefined &&
      section[key] !== null &&
      section[key] !== ""
    ) {
      return unwrapValue(section[key], fallback);
    }
  }

  return fallback;
}

function getFingerprintValue(fingerprint, section, keys, fallback) {
  return firstValue(fingerprint?.[section], keys, fallback);
}

function configurationSummary(fingerprint) {
  const names = Object.keys(fingerprint?.configuration || {}).filter(
    (name) => name.startsWith("env:") || name.startsWith("ci_env:")
  );
  return names.length
    ? `${names.length} variable names declared`
    : "Not detected";
}

function MetricCard({
  label,
  value,
  detail,
  icon: Icon,
  tone = "",
}) {
  return (
    <div className={`metric-card ${tone}`}>
      <div className="metric-top">
        <span>{label}</span>
        <Icon size={16} />
      </div>

      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}

function SectionHeader({
  eyebrow,
  title,
  description,
  action,
}) {
  return (
    <div className="section-header">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}

        <h2>{title}</h2>

        {description && <p>{description}</p>}
      </div>

      {action}
    </div>
  );
}

function RiskRing({ score }) {
  const percentage = Math.max(
    0,
    Math.min(100, Math.round(score * 100))
  );

  return (
    <div className="risk-ring-wrap">
      <div
        className={`risk-ring ${riskClass(score)}`}
        style={{
          background: `conic-gradient(currentColor ${percentage}%, rgba(255,255,255,.07) ${percentage}% 100%)`,
        }}
      >
        <div className="risk-ring-inner">
          <strong>{percentage}%</strong>
          <span>risk</span>
        </div>
      </div>

      <div className="risk-ring-copy">
        <span className={`status-pill ${riskClass(score)}`}>
          <CircleDot size={12} />
          {riskLabel(score)} RISK
        </span>

        <p>
          Risk score from the prototype benchmark model;
          not a calibrated probability.
        </p>
      </div>
    </div>
  );
}

// Why a row could not be compared: each check needs evidence on both sides,
// and a repository's files only describe some of them.
const NOT_COMPARED_REASON = {
  "Observed runtime versions":
    "Needs versions that actually run on both sides; CI logs are not read.",
  "Declared runtime versions":
    "Needs a local pin (.python-version, .nvmrc) to compare with CI.",
  "Runtime requirement check":
    "Needs a requirement (requires-python, engines) and a CI version.",
  "Operating system":
    "A repository does not declare the developer's OS. Tick \"Compare with this computer\".",
  "CI runner configuration":
    "CI-only setting: there is no development counterpart.",
  Dependencies:
    "Needs a resolved install (lockfile or install log) on both sides.",
  Configuration:
    "Needs the variables the code reads; only CI's are declared.",
  Resources:
    "Needs resource figures on both sides; CI's are not declared.",
};

function EnvironmentTable({ analysis }) {
  const dev = analysis?.development_fingerprint || {};
  const ci = analysis?.ci_fingerprint || {};
  const features = analysis?.compatibility?.features || {};
  const statuses =
    analysis?.compatibility?.statuses ||
    compatibilityStatuses(features);

  const rows = [
    ...buildRuntimeComparisonRows(dev, ci, features),

    {
      label: "Operating system",
      dev: getFingerprintValue(
        dev,
        "platform",
        ["os", "operating_system"],
        "Not detected"
      ),
      ci: getFingerprintValue(
        ci,
        "platform",
        ["os", "operating_system"],
        "Not detected"
      ),
      status: statuses.os,
    },

    {
      label: "CI runner configuration",
      dev: "No CI runner declaration",
      ci: getFingerprintValue(
        ci,
        "platform",
        ["ci_runner", "runner"],
        "Not declared"
      ),
      status: "unknown",
    },

    {
      label: "Dependencies",
      dev: getFingerprintValue(
        dev,
        "dependencies",
        ["dependency_count", "dependencies", "lockfile_present"],
        "Not detected"
      ),
      ci: getFingerprintValue(
        ci,
        "dependencies",
        ["dependency_count", "dependencies"],
        "Not detected"
      ),
      status: statuses.dependencies,
    },

    {
      label: "Configuration",
      dev: configurationSummary(dev),
      ci: configurationSummary(ci),
      status: statuses.configuration,
    },

    {
      label: "Resources",
      dev: getFingerprintValue(
        dev,
        "resources",
        ["cpu_cores", "cpu", "memory", "resources"],
        "Not detected"
      ) + (dev?.resources?.cpu_cores ? " CPU cores" : ""),
      ci: getFingerprintValue(
        ci,
        "resources",
        ["cpu", "memory", "resources"],
        "Not detected"
      ),
      status: statuses.resources,
    },
  ];

  return (
    <div className="table-shell">
      <div className="env-table-head">
        <span>Signal</span>
        <span>
          {analysis?.development_source === "repository + this computer"
            ? "Development (this computer)"
            : "Development (repository)"}
        </span>
        <span>CI environment</span>
        <span>Result</span>
      </div>

      {rows.map((row) => (
        <div className="env-row" key={row.label}>
          <strong>{row.label}</strong>

          <code>{row.dev}</code>

          <code>{row.ci}</code>

          <span className="env-result">
            <CompatibilityStatus status={row.status} />
            {(row.status === "unknown" || !row.status) &&
              NOT_COMPARED_REASON[row.label] && (
                <small>
                  {/build matrix/.test(String(row.ci))
                    ? "CI takes this version from a build matrix, which ReproLens does not expand yet."
                    : NOT_COMPARED_REASON[row.label]}
                </small>
              )}
          </span>
        </div>
      ))}
    </div>
  );
}

function EvidenceCard({ item, index }) {
  const path =
    item?.path ||
    item?.source ||
    `evidence-${index + 1}`;

  const preview =
    item?.preview ||
    item?.content ||
    item?.text ||
    "Repository context retrieved for the current analysis.";

  const Wrapper = item?.url ? "a" : "div";
  const linkProps = item?.url
    ? { href: item.url, target: "_blank", rel: "noreferrer" }
    : {};

  return (
    <Wrapper className="evidence-card" {...linkProps}>
      <div className="evidence-icon">
        <FileCode2 size={17} />
      </div>

      <div className="evidence-body">
        <div className="evidence-meta">
          <code>
            {item?.repository ? `${item.repository} · ` : ""}
            {path}
          </code>

          <span>
            #{String(index + 1).padStart(2, "0")}
          </span>
        </div>

        <p>{preview}</p>
      </div>

      {item?.url ? (
        <ExternalLink size={15} className="muted-icon" />
      ) : (
        <ChevronRight size={16} className="muted-icon" />
      )}
    </Wrapper>
  );
}

function EmptyState({
  icon: Icon = Database,
  title,
  text,
}) {
  return (
    <div className="empty-state">
      <Icon size={28} />

      <strong>{title}</strong>

      <p>{text}</p>
    </div>
  );
}

export default function App() {
  const [active, setActive] = useState(() => {
    const id = window.location.hash.slice(1);
    return NAV.concat(SECONDARY).some((item) => item.id === id)
      ? id
      : "overview";
  });

  useEffect(() => {
    if (window.location.hash.slice(1) !== active) {
      window.history.replaceState(
        null,
        "",
        `${window.location.pathname}${window.location.search}#${active}`
      );
    }
  }, [active]);

  const [analysis, setAnalysis] = useState(null);

  const [useLlm, setUseLlm] = useState(false);

  const [models, setModels] = useState(null);

  // Only the static snapshot shows a loading screen; the live dashboard
  // opens blank and shows each analysis step as it runs.
  const [loading, setLoading] = useState(STATIC_DATA);

  const [error, setError] = useState("");

  const [refreshing, setRefreshing] = useState(false);

  const [snapshot, setSnapshot] = useState(null);

  // The repository and options of the analysis on screen (target) and the
  // values being edited in the analyse bar (draft).
  const [target, setTarget] = useState(INITIAL_TARGET);

  const [draft, setDraft] = useState(INITIAL_TARGET);

  const [apiStatus, setApiStatus] = useState(null);

  const [lastRun, setLastRun] = useState(null);

  // Built-in demo repositories, each analysed deterministically by the API.
  const [scenarios, setScenarios] = useState(null);

  // The analysis being run: the planned pipeline steps and each step's
  // status, duration and finding as the API reports it.
  const [progress, setProgress] = useState(null);

  // ReproLens's own CI/CD runs and deployments (CI/CD Pipeline page).
  const [pipeline, setPipeline] = useState({ loading: false, data: null });

  // Why the AI explanation for the analysis on screen failed (the verified
  // results stay on screen); empty when it did not fail.
  const [aiError, setAiError] = useState("");

  // Only the latest request may update the page (a slow AI answer for an
  // older repository must not replace a newer analysis).
  const runRef = useRef(0);

  const repoInputRef = useRef(null);

  const fetchStatus = useCallback(async () => {
    if (STATIC_DATA) {
      return null;
    }
    try {
      const response = await fetch(`${API}/status`);
      return response.ok ? await response.json() : null;
    } catch {
      return null;
    }
  }, []);

  const fetchData = useCallback(async (llm, request = DEFAULT_TARGET) => {
    if (STATIC_DATA) {
      return fetchStaticData(llm);
    }
    const [analysisResponse, modelsResponse, statusData] =
      await Promise.all([
        fetch(`${API}/analyze`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(buildAnalyzeBody(request, llm)),
        }),

        fetch(`${API}/models`),

        fetchStatus(),
      ]);

    if (!analysisResponse.ok) {
      throw new Error(
        await apiErrorMessage(analysisResponse, "Analysis")
      );
    }

    if (!modelsResponse.ok) {
      throw new Error(
        await apiErrorMessage(modelsResponse, "Models API")
      );
    }

    const [analysisData, modelsData] =
      await Promise.all([
        analysisResponse.json(),
        modelsResponse.json(),
      ]);

    return { analysisData, modelsData, statusData };
  }, [fetchStatus]);

  const fetchModels = useCallback(async () => {
    try {
      const response = await fetch(`${API}/models`);
      return response.ok ? await response.json() : null;
    } catch {
      return null;
    }
  }, []);

  // llm: true, false, or "auto" (AI on when the API has a key configured).
  // Live: the API streams each pipeline step; the steps are shown as they
  // finish (at least a fifth of a second apart, so fast steps can be followed)
  // and the report is applied at the end.
  const loadData = useCallback(async (llm, request) => {
    const run = ++runRef.current;
    const current = () => run === runRef.current;
    const apply = ({ analysisData, modelsData, meta, statusData }) => {
      setError("");
      setAnalysis(analysisData);
      if (modelsData) {
        setModels(modelsData);
      }
      setSnapshot(meta || null);
      if (statusData) {
        setApiStatus(statusData);
      }
      setTarget(request);
      setLastRun(new Date());
      if (!STATIC_DATA) {
        window.history.replaceState(
          null,
          "",
          `${window.location.pathname}${searchFromTarget(request)}${window.location.hash}`
        );
      }
    };
    setAiError("");

    if (STATIC_DATA) {
      try {
        const data = await fetchData(llm === true, request);
        if (current()) {
          apply(data);
        }
        return true;
      } catch (err) {
        if (current()) {
          setError(friendlyError(err));
        }
        return false;
      } finally {
        if (current()) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    }

    let statusData = null;
    let wantAi = llm === true;
    if (llm === "auto") {
      statusData = await fetchStatus();
      wantAi = Boolean(statusData?.llm?.configured);
      if (current()) {
        setUseLlm(wantAi);
      }
    }

    setProgress({
      running: true,
      failed: false,
      repository: request.repository,
      planned: plannedSteps(request),
      steps: [],
      startedAt: Date.now(),
    });
    let reveal = Promise.resolve();
    const show = (record) => {
      reveal = reveal
        .then(() => new Promise((resolve) => window.setTimeout(resolve, record.status === "running" ? 60 : 200)))
        .then(() => {
          if (current()) {
            setProgress((state) => state && { ...state, steps: applyStep(state.steps, record) });
          }
        });
    };

    try {
      const response = await fetch(`${API}/analyze/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildAnalyzeBody(request, wantAi)),
      });
      if (!response.ok) {
        throw new Error(await apiErrorMessage(response, "Analysis"));
      }
      let report = null;
      let failure = null;
      await readNdjson(response, (line) => {
        if (line.type === "step") {
          show(line);
        } else if (line.type === "result") {
          report = line.report;
        } else if (line.type === "error") {
          failure = line;
        }
      });
      await reveal;
      if (!current()) {
        return false;
      }
      if (failure || !report) {
        throw new Error(`Analysis: ${failure?.detail || "the API returned no result."}`);
      }
      apply({ analysisData: report, statusData: statusData || (await fetchStatus()) });
      if (report.llm_status === "failed") {
        setAiError(report.llm_error || "The AI explanation failed.");
      }
      return true;
    } catch (err) {
      await reveal;
      if (current()) {
        setError(friendlyError(err));
        setProgress((state) => state && { ...state, failed: true });
        // The API may have been restarted with a different configuration.
        void fetchStatus().then((data) => setApiStatus(data));
      }
      return false;
    } finally {
      if (current()) {
        setLoading(false);
        setRefreshing(false);
        setProgress((state) => state && { ...state, running: false, finishedAt: Date.now() });
      }
    }
  }, [fetchData, fetchStatus]);

  function rerun(llm = useLlm, request = target) {
    setError("");
    setRefreshing(true);
    return loadData(llm, request);
  }

  function runDraft() {
    void rerun(useLlm, draft);
  }

  function runScenario(row) {
    const next = { ...draft, repository: row.repository, question: row.question || "" };
    setDraft(next);
    void rerun(useLlm && llmConfigured, next);
  }

  function focusRepository() {
    setActive("overview");
    window.setTimeout(() => repoInputRef.current?.focus(), 0);
  }

  useEffect(() => {
    function onKey(event) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        repoInputRef.current?.focus();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // First load. Live: the API status and model results, and an analysis only
  // when the link names a repository (?repo=...); otherwise the page opens
  // blank. Static snapshot: the analysis CI produced for this commit.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      if (STATIC_DATA) {
        void loadData(false, INITIAL_TARGET);
        return;
      }
      void Promise.all([fetchStatus(), fetchModels()]).then(([statusData, modelsData]) => {
        setApiStatus(statusData);
        if (modelsData) {
          setModels(modelsData);
        }
        if (INITIAL_TARGET.repository) {
          void loadData("auto", INITIAL_TARGET);
        } else {
          setUseLlm(Boolean(statusData?.llm?.configured));
        }
      });
    }, 0);
    return () => window.clearTimeout(timer);
  }, [loadData, fetchStatus, fetchModels]);

  const loadPipeline = useCallback(async () => {
    if (STATIC_DATA) {
      return;
    }
    setPipeline((state) => ({ ...state, loading: true }));
    try {
      const response = await fetch(`${API}/pipeline`);
      const data = response.ok ? await response.json() : { error: `The API returned HTTP ${response.status}.` };
      setPipeline({ loading: false, data });
    } catch (err) {
      setPipeline({ loading: false, data: { error: friendlyError(err) } });
    }
  }, []);

  useEffect(() => {
    if (active !== "pipeline" || pipeline.data || pipeline.loading) {
      return undefined;
    }
    const timer = window.setTimeout(() => {
      void loadPipeline();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [active, pipeline.data, pipeline.loading, loadPipeline]);

  const loadScenarios = useCallback(async () => {
    if (STATIC_DATA) {
      return fetchJson(`${DATA_BASE}/scenarios.json`, "Scenarios")
        .then((body) => body.scenarios || [])
        .catch(() => []);
    }
    try {
      const response = await fetch(`${API}/scenarios`);
      return response.ok ? (await response.json()).scenarios || [] : [];
    } catch {
      return [];
    }
  }, []);

  useEffect(() => {
    let active = true;
    void loadScenarios().then((rows) => {
      if (active) {
        setScenarios(rows);
      }
    });
    return () => {
      active = false;
    };
  }, [loadScenarios]);

  const score = Number(
    analysis?.prediction?.risk_score || 0
  );

  const features =
    analysis?.compatibility?.features || {};

  const statuses =
    analysis?.compatibility?.statuses ||
    compatibilityStatuses(features);
  const runtimeStatus = statuses.runtime;
  const statusValues = Object.values(statuses);
  const mismatchCount = statusValues.filter(
    (status) => status === "mismatch"
  ).length;
  const comparedCount = statusValues.filter(
    (status) => status !== "unknown"
  ).length;
  const unknownCount = statusValues.length - comparedCount;

  const evidence =
    analysis?.retrieved_context || [];

  const gate = analysis?.gate || null;

  // The AI step of the running analysis is in progress.
  const aiPending = Boolean(
    progress?.running && progress.steps.some((step) => step.id === "llm" && step.status === "running")
  );

  // No GitHub Actions workflow: there is no CI side to compare, so the gate
  // has nothing to check (it is not a pass).
  const noCi = hasNoCi(analysis);

  const llmConfigured = STATIC_DATA
    ? Boolean(snapshot?.llm_snapshot)
    : Boolean(apiStatus?.llm?.configured);

  const repoName = repositoryLabel(analysis);

  const ciRuntimeRows = buildRuntimeComparisonRows(
    analysis?.development_fingerprint || {},
    analysis?.ci_fingerprint || {},
    features
  );

  // The requirement check (repository requirement vs CI declaration) is the
  // row the gate is about; fall back to the CI declaration row.
  const ciRuntimeRow =
    ciRuntimeRows.find((row) => /requirement/i.test(row.label)) ||
    ciRuntimeRows.find((row) => /declared/i.test(row.label)) ||
    null;

  const ciRunner = getFingerprintValue(
    analysis?.ci_fingerprint || {},
    "platform",
    ["ci_runner", "runner"],
    "Not declared"
  );

  const modelRows = useMemo(() => {
    const raw = models?.models || {};

    return Object.entries(raw).map(
      ([name, data]) => ({
        name: name
          .replaceAll("_", " ")
          .replace(
            /\b\w/g,
            (character) =>
              character.toUpperCase()
          ),

accuracy: Number(
  data?.accuracy ?? data?.metrics?.accuracy ?? 0
),

precision: Number(
  data?.precision ?? data?.metrics?.precision ?? 0
),

recall: Number(
  data?.recall ?? data?.metrics?.recall ?? 0
),

f1: Number(
  data?.f1 ?? data?.metrics?.f1 ?? 0
),
        confusion:
          data?.confusion_matrix || [],
      })
    );
  }, [models]);

  // 10-split means (the reported results); single split if not available.
  const meanRows = useMemo(() => {
    const repA = models?.repeated_runs?.experiment_a?.models;
    if (!repA) {
      return modelRows;
    }
    return ["Logistic Regression", "Decision Tree", "Random Forest", "Rule-Based Baseline"]
      .filter((name) => repA[name])
      .map((name) => ({
        name,
        accuracy: Number(repA[name].accuracy.mean),
        precision: Number(repA[name].precision.mean),
        recall: Number(repA[name].recall.mean),
        f1: Number(repA[name].f1.mean),
      }));
  }, [models, modelRows]);

  const chartData = meanRows.map(
    (model) => ({
      name: model.name
        .replace(
          "Logistic Regression",
          "Logistic"
        )
        .replace(
          "Rule Based Baseline",
          "Rule Based"
        ),

      F1: Math.round(
        model.f1 * 100
      ),

      Accuracy: Math.round(
        model.accuracy * 100
      ),
    })
  );

  function renderAnalyzeBar() {
    if (STATIC_DATA) {
      return (
        <div className="analyze-bar static">
          <div className="analyze-static-note">
            <strong>Deployed CI snapshot of {repoName}</strong>
            <span>
              This page is the read-only result produced by the deployment
              pipeline. Run ReproLens locally (scripts/start-api.ps1, then
              npm --prefix frontend run dev) to analyse any repository.
            </span>
          </div>
        </div>
      );
    }

    const cloning = refreshing && isGithubUrl(draft.repository);

    return (
      <form
        className="analyze-bar"
        onSubmit={(event) => {
          event.preventDefault();
          runDraft();
        }}
      >
        <div className="analyze-fields">
          <label className="analyze-field repo">
            <span>Repository</span>
            <input
              ref={repoInputRef}
              value={draft.repository}
              placeholder="https://github.com/OWNER/REPO or a local folder path"
              spellCheck={false}
              onChange={(event) =>
                setDraft({ ...draft, repository: event.target.value })
              }
            />
          </label>

          <label className="analyze-field question">
            <span>Question (optional, used by retrieval and the AI)</span>
            <input
              value={draft.question}
              placeholder="e.g. Does the CI Python version satisfy requires-python?"
              onChange={(event) =>
                setDraft({ ...draft, question: event.target.value })
              }
            />
          </label>

          <button
            className="primary-button analyze-submit"
            type="submit"
            disabled={refreshing || !draft.repository.trim()}
            title={draft.repository.trim() ? "Run the analysis pipeline" : "Enter a repository first"}
          >
            {refreshing ? (
              <RefreshCw size={15} className="spin" />
            ) : (
              <Play size={15} />
            )}
            {cloning ? "Cloning…" : refreshing ? "Analyzing…" : "Analyze"}
          </button>
        </div>

        <div className="analyze-options">
          <label className="analyze-check">
            <input
              type="checkbox"
              checked={draft.sourcegraph}
              onChange={(event) =>
                setDraft({ ...draft, sourcegraph: event.target.checked })
              }
            />
            Sourcegraph public code search
          </label>

          <label
            className="analyze-check"
            title="Use the computer running the API as the development environment: its operating system and the runtime versions installed on it, alongside the repository's files."
          >
            <input
              type="checkbox"
              checked={Boolean(draft.local)}
              onChange={(event) =>
                setDraft({ ...draft, local: event.target.checked })
              }
            />
            Compare with this computer
          </label>

          <label
            className={`analyze-check ${llmConfigured ? "" : "disabled"}`}
            title={
              llmConfigured
                ? `Uses ${apiStatus?.llm?.model}`
                : "Start the API with an LLM key (scripts/start-api.ps1) to enable"
            }
          >
            <input
              type="checkbox"
              checked={useLlm && llmConfigured}
              disabled={!llmConfigured}
              onChange={(event) => setUseLlm(event.target.checked)}
            />
            AI explanation
            <em>
              {llmConfigured
                ? apiStatus?.llm?.model
                : "not configured"}
            </em>
          </label>

          <div className="analyze-examples">
            <span>Try</span>
            {EXAMPLE_REPOSITORIES.map((example) => (
              <button
                type="button"
                key={example.repository}
                disabled={refreshing}
                onClick={() => {
                  const next = { ...draft, repository: example.repository };
                  setDraft(next);
                  void rerun(useLlm && llmConfigured, next);
                }}
              >
                {example.label}
              </button>
            ))}
          </div>

          {analysis && (
            <span className="analyze-last">
              Showing <strong>{repoName}</strong>
              {lastRun ? ` · ${lastRun.toLocaleTimeString()}` : ""}
              {noCi ? " · no CI to check" : gate ? (gate.passed ? " · gate passed" : " · gate FAILED") : ""}
            </span>
          )}
        </div>
      </form>
    );
  }

  function renderNoCiNotice() {
    if (!noCi) {
      return null;
    }
    const facts = developmentFacts(analysis?.development_fingerprint);
    return (
      <section className="panel no-ci-notice">
        <SectionHeader
          eyebrow="NO CI WORKFLOW FOUND"
          title={`${repoName} has no CI pipeline to compare with`}
          description="ReproLens compares the development side with the CI side (GitHub Actions workflows in .github/workflows). This repository has none, so there is no CI environment: every comparison stays unknown and the gate has nothing to check. This is a finding about the repository, not an error."
        />
        <div className="no-ci-columns">
          <div>
            <strong>What ReproLens read on the development side</strong>
            {facts.length ? (
              <ul>
                {facts.map((fact) => (
                  <li key={fact.label}>
                    {fact.label}: <code>{fact.value}</code>
                    {fact.source && <span className="muted-text"> · {fact.source}</span>}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="muted-text">No runtime, dependency or platform declaration was found.</p>
            )}
          </div>
          <div>
            <strong>What would make a comparison possible</strong>
            <ul>
              <li>Add a GitHub Actions workflow that sets up the runtime, for example <code>actions/setup-python</code> with <code>python-version</code>.</li>
              <li>Declare the requirement, for example <code>requires-python</code> in <code>pyproject.toml</code> or <code>engines</code> in <code>package.json</code>.</li>
              <li>Tick <strong>Compare with this computer</strong> to see your machine's side now.</li>
            </ul>
          </div>
        </div>
      </section>
    );
  }

  function stepIcon(status) {
    if (status === "running") {
      return <RefreshCw size={16} className="spin" />;
    }
    if (status === "done") {
      return <CheckCircle2 size={16} />;
    }
    if (status === "failed") {
      return <XCircle size={16} />;
    }
    return <CircleDot size={16} />;
  }

  // One row per pipeline step: planned steps not reached yet are "waiting".
  function renderStepRows(steps, planned, live) {
    const byId = Object.fromEntries((steps || []).map((step) => [step.id, step]));
    const order = planned || PIPELINE_STEPS.filter((step) => byId[step.id]);
    return (
      <ol className="step-list">
        {order.map((plannedStep, index) => {
          const step = { ...plannedStep, ...(byId[plannedStep.id] || {}) };
          const status = byId[plannedStep.id]?.status || (live ? "waiting" : "skipped");
          return (
            <li className={`step-row ${status}`} key={step.id}>
              <span className="step-icon">{stepIcon(status)}</span>
              <div className="step-text">
                <strong>
                  {index + 1}. {step.title}
                </strong>
                <span>
                  {status === "waiting" || (status === "running" && !step.detail)
                    ? step.what
                    : step.detail || step.what}
                </span>
              </div>
              <em>
                {status === "running"
                  ? "running…"
                  : status === "waiting"
                    ? "waiting"
                    : status === "skipped"
                      ? "skipped"
                      : formatDuration(step.ms)}
              </em>
            </li>
          );
        })}
      </ol>
    );
  }

  // The live pipeline while an analysis runs (and the failed step if it stops).
  function renderProgress() {
    if (!progress || !(progress.running || progress.failed)) {
      return null;
    }
    const done = progress.steps.filter((step) => step.status !== "running").length;
    return (
      <section className={`panel pipeline-progress ${progress.failed ? "failed" : "live"}`}>
        <SectionHeader
          eyebrow={progress.running ? "ANALYSIS PIPELINE · LIVE" : "ANALYSIS PIPELINE · STOPPED"}
          title={`${progress.running ? "Analysing" : "Could not analyse"} ${progress.repository}`}
          description={
            progress.running
              ? `Step ${Math.min(done + 1, progress.planned.length)} of ${progress.planned.length}. Each step runs on the ReproLens API and reports what it found.`
              : "The step marked with a cross stopped the analysis; the reason is in the red banner above."
          }
          action={progress.running ? <RefreshCw size={18} className="spin" /> : null}
        />
        {renderStepRows(progress.steps, progress.planned, true)}
      </section>
    );
  }

  // How the result on screen was produced: the steps the API reported.
  function renderRunSummary() {
    const steps = analysis?.steps;
    if (!steps?.length || progress?.running) {
      return null;
    }
    const total = steps.reduce((sum, step) => sum + (step.ms || 0), 0);
    const ran = steps.filter((step) => step.status === "done").length;
    return (
      <section className="panel pipeline-progress done">
        <SectionHeader
          eyebrow="HOW THIS RESULT WAS PRODUCED"
          title={`${ran} pipeline steps in ${formatDuration(total)}`}
          description="Each step ran on the ReproLens API for this repository. The sidebar pages show the details of each step's output."
          action={
            !STATIC_DATA && (
              <button className="secondary-button" disabled={refreshing} onClick={() => void rerun()}>
                <RefreshCw size={15} className={refreshing ? "spin" : ""} />
                Re-run
              </button>
            )
          }
        />
        {renderStepRows(steps, null, false)}
      </section>
    );
  }

  // The blank start: what to enter and what will happen.
  function renderStart() {
    return (
      <section className="panel start-panel">
        <SectionHeader
          eyebrow="START HERE"
          title="Analyse a repository before its CI runs"
          description="ReproLens reads a repository's files, compares the development side with what its CI workflow declares, predicts the failure risk, finds the evidence and has an AI explain it, with every claim checked."
        />
        <ol className="start-steps">
          <li>
            <strong>Enter a repository</strong> in the box above: a GitHub link
            (<code>https://github.com/pallets/flask</code>), a folder path, or <code>.</code> for
            ReproLens itself.
          </li>
          <li>
            <strong>Optionally ask a question</strong>, for example
            {" "}<em>Does the CI Python version satisfy requires-python?</em>
          </li>
          <li>
            <strong>Press Analyze</strong> and watch the pipeline: fingerprinting, comparison,
            prediction, retrieval, Sourcegraph, the AI explanation and the gate, step by step.
          </li>
        </ol>
        <div className="start-pipeline">
          {PIPELINE_STEPS.filter((step) => step.id !== "local").map((step, index) => (
            <span key={step.id}>
              {index + 1}. {step.title}
            </span>
          ))}
        </div>
      </section>
    );
  }

  function renderNoAnalysis() {
    return (
      <section className="panel start-panel">
        <SectionHeader
          eyebrow="NO ANALYSIS YET"
          title="Analyse a repository to fill this page"
          description="Enter a GitHub link, a folder path or . (ReproLens itself) in the box above and press Analyze, or pick an example on the Overview."
          action={
            <button className="secondary-button" onClick={focusRepository}>
              <Search size={15} />
              Enter a repository
            </button>
          }
        />
      </section>
    );
  }

  function formatWhen(iso) {
    if (!iso) {
      return "";
    }
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
  }

  function runBadge(run) {
    if (!run) {
      return <span className="status-pill neutral">NO RUN</span>;
    }
    if (run.status !== "completed") {
      return <span className="status-pill risk-medium">{String(run.status || "running").toUpperCase()}</span>;
    }
    return (
      <span className={`status-pill ${run.conclusion === "success" ? "success" : "risk-high"}`}>
        {String(run.conclusion || "unknown").toUpperCase()}
      </span>
    );
  }

  function renderWorkflowCard(workflow, open) {
    const run = workflow.latest;
    return (
      <div className="panel workflow-card" key={workflow.file}>
        <div className="workflow-head">
          <div>
            <strong>{workflow.name}</strong>
            <code>{workflow.file}</code>
          </div>
          {runBadge(run)}
        </div>
        <p className="muted-text">{workflow.description}</p>
        {run ? (
          <>
            <p className="workflow-run">
              Latest run: <a href={run.url} target="_blank" rel="noreferrer">{run.branch} · {run.sha}</a>
              {" "}· {run.event} · {formatWhen(run.updated_at || run.created_at)}
              {run.message ? <><br /><em>{run.message}</em></> : null}
              {(run.author || run.actor) && (
                <>
                  <br />
                  by <strong>{run.author || run.actor}</strong>
                  {run.actor && run.author && run.actor !== run.author ? ` (${run.actor})` : ""}
                  {run.commit_url && (
                    <>
                      {" · "}
                      <a href={run.commit_url} target="_blank" rel="noreferrer">View code changes</a>
                    </>
                  )}
                </>
              )}
            </p>
            {run.jobs.map((job) => (
              <details className="job" key={job.name} open={open}>
                <summary>
                  <span className={`job-dot ${job.conclusion === "success" ? "ok" : job.conclusion ? "bad" : "busy"}`} />
                  Job <strong>{job.name}</strong> · {job.steps.length} steps · {job.conclusion || job.status}
                </summary>
                <ol className="job-steps">
                  {job.steps.map((step, index) => (
                    <li key={`${index}-${step.name}`} className={step.conclusion || step.status}>
                      {step.conclusion === "success" ? "✓" : step.conclusion === "skipped" ? "–" : step.conclusion ? "✗" : "…"} {step.name}
                    </li>
                  ))}
                </ol>
              </details>
            ))}
          </>
        ) : (
          <p className="muted-text">No run yet.</p>
        )}
      </div>
    );
  }

  function renderPipeline() {
    if (STATIC_DATA) {
      const repoUrl = analysis?.repository_url;
      return (
        <>
          <SectionHeader
            eyebrow="CI/CD PIPELINE"
            title="How every change is built, checked and deployed"
            description="This page is the deployed snapshot. The live pipeline status (runs, jobs, steps) is shown on the local dashboard; the links below open it on GitHub."
          />
          <div className="ci-links">
            {repoUrl && (
              <a className="secondary-button" href={`${repoUrl}/actions`} target="_blank" rel="noreferrer">
                <ExternalLink size={14} /> GitHub Actions runs
              </a>
            )}
            {snapshot?.run_url && (
              <a className="secondary-button" href={snapshot.run_url} target="_blank" rel="noreferrer">
                <ExternalLink size={14} /> Run that deployed this page
              </a>
            )}
          </div>
        </>
      );
    }
    const data = pipeline.data;
    const workflows = data?.workflows || [];
    const deployments = data?.deployments || {};
    const pages = deployments.pages;
    const ghcr = deployments.ghcr;
    return (
      <>
        <SectionHeader
          eyebrow="CI/CD PIPELINE · LIVE FROM GITHUB"
          title="How every change is built, checked and deployed"
          description={
            data?.repository
              ? `ReproLens's own pipeline for ${data.repository}${data.fetched_at ? ` · fetched ${formatWhen(data.fetched_at)}` : ""}${data.cached ? " (cached for a minute)" : ""}`
              : "ReproLens's own GitHub Actions pipeline and its deployments."
          }
          action={
            <div className="ci-links">
              <button className="secondary-button" disabled={pipeline.loading} onClick={() => void loadPipeline()}>
                <RefreshCw size={15} className={pipeline.loading ? "spin" : ""} />
                Refresh
              </button>
              {data?.actions_url && (
                <a className="secondary-button" href={data.actions_url} target="_blank" rel="noreferrer">
                  <ExternalLink size={14} /> GitHub Actions
                </a>
              )}
            </div>
          }
        />

        {pipeline.loading && !data && (
          <section className="panel"><p className="muted-text">Fetching the latest runs from GitHub…</p></section>
        )}
        {data?.error && (
          <section className="panel no-ci-notice"><p>{data.error}</p></section>
        )}
        {data?.warning && <p className="muted-text">{data.warning} Showing the last fetched status.</p>}

        {workflows.length > 0 && (
          <div className="pipeline-flow">
            <div className="flow-stage">
              <span className="flow-label">1 · Every push and pull request</span>
              {workflows.filter((w) => w.file.endsWith("reprolens.yml")).map((w) => renderWorkflowCard(w, true))}
            </div>
            <div className="flow-arrow"><ArrowRight size={20} /><span>merge to main</span></div>
            <div className="flow-stage">
              <span className="flow-label">2 · Continuous deployment</span>
              {workflows.filter((w) => !w.file.endsWith("reprolens.yml")).map((w) => renderWorkflowCard(w, false))}
            </div>
            <div className="flow-arrow"><ArrowRight size={20} /><span>deployed</span></div>
            <div className="flow-stage">
              <span className="flow-label">3 · Active deployments</span>
              <div className="panel deploy-card">
                <div className="workflow-head">
                  <strong>GitHub Pages: this dashboard</strong>
                  <span className={`status-pill ${pages?.state === "success" ? "success" : "neutral"}`}>
                    {pages?.state === "success" ? "LIVE" : String(pages?.state || "unknown").toUpperCase()}
                  </span>
                </div>
                {pages ? (
                  <p className="workflow-run">
                    <a href={pages.url} target="_blank" rel="noreferrer">{pages.url}</a><br />
                    Commit {pages.sha} · deployed {formatWhen(pages.created_at)}
                  </p>
                ) : (
                  <p className="muted-text">No Pages deployment found.</p>
                )}
              </div>
              <div className="panel deploy-card">
                <div className="workflow-head">
                  <strong>Docker image on GHCR</strong>
                  <span className={`status-pill ${ghcr?.last_publish?.conclusion === "success" ? "success" : "neutral"}`}>
                    {ghcr?.last_publish?.conclusion === "success" ? "PUBLISHED" : "UNKNOWN"}
                  </span>
                </div>
                {ghcr && (
                  <p className="workflow-run">
                    <a href={ghcr.url} target="_blank" rel="noreferrer">{ghcr.image}</a><br />
                    <code>{ghcr.pull}</code><br />
                    {ghcr.last_publish ? `Commit ${ghcr.last_publish.sha} · ${formatWhen(ghcr.last_publish.updated_at)}` : ""}
                  </p>
                )}
              </div>
              <div className="panel deploy-card">
                <div className="workflow-head">
                  <strong>ReproLens API (this laptop)</strong>
                  <span className={`status-pill ${apiStatus ? "success" : "neutral"}`}>
                    {apiStatus ? "RUNNING" : "OFF"}
                  </span>
                </div>
                <p className="workflow-run">
                  <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">http://127.0.0.1:8000/docs</a><br />
                  {apiStatus?.llm?.configured ? `AI: ${apiStatus.llm.model}` : "AI: off"} · serves this dashboard
                </p>
              </div>
            </div>
          </div>
        )}
      </>
    );
  }

  function renderScenarioBoard() {
    if (!scenarios?.length) {
      return null;
    }
    const showing = String(analysis?.requested_repository ?? "");
    return (
      <section className="panel scenario-board">
        <SectionHeader
          eyebrow="LIVE DEMO"
          title="What ReproLens catches"
          description="Four small repositories, analysed live by the API when this page opened. Click one to see its full analysis, Sourcegraph evidence and AI explanation."
        />
        <div className="scenario-grid">
          {scenarios.map((row) => {
            const kind = !row.gate_passed
              ? "fail"
              : row.runtime_status === "mismatch"
                ? "warn"
                : "pass";
            const Icon = kind === "fail" ? XCircle : kind === "warn" ? AlertTriangle : CheckCircle2;
            return (
              <button
                type="button"
                key={row.id}
                className={`scenario-card ${kind} ${showing === row.repository ? "selected" : ""}`}
                disabled={STATIC_DATA || refreshing}
                onClick={() => runScenario(row)}
              >
                <div className="scenario-top">
                  <span className={`scenario-badge ${kind}`}>
                    <Icon size={14} />
                    {kind === "fail" ? "GATE FAILS" : kind === "warn" ? "PASS · WARNING" : "PASS"}
                  </span>
                  <span className="scenario-risk">risk {formatPercent(row.risk_score)}</span>
                </div>
                <strong>{row.title}</strong>
                <span className="scenario-story">{row.story}</span>
                <span className="scenario-finding">{row.finding}</span>
                <span className="scenario-open">
                  {showing === row.repository ? "Shown below" : "Analyse"}
                  <ArrowRight size={13} />
                </span>
              </button>
            );
          })}
        </div>
      </section>
    );
  }

  function renderAiPanel({ compact = false } = {}) {
    if (aiPending) {
      return (
        <section className="panel llm-explanation">
          <SectionHeader
            eyebrow="AI EXPLANATION"
            title="Generating the explanation…"
            description={`${apiStatus?.llm?.model || "The LLM"} is explaining this analysis; every claim is then checked by the validator. Usually 10-20 seconds, at most about a minute when the model is busy. The verified results below are already final.`}
            action={<RefreshCw size={18} className="spin" />}
          />
        </section>
      );
    }
    if (aiError && !analysis?.explanation) {
      return (
        <section className="panel llm-explanation ai-failed">
          <SectionHeader
            eyebrow="AI EXPLANATION"
            title="AI explanation unavailable right now"
            description="The verified results on this page are complete; only the AI's written explanation is missing. The model is sometimes busy for a few seconds, so trying again usually works."
            action={
              <button
                className="secondary-button"
                disabled={refreshing || aiPending}
                onClick={() => {
                  setUseLlm(true);
                  void rerun(true, target);
                }}
              >
                <RefreshCw size={15} />
                Try again
              </button>
            }
          />
          <p className="muted-text">Reason: {aiError}</p>
        </section>
      );
    }
    if (!analysis?.explanation) {
      if (!compact) {
        return null;
      }
      return (
        <section className="panel llm-explanation muted">
          <SectionHeader
            eyebrow="AI EXPLANATION"
            title="AI explanation is off"
            description={
              llmConfigured
                ? "Tick \"AI explanation\" above and press Analyze."
                : "Start the API with an LLM key (scripts/start-api.ps1) to add an explanation."
            }
          />
        </section>
      );
    }
    const valid = analysis.llm_validation?.valid;
    return (
      <section className="panel llm-explanation">
        <SectionHeader
          eyebrow="AI EXPLANATION"
          title={compact ? `Why: ${repoName}` : "LLM analysis"}
          description={[
            analysis.llm_metadata?.provider,
            analysis.llm_metadata?.model,
            valid
              ? "every claim matched the evidence"
              : "a claim did not match the evidence, so verified results are appended",
          ]
            .filter(Boolean)
            .join(" · ")}
          action={
            analysis.llm_validation && (
              <span className={`status-pill ${valid ? "success" : "risk-medium"}`}>
                {valid ? "ACCEPTED BY VALIDATOR" : "PARTLY REJECTED · VERIFIED FALLBACK"}
              </span>
            )
          }
        />
        <pre className={`explanation-text ${compact ? "compact" : ""}`}>
          {analysis.explanation}
        </pre>
        {compact && (
          <button className="panel-link" onClick={() => setActive("analysis")}>
            Full analysis
            <ArrowRight size={14} />
          </button>
        )}
      </section>
    );
  }

  function renderOverview() {
    if (!analysis) {
      return (
        <>
          {renderStart()}
          {renderScenarioBoard()}
        </>
      );
    }
    return (
      <>
        {renderNoCiNotice()}

        {gate && !gate.passed && (
          <div className="gate-alert">
            <XCircle size={20} />
            <div>
              <strong>CI gate fails for {repoName}</strong>
              {gate.violations.map((violation, index) => (
                <span key={index}>{describeViolation(violation)}</span>
              ))}
            </div>
          </div>
        )}

        {renderRunSummary()}

        <div className="metrics-grid">
          <MetricCard
            label="Failure risk"
            value={formatPercent(score)}
            detail={`${riskLabel(
              score
            )} · prototype benchmark model`}
            icon={ShieldCheck}
            tone={riskClass(score)}
          />

          <MetricCard
            label="Mismatch signals"
            value={mismatchCount}
            detail={`${comparedCount} compared · ${unknownCount} unknown`}
            icon={GitBranch}
          />

          <MetricCard
            label="Evidence sources"
            value={evidence.length}
            detail="Local repository contexts retrieved"
            icon={BookOpen}
          />

          <MetricCard
            label="CI gate"
            value={noCi ? "NO CI" : gate ? (gate.passed ? "PASS" : "FAIL") : "—"}
            detail={
              noCi
                ? "No CI workflow in this repository"
                : gate
                ? gate.passed
                  ? "No requirement violation"
                  : `${gate.violations.length} requirement violation(s)`
                : "Not evaluated"
            }
            icon={Workflow}
            tone={noCi ? "" : gate ? (gate.passed ? "risk-low" : "risk-high") : ""}
          />
        </div>

        {renderAiPanel({ compact: true })}

        <div className="dashboard-grid">
          <section className="panel span-two">
            <SectionHeader
              eyebrow="ENVIRONMENT"
              title="Development → CI"
              description="The signals used to construct the compatibility representation."
              action={
                <button
                  className="panel-link"
                  onClick={() =>
                    setActive("analysis")
                  }
                >
                  View analysis
                  <ArrowRight size={14} />
                </button>
              }
            />

            <EnvironmentTable
              analysis={analysis}
            />
          </section>

          <section className="panel">
            <SectionHeader
              eyebrow="PREDICTION"
              title="Failure risk"
            />

            <RiskRing score={score} />

            <div className="risk-footer">
              <span>
                Decision threshold
              </span>

              <code>
                {analysis?.prediction
                  ?.threshold ?? 0.5}
              </code>
            </div>
          </section>

          <section className="panel span-two">
            <SectionHeader
              eyebrow="MODEL BENCHMARK"
              title="Model performance"
              description="Mean accuracy and F1 over 10 repeated splits of the controlled benchmark."
              action={
                <button
                  className="panel-link"
                  onClick={() =>
                    setActive("models")
                  }
                >
                  Compare models
                  <ArrowRight size={14} />
                </button>
              }
            />

            {chartData.length ? (
              <div className="metric-chart overview-model-chart">
                <div className="metric-chart-axis">
                  <span>100%</span>
                  <span>75%</span>
                  <span>50%</span>
                  <span>25%</span>
                  <span>0%</span>
                </div>

                <div className="metric-chart-area">
                  <div className="chart-grid-line line-100" />
                  <div className="chart-grid-line line-75" />
                  <div className="chart-grid-line line-50" />
                  <div className="chart-grid-line line-25" />
                  <div className="chart-grid-line line-0" />

                  <div className="chart-columns">
                    {chartData.map((model) => (
                      <div className="chart-column" key={model.name}>
                        <div className="chart-bars">
                          <div
                            className="chart-bar accuracy-bar"
                            style={{ height: `${Math.max(model.Accuracy, 2)}%` }}
                          >
                            <span>{model.Accuracy}%</span>
                          </div>
                          <div
                            className="chart-bar f1-bar"
                            style={{ height: `${Math.max(model.F1, 2)}%` }}
                          >
                            <span>{model.F1}%</span>
                          </div>
                        </div>
                        <div className="chart-label">{model.name}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <EmptyState
                icon={BarChart3}
                title="Model data unavailable"
                text="Start the API to load benchmark results."
              />
            )}

            <div className="chart-legend">
              <span>
                <i className="legend-dot accuracy-dot" />
                Accuracy
              </span>
              <span>
                <i className="legend-dot f1-dot" />
                F1 Score
              </span>
            </div>
          </section>

          <section className="panel">
            <SectionHeader
              eyebrow="EVIDENCE"
              title="Retrieved context"
              action={
                <button
                  className="panel-link"
                  onClick={() =>
                    setActive("evidence")
                  }
                >
                  View all
                  <ArrowRight size={14} />
                </button>
              }
            />

            <div className="mini-evidence">
              {evidence
                .slice(0, 3)
                .map((item, index) => (
                  <EvidenceCard
                    key={index}
                    item={item}
                    index={index}
                  />
                ))}

              {!evidence.length && (
                <EmptyState
                  icon={BookOpen}
                  title="No evidence"
                  text="No repository context was returned."
                />
              )}
            </div>
          </section>
        </div>

        {renderScenarioBoard()}
      </>
    );
  }

  function renderAnalysis() {
    const mismatchNames = [
      { name: "Runtime", status: runtimeStatus },
      { name: "Dependencies", status: statuses.dependencies },
      { name: "Operating system", status: statuses.os },
      { name: "Configuration", status: statuses.configuration },
      { name: "Resources", status: statuses.resources },
    ];

    return (
      <>
        <SectionHeader
          eyebrow="ANALYSIS"
          title="Environment compatibility analysis"
          description="A structured comparison of the development fingerprint and CI execution environment."
          action={
            <button
              className="secondary-button"
              disabled={STATIC_DATA || refreshing}
              onClick={() => {
                void rerun();
              }}
            >
              <RefreshCw
                size={15}
                className={
                  refreshing ? "spin" : ""
                }
              />
              Re-run
            </button>
          }
        />

        {renderNoCiNotice()}

        <label className="llm-toggle">
          <input
            type="checkbox"
            checked={useLlm}
            disabled={refreshing || (!STATIC_DATA && !llmConfigured)}
            onChange={(event) => {
              const enabled = event.target.checked;
              setUseLlm(enabled);
              void rerun(enabled).then((ok) => {
                if (!ok) {
                  setUseLlm(!enabled);
                }
              });
            }}
          />
          <span>
            <strong>
              {STATIC_DATA
                ? "Show the CI-generated LLM explanation"
                : "Generate an LLM explanation"}
            </strong>
            <small>
              {STATIC_DATA
                ? "Validated explanation produced by the deployment pipeline for this commit."
                : llmConfigured
                  ? `Re-runs this analysis with ${apiStatus?.llm?.provider} · ${apiStatus?.llm?.model}; the answer is checked by the claims validator.`
                  : "No LLM is configured on the API. Start it with scripts/start-api.ps1 and enter an API key."}
            </small>
          </span>
        </label>

        <div className="analysis-hero-grid">
          <div className="panel prediction-panel">
            <div className="prediction-heading">
              <div>
                <span className="eyebrow">
                  PREDICTION
                </span>

                <h3>
                  {riskLabel(score)} RISK
                </h3>
              </div>

              <div
                className={`big-risk ${riskClass(
                  score
                )}`}
              >
                {formatPercent(score)}
              </div>
            </div>

            <div className="prediction-bar">
              <span
                style={{
                  width: `${Math.round(
                    score * 100
                  )}%`,
                }}
              />
            </div>

            <p>
              The prototype model gives a{" "}
              <strong>
                {riskLabel(
                  score
                ).toLowerCase()}
              </strong>{" "}
              risk score for an
              environment-induced CI
              failure. The score comes from
              the controlled benchmark and is
              not a calibrated probability for
              real repositories.
            </p>
          </div>

          <div className="panel">
            <span className="eyebrow">
              SIGNALS
            </span>

            <div className="signal-list">
              {mismatchNames.map(
                ({ name, status }) => (
                  <div
                    className="signal-row"
                    key={name}
                  >
                    <span>{name}</span>

                    <CompatibilityStatus
                      status={status}
                      variant="signal"
                    />
                  </div>
                )
              )}
            </div>
          </div>
        </div>

        {renderAiPanel()}

        <section className="panel">
          <SectionHeader
            eyebrow="FINGERPRINT"
            title="Environment comparison"
            description="Raw environment dimensions passed into compatibility analysis."
          />

          <EnvironmentTable
            analysis={analysis}
          />
        </section>

        {renderRunSummary()}
      </>
    );
  }

  function renderExternalBaseline() {
    const external = models?.external_baseline;
    if (!external?.results?.length) {
      return null;
    }
    const total = (external.train?.rows || 0) + (external.test?.rows || 0);
    const best = (key) =>
      Math.max(...external.results.map((row) => {
        const rep = row.model === "Random Forest" ? models?.repeated_runs?.experiment_b?.models?.[row.model]?.[key] : null;
        return Number(rep ? rep.mean : row[key] ?? 0);
      }));
    const repB = models?.repeated_runs?.experiment_b?.models || {};
    const metric = (row, key) => {
      const rep = row.model === "Random Forest" ? repB[row.model]?.[key] : null;
      const value = Number(rep ? rep.mean : row[key] ?? 0);
      if (rep) {
        return (
          <span className={value === best(key) && value > 0 ? "best-metric" : ""}>
            {value.toFixed(4)} ± {Number(rep.sd).toFixed(4)}
          </span>
        );
      }
      return (
        <span className={value === best(key) && value > 0 ? "best-metric" : ""}>
          {value.toFixed(4)}
        </span>
      );
    };
    const percent = (value) => `${(Number(value) * 100).toFixed(2)}%`;
    return (
      <section className="panel external-baseline">
        <SectionHeader
          eyebrow="EXPERIMENT B · EXTERNAL BASELINE"
          title="General CI outcome prediction on GADFPD"
          description={`${total.toLocaleString()} labelled GitHub Actions runs, ${external.feature_names?.length ?? 14} commit-and-workflow metadata features, chronological 80/20 split (cutoff ${external.temporal_cutoff}), random seed ${external.random_seed}. Recorded results; the 185 MB dataset is not re-run here.`}
        />

        <div className="research-note">
          <AlertTriangle size={19} />
          <div>
            <strong>A different task: not comparable with the controlled benchmark above.</strong>
            <p>
              This measures general CI outcome (success vs failure) from
              metadata. GADFPD has no environment fingerprints and no
              root-cause labels, so it does not evaluate environment-induced
              failure prediction.
            </p>
          </div>
        </div>

        <div className="external-stats">
          <div><span>Runs</span><strong>{total.toLocaleString()}</strong></div>
          <div><span>Train</span><strong>{external.train.rows.toLocaleString()}</strong><em>{percent(external.train.positive_rate)} failures</em></div>
          <div><span>Test</span><strong>{external.test.rows.toLocaleString()}</strong><em>{percent(external.test.positive_rate)} failures</em></div>
          <div><span>Repos in both partitions</span><strong>{external.repo_leakage?.shared_repos ?? "?"}</strong><em>possible per-repository leakage</em></div>
        </div>

        <div className="table-scroll">
          <table className="feature-table external-table">
            <thead>
              <tr>
                <th>Model</th><th>Precision</th><th>Recall</th><th>F1</th>
                <th>Bal. acc.</th><th>ROC-AUC</th><th>PR-AUC</th>
                <th>TN</th><th>FP</th><th>FN</th><th>TP</th>
              </tr>
            </thead>
            <tbody>
              {external.results.map((row) => {
                const [[tn, fp], [fn, tp]] = row.confusion_matrix || [[0, 0], [0, 0]];
                return (
                  <tr key={row.model}>
                    <td><strong>{row.model}</strong></td>
                    <td>{metric(row, "precision")}</td>
                    <td>{metric(row, "recall")}</td>
                    <td>{metric(row, "f1")}</td>
                    <td>{metric(row, "balanced_accuracy")}</td>
                    <td>{metric(row, "roc_auc")}</td>
                    <td>{metric(row, "pr_auc")}</td>
                    <td>{tn.toLocaleString()}</td>
                    <td>{fp.toLocaleString()}</td>
                    <td>{fn.toLocaleString()}</td>
                    <td>{tp.toLocaleString()}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <p className="muted-text">
          A random classifier's PR-AUC equals the test failure rate
          ({Number(external.test.positive_rate).toFixed(4)}). Random Forest: mean ± SD over seeds
          42, 43, 44; the Decision Tree gave identical results for all three seeds.
          Highlighted values are the best in each column. Confusion matrices: seed 42.
        </p>

        {external.limitations?.length > 0 && (
          <details className="raw-json">
            <summary>Limitations ({external.limitations.length})</summary>
            <ul className="limitations">
              {external.limitations.map((item) => <li key={item}>{item}</li>)}
            </ul>
          </details>
        )}
      </section>
    );
  }

  function meanSd(value, digits = 3) {
    if (!value) {
      return "—";
    }
    return `${Number(value.mean).toFixed(digits)} ± ${Number(value.sd).toFixed(digits)}`;
  }

  function renderModels() {
    const repeated = models?.repeated_runs;
    const repA = repeated?.experiment_a?.models || {};
    const ablation = repeated?.ablation || {};
    const order = ["Logistic Regression", "Decision Tree", "Random Forest", "Rule-Based Baseline"];
    const metricsOrder = ["accuracy", "precision", "recall", "f1"];
    const bestOf = (metric) =>
      Math.max(...order.map((name) => Number(repA[name]?.[metric]?.mean ?? -1)));
    const variantOrder = [
      "All ten features",
      "Mismatch-only (5)",
      "Compatibility-only (5)",
      "Without runtime",
      "Without dependency",
      "Without os",
      "Without configuration",
      "Without resources",
    ];
    const variantLabel = (v) => v.replace("Without os", "Without operating system");
    const dtAblation = ablation["Decision Tree"] || {};
    const lrAblation = ablation["Logistic Regression"] || {};
    return (
      <>
        <SectionHeader
          eyebrow="MODEL EVALUATION · EXPERIMENT A"
          title="Compare prediction approaches"
          description="Primary results: the stratified 75/25 split repeated over 10 seeds (0–9), reported as mean ± standard deviation. Each test set has only 5 examples, so one wrong prediction moves accuracy by 20 points."
        />

        <div className="model-summary">
          <div className="model-summary-card">
            <span>Dataset</span>
            <strong>{models?.dataset_size ?? "—"}</strong>
            <small>controlled examples (10 failures, 10 passes)</small>
          </div>
          <div className="model-summary-card">
            <span>Per split</span>
            <strong>{models?.training_examples ?? "—"} / {models?.test_examples ?? "—"}</strong>
            <small>training / test examples</small>
          </div>
          <div className="model-summary-card">
            <span>Repeats</span>
            <strong>{repeated?.experiment_a?.seeds?.length ?? "—"}</strong>
            <small>stratified splits, seeds 0–9</small>
          </div>
          <div className="model-summary-card">
            <span>Reported as</span>
            <strong>mean ± SD</strong>
            <small>over the 10 test sets</small>
          </div>
        </div>

        <section className="panel">
          <SectionHeader
            eyebrow="PRIMARY RESULT"
            title="10 repeated splits (mean ± SD)"
            description="Best value in each column highlighted. The Decision Tree is best on accuracy, precision and F1; the rule baseline finds every failure but has the lowest precision."
          />
          {Object.keys(repA).length ? (
            <div className="table-scroll">
              <table className="feature-table external-table">
                <thead>
                  <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
                </thead>
                <tbody>
                  {order.filter((name) => repA[name]).map((name) => (
                    <tr key={name}>
                      <td><strong>{name}</strong></td>
                      {metricsOrder.map((metric) => (
                        <td key={metric}>
                          <span className={Number(repA[name][metric].mean) === bestOf(metric) ? "best-metric" : ""}>
                            {meanSd(repA[name][metric])}
                          </span>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted-text">Repeated-run results are not available on this server.</p>
          )}
        </section>

        <section className="panel">
          <SectionHeader
            eyebrow="ORIGINAL SINGLE SPLIT · RANDOM STATE 42"
            title="The first reported split"
            description="One split of 5 test examples. The Decision Tree's 100% here came from a favourable split; the 10-split mean above is the reliable result."
          />
          <div className="model-table">
            <div className="model-table-head">
              <span>Model</span>
              <span>Accuracy</span>
              <span>Precision</span>
              <span>Recall</span>
              <span>F1</span>
            </div>
            {modelRows.map((model) => (
              <div className="model-table-row" key={model.name}>
                <strong>{model.name}</strong>
                <span>{formatPercent(model.accuracy)}</span>
                <span>{formatPercent(model.precision)}</span>
                <span>{formatPercent(model.recall)}</span>
                <span className="f1-value">{formatPercent(model.f1)}</span>
              </div>
            ))}
          </div>
        </section>

        {Object.keys(dtAblation).length > 0 && (
          <section className="panel">
            <SectionHeader
              eyebrow="ABLATION · SAME 10 SPLITS"
              title="Compatibility carries the signal, not difference"
              description="Each model retrained with part of the features removed. Mismatch features alone perform below chance because differences occur in both failing and passing examples; compatibility features alone perform best."
            />
            <div className="ablation-bars">
              {variantOrder.filter((v) => dtAblation[v]).map((variant) => {
                const f1 = Number(dtAblation[variant].f1.mean);
                return (
                  <div className="ablation-row" key={variant}>
                    <span>{variantLabel(variant)}</span>
                    <div className="ablation-track">
                      <div className={`ablation-fill ${f1 < 0.5 ? "low" : ""}`} style={{ width: `${Math.max(f1 * 100, 1)}%` }} />
                    </div>
                    <em>{meanSd(dtAblation[variant].f1)}</em>
                  </div>
                );
              })}
            </div>
            <p className="muted-text">Bars: Decision Tree F1 (mean ± SD over 10 splits).</p>
            <div className="table-scroll">
              <table className="feature-table external-table">
                <thead>
                  <tr><th>Feature set</th><th>Decision Tree F1</th><th>Decision Tree accuracy</th><th>Logistic Regression F1</th><th>Logistic Regression accuracy</th></tr>
                </thead>
                <tbody>
                  {variantOrder.filter((v) => dtAblation[v]).map((variant) => (
                    <tr key={variant}>
                      <td><strong>{variantLabel(variant)}</strong></td>
                      <td>{meanSd(dtAblation[variant]?.f1)}</td>
                      <td>{meanSd(dtAblation[variant]?.accuracy)}</td>
                      <td>{meanSd(lrAblation[variant]?.f1)}</td>
                      <td>{meanSd(lrAblation[variant]?.accuracy)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        <div className="two-column">
          <section className="panel">
  <SectionHeader
    eyebrow="BENCHMARK"
    title="Accuracy vs F1"
    description="Mean over the 10 repeated splits."
  />

  <div className="metric-chart">
    <div className="metric-chart-axis">
      <span>100%</span>
      <span>75%</span>
      <span>50%</span>
      <span>25%</span>
      <span>0%</span>
    </div>

    <div className="metric-chart-area">
      <div className="chart-grid-line line-100" />
      <div className="chart-grid-line line-75" />
      <div className="chart-grid-line line-50" />
      <div className="chart-grid-line line-25" />
      <div className="chart-grid-line line-0" />

      <div className="chart-columns">
        {meanRows.map((model) => (
          <div className="chart-column" key={model.name}>
            <div className="chart-bars">
              <div
                className="chart-bar accuracy-bar"
                style={{
                  height: `${Math.max(model.accuracy * 100, 2)}%`,
                }}
              >
                <span>{Math.round(model.accuracy * 100)}%</span>
              </div>

              <div
                className="chart-bar f1-bar"
                style={{
                  height: `${Math.max(model.f1 * 100, 2)}%`,
                }}
              >
                <span>{Math.round(model.f1 * 100)}%</span>
              </div>
            </div>

            <div className="chart-label">
              {model.name === "Logistic Regression"
                ? "Logistic"
                : model.name === "Random Forest"
                ? "Random Forest"
                : model.name === "Rule Based Baseline"
                ? "Rule Based"
                : model.name}
            </div>
          </div>
        ))}
      </div>
    </div>
  </div>

  <div className="chart-legend">
    <span>
      <i className="legend-dot accuracy-dot" />
      Accuracy
    </span>

    <span>
      <i className="legend-dot f1-dot" />
      F1 Score
    </span>
  </div>
</section>

          <section className="panel">
            <SectionHeader
              eyebrow="RESEARCH NOTE"
              title="Interpretation"
            />

            <div className="research-note">
              <AlertTriangle size={19} />

              <div>
                <strong>
                  Do not treat the benchmark as
                  production performance.
                </strong>

                <p>
                  The current dataset contains
                  only 20 controlled examples.
                  The strongest result is useful
                  for demonstrating the prediction
                  pipeline, but real repository
                  validation is still required
                  before making generalization
                  claims.
                </p>
              </div>
            </div>

            <div className="research-note secondary">
              <Database size={19} />

              <div>
                <strong>
                  Prediction and retrieval are
                  separate.
                </strong>

                <p>
                  The structured model produces
                  the measurable risk signal.
                  Retrieval supplies repository
                  evidence for explanation.
                </p>
              </div>
            </div>
          </section>
        </div>

        {renderExternalBaseline()}
      </>
    );
  }

  function renderEvidence() {
    return (
      <>
        <SectionHeader
          eyebrow="RETRIEVAL"
          title="Repository evidence"
          description="Context retrieved from the repository to support the current analysis."
        />

        <div className="evidence-banner">
          <div className="banner-icon">
            <Search size={20} />
          </div>

          <div>
            <strong>
              {evidence.length} local repository
              contexts retrieved
            </strong>

            <p>
              ReproLens uses retrieved context
              to ground downstream explanations.
              Retrieval is evidence, not proof of
              causality.
            </p>
          </div>

          <span className="source-badge">
            LOCAL RAG
          </span>
        </div>

        <div className="evidence-grid">
          {evidence.map((item, index) => (
            <EvidenceCard
              key={index}
              item={item}
              index={index}
            />
          ))}
        </div>

        {!evidence.length && (
          <EmptyState
            icon={BookOpen}
            title="No repository evidence returned"
            text="Check that the API is running and the repository is accessible."
          />
        )}

        <section className="panel">
          <SectionHeader
            eyebrow="SOURCEGRAPH"
            title="Remote code intelligence"
            description={
              analysis?.sourcegraph_query
                ? `Public code search on sourcegraph.com · query: ${analysis.sourcegraph_query}`
                : "Public code search across open-source repositories (sourcegraph.com)."
            }
          />

          {(analysis?.sourcegraph_results || [])
            .length ? (
            <div className="evidence-grid">
              {analysis.sourcegraph_results.map(
                (item, index) => (
                  <EvidenceCard
                    key={index}
                    item={item}
                    index={index}
                  />
                )
              )}
            </div>
          ) : (
            <div className="integration-state">
              <Network size={20} />

              <div>
                <strong>
                  No remote results in this run
                </strong>

                <p>
                  {analysis?.sourcegraph_status === "disabled" || !analysis
                    ? "Sourcegraph was off for this analysis. Tick “Sourcegraph public code search” and press Analyze."
                    : analysis.sourcegraph_status === "success_empty"
                      ? "Sourcegraph answered but returned no matching public code this time. sourcegraph.com limits anonymous searches when many arrive at once; press Re-run in a minute. The rest of the analysis is unaffected."
                      : "Sourcegraph could not be reached for this analysis (network or a busy server). The rest of the analysis is unaffected; press Re-run to try again."}
                </p>
              </div>

              <span className="status-pill neutral">
                {analysis?.sourcegraph_status === "success_empty"
                  ? "NO RESULTS"
                  : analysis?.sourcegraph_status === "disabled" || !analysis
                    ? "OFF"
                    : "UNAVAILABLE"}
              </span>
            </div>
          )}
        </section>
      </>
    );
  }

  function renderCI() {
    // ReproLens's own repository: its CI/CD is what the "pipeline" panel
    // describes, whichever repository is being analysed.
    const projectUrl = STATIC_DATA
      ? analysis?.repository_url
      : apiStatus?.project_repository_url;
    const actionsUrl = projectUrl ? `${projectUrl}/actions` : null;

    return (
      <>
        <SectionHeader
          eyebrow="CONTINUOUS INTEGRATION"
          title="CI gate for this repository"
          description="The same deterministic gate that runs in GitHub Actions (python -m reprolens.ci_summary --gate)."
        />

        {renderNoCiNotice()}

        <div className={`ci-status ${noCi ? "no-ci" : gate && !gate.passed ? "failed" : ""}`}>
          <div className="ci-status-main">
            <div className={`ci-check-icon ${gate && !gate.passed ? "failed" : ""}`}>
              {gate && !gate.passed ? (
                <XCircle size={25} />
              ) : (
                <CheckCircle2 size={25} />
              )}
            </div>

            <div>
              <span className="eyebrow">
                {repoName}
              </span>

              <h3>
                {noCi
                  ? "No CI to check: this repository has no CI workflow"
                  : !gate
                  ? "Gate not evaluated"
                  : gate.passed
                    ? "Gate passed: no requirement violation"
                    : "Gate failed: requirement violation"}
              </h3>

              {noCi ? (
                <p>The gate compares requirements with CI versions; with no workflow there is nothing to compare, so it neither passes nor fails.</p>
              ) : gate && !gate.passed ? (
                <ul className="gate-violations">
                  {gate.violations.map((violation, index) => (
                    <li key={index}>{describeViolation(violation)}</li>
                  ))}
                </ul>
              ) : (
                <p>
                  {gate?.rule ||
                    "Run an analysis to evaluate the gate."}
                </p>
              )}
            </div>
          </div>

          <span
            className={`status-pill ${
              noCi || !gate ? "neutral" : gate.passed ? "success" : "risk-high"
            }`}
          >
            {noCi ? "NO CI" : !gate ? "UNKNOWN" : gate.passed ? "PASS" : "FAIL"}
          </span>
        </div>

        <div className="ci-grid">
          <div className="panel ci-card">
            <GitBranch size={19} />

            <span>Repository</span>

            <strong>{repoName}</strong>

            <small>
              {analysis?.repository_url ? (
                <a href={analysis.repository_url} target="_blank" rel="noreferrer">
                  {analysis?.demo_scenario ? "Open demo folder on GitHub" : "Open on GitHub"}
                </a>
              ) : (
                "local folder"
              )}
            </small>
          </div>

          <div className="panel ci-card">
            <Server size={19} />

            <span>CI runner</span>

            <strong>{ciRunner}</strong>

            <small>
              declared in the workflows
            </small>
          </div>

          {ciRuntimeRow && (
            <div className="panel ci-card">
              <Cpu size={19} />

              <span>Runtime declared in CI</span>

              <strong>{ciRuntimeRow.ci}</strong>

              <small>
                repository requires: {ciRuntimeRow.dev}
              </small>
            </div>
          )}

          {!ciRuntimeRow && (
            <div className="panel ci-card">
              <Cpu size={19} />

              <span>Runtime in CI</span>

              <strong>Not declared</strong>

              <small>no runtime version found</small>
            </div>
          )}

          <div className="panel ci-card">
            <Zap size={19} />

            <span>Prototype risk</span>

            <strong>
              {riskLabel(score)} · {formatPercent(score)}
            </strong>

            <small>
              shown only, never blocks CI
            </small>
          </div>
        </div>

        <section className="panel">
          <SectionHeader
            eyebrow="RUNTIME DECLARATIONS"
            title="Repository requirement vs CI declaration"
            description="Each CI value is checked separately (PEP 440 for Python, semver for Node)."
          />

          <EnvironmentTable analysis={analysis} />
        </section>

        <section className="panel">
          <SectionHeader
            eyebrow="REPROLENS'S OWN CI/CD"
            title="Live pipeline of this project"
            description="Every push and pull request to the ReproLens repository runs: the tests, this same analysis of ReproLens itself with an AI explanation and Sourcegraph evidence, a pull-request comment, the gate, and a Docker build. Merging to main publishes the Docker image to GHCR and this dashboard to GitHub Pages."
          />

          <div className="ci-links">
            {actionsUrl ? (
              <>
                <a className="secondary-button" href={actionsUrl} target="_blank" rel="noreferrer">
                  <ExternalLink size={14} />
                  GitHub Actions runs
                </a>
                <a className="secondary-button" href={`${projectUrl}/pulls?q=is%3Apr`} target="_blank" rel="noreferrer">
                  <ExternalLink size={14} />
                  Pull requests (bot comments)
                </a>
              </>
            ) : (
              <span className="muted-text">
                The ReproLens repository link is not available.
              </span>
            )}
            {STATIC_DATA && snapshot?.run_url && (
              <a className="secondary-button" href={snapshot.run_url} target="_blank" rel="noreferrer">
                <ExternalLink size={14} />
                Run that deployed this page
              </a>
            )}
          </div>
        </section>
      </>
    );
  }

  function renderPrediction() {
    return (
      <>
        <SectionHeader
          eyebrow="PREDICTOR"
          title="Prediction detail"
          description="Inspect the structured output generated by the current benchmark model."
        />

        <div className="prediction-detail-grid">
          <section className="panel prediction-score-panel">
            <span className="eyebrow">
              RISK SCORE
            </span>

            <div
              className={`prediction-number ${riskClass(
                score
              )}`}
            >
              {formatPercent(score)}
            </div>

            <span
              className={`status-pill ${riskClass(
                score
              )}`}
            >
              {riskLabel(score)} RISK
            </span>

            <p>
              Model:{" "}
              <code>
                {analysis?.prediction
                  ?.model ||
                  "logistic_regression"}
              </code>
            </p>
          </section>

          <section className="panel">
            <span className="eyebrow">
              SIGNALS FOUND IN THE REPOSITORY
            </span>
            <table className="feature-table">
              <thead>
                <tr><th>Check</th><th>Result</th></tr>
              </thead>
              <tbody>
                {Object.entries(features).map(([name, value]) => {
                  const [text, tone] = describeFeature(name, value);
                  return (
                    <tr key={name}>
                      <td>{featureLabel(name)}</td>
                      <td><span className={`feature-value ${tone}`}>{text}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </section>
        </div>

        <section className="panel">
          <span className="eyebrow">
            MODEL INPUTS
          </span>
          <p className="muted-text">
            The prototype model was trained on a controlled benchmark with
            binary inputs. Inputs marked "default" were unknown for this
            repository and use the benchmark default, so they do not imply
            compatibility.
          </p>
          <div className="model-input-grid">
            {Object.entries(analysis?.prediction?.features || {}).map(([name, value]) => {
              const unknown = (analysis?.prediction?.unknown_input_features || []).includes(name);
              return (
                <div className={`model-input ${unknown ? "unknown" : ""}`} key={name}>
                  <span>{featureLabel(name)}</span>
                  <strong>{value}</strong>
                  <em>{unknown ? "default" : "from repository"}</em>
                </div>
              );
            })}
          </div>
          <details className="raw-json">
            <summary>Raw model output (JSON)</summary>
            <pre className="json-box">
              {JSON.stringify(analysis?.prediction || {}, null, 2)}
            </pre>
          </details>
        </section>
      </>
    );
  }

  function renderRetrieval() {
    return (
      <>
        <SectionHeader
          eyebrow="RETRIEVAL ENGINE"
          title="Retrieval pipeline"
          description="Repository chunking and lexical retrieval currently provide the deterministic baseline."
        />

        <div className="architecture-grid">
          {[
            [
              Box,
              "Repository",
              "Source files and configuration",
            ],
            [
              Layers3,
              "Chunking",
              "Small context windows with overlap",
            ],
            [
              Search,
              "Retriever",
              "Query against repository context",
            ],
            [
              BookOpen,
              "Evidence",
              `${evidence.length} contexts returned`,
            ],
          ].map(
            ([Icon, title, text], index) => (
              <div
                className="architecture-card"
                key={title}
              >
                <div className="architecture-icon">
                  <Icon size={19} />
                </div>

                <span>
                  0{index + 1}
                </span>

                <strong>{title}</strong>

                <p>{text}</p>
              </div>
            )
          )}
        </div>

        <section className="panel">
          <SectionHeader
            eyebrow="CURRENT QUERY"
            title="Retrieval context"
          />

          <div className="query-box">
            <Search size={17} />

            <code>
              {analysis?.retrieval_query || "No analysis yet"}
            </code>
          </div>

          <p className="muted-text query-note">
            {analysis?.question
              ? `Your question: “${analysis.question}”`
              : "No question was asked, so the default runtime and dependency query was used."}{" "}
            Retriever: {analysis?.retrieval_status || "—"} ·{" "}
            {evidence.length} contexts returned from {repoName}.
          </p>
        </section>
      </>
    );
  }

  function renderDeveloper() {
    return (
      <>
        <SectionHeader
          eyebrow="DEVELOPER"
          title="ReproLens system status"
          description="Service-level view for the local development environment."
        />

        <div className="service-grid">
          {[
            [
              Activity,
              "FastAPI",
              STATIC_DATA
                ? "Not used by the static snapshot"
                : apiStatus
                  ? `v${apiStatus.version} · ${apiStatus.working_directory}`
                  : "127.0.0.1:8000",
              STATIC_DATA ? "Snapshot" : apiStatus ? "Connected" : "Unreachable",
            ],
            [
              BarChart3,
              "Prediction",
              analysis?.prediction?.model || "Benchmark model",
              modelRows.length ? `${modelRows.length} models` : "Not loaded",
            ],
            [
              Search,
              "RAG",
              `Retriever: ${analysis?.retrieval_status || "—"}`,
              `${evidence.length} contexts`,
            ],
            [
              Network,
              "Sourcegraph",
              apiStatus?.sourcegraph
                ? `${apiStatus.sourcegraph.endpoint}${apiStatus.sourcegraph.token_configured ? " · token" : " · anonymous public search"}`
                : "Public code search",
              analysis?.sourcegraph_status || "—",
            ],
            [
              Sparkles,
              "LLM",
              llmConfigured
                ? `${apiStatus?.llm?.provider || "CI"} · ${apiStatus?.llm?.model || "snapshot"}`
                : "No provider configured",
              llmConfigured ? "Configured" : "Off",
            ],
            [
              GitCommitHorizontal,
              "Git",
              analysis?.repository_url || "No GitHub remote",
              analysis?.repository_url ? "GitHub" : "Local",
            ],
          ].map(
            ([
              Icon,
              name,
              description,
              status,
            ]) => (
              <div
                className="service-card"
                key={name}
              >
                <div className="service-icon">
                  <Icon size={18} />
                </div>

                <div>
                  <strong>{name}</strong>
                  <span>{description}</span>
                </div>

                <em>{status}</em>
              </div>
            )
          )}
        </div>

        <section className="panel">
          <SectionHeader
            eyebrow="API"
            title="Available endpoints"
          />

          <div className="endpoint-list">
            <div>
              <code>GET</code>
              <span>/health</span>
              <em>Service health</em>
            </div>

            <div>
              <code>POST</code>
              <span>/analyze</span>
              <em>
                Analyse a local folder or a GitHub URL
              </em>
            </div>

            <div>
              <code>GET</code>
              <span>/status</span>
              <em>
                Live configuration (no secrets)
              </em>
            </div>

            <div>
              <code>GET</code>
              <span>/models</span>
              <em>
                Model benchmark results (Experiment A and B)
              </em>
            </div>

            <div>
              <code>GET</code>
              <span>/scenarios</span>
              <em>
                The four built-in demo repositories, analysed
              </em>
            </div>
          </div>
        </section>
      </>
    );
  }

  function renderContent() {
    if (!analysis && ["analysis", "evidence", "ci", "prediction", "retrieval"].includes(active)) {
      return renderNoAnalysis();
    }
    switch (active) {
      case "pipeline":
        return renderPipeline();

      case "analysis":
        return renderAnalysis();

      case "models":
        return renderModels();

      case "evidence":
        return renderEvidence();

      case "ci":
        return renderCI();

      case "prediction":
        return renderPrediction();

      case "retrieval":
        return renderRetrieval();

      case "developer":
        return renderDeveloper();

      default:
        return renderOverview();
    }
  }

  if (loading) {
    return (
      <div className="loading-screen">
        <div className="loading-logo">
          <div className="logo-mark">
            <Sparkles size={18} />
          </div>

          <span>REPROLENS</span>
        </div>

        <div className="loading-line">
          <span />
        </div>

        <p>
          Initializing environment
          intelligence…
        </p>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="logo-mark">
            <Sparkles size={17} />
          </div>

          <div>
            <strong>REPROLENS</strong>
            <span>DEV INTELLIGENCE</span>
          </div>
        </div>

        <button
          className="repo-switcher"
          type="button"
          title="Analyse another repository (Ctrl+K)"
          onClick={focusRepository}
          disabled={STATIC_DATA}
        >
          <div className="repo-avatar">
            {analysis ? repoName.charAt(0).toUpperCase() : "+"}
          </div>

          <div>
            <strong>{analysis ? repoName : "No repository yet"}</strong>
            <span>
              {!analysis
                ? "enter one above"
                : STATIC_DATA
                ? `snapshot · ${(snapshot?.commit || "").slice(0, 7)}`
                : analysis?.demo_scenario
                  ? "built-in demo repository"
                  : analysis?.repository_url
                    ? "GitHub"
                    : "local folder"}
            </span>
          </div>

          <ChevronRight size={14} />
        </button>

        <nav>
          <span className="nav-label">
            WORKSPACE
          </span>

          {NAV.map(
            ({
              id,
              label,
              icon: Icon,
            }) => (
              <button
                className={`nav-item ${
                  active === id
                    ? "active"
                    : ""
                }`}
                key={id}
                onClick={() =>
                  setActive(id)
                }
              >
                <Icon size={16} />
                <span>{label}</span>
              </button>
            )
          )}

          <span className="nav-label second">
            SYSTEM
          </span>

          {SECONDARY.map(
            ({
              id,
              label,
              icon: Icon,
            }) => (
              <button
                className={`nav-item ${
                  active === id
                    ? "active"
                    : ""
                }`}
                key={id}
                onClick={() =>
                  setActive(id)
                }
              >
                <Icon size={16} />
                <span>{label}</span>
              </button>
            )
          )}
        </nav>

        <div className="sidebar-bottom">
          <div className="api-status">
            <span
              className={`live-dot ${
                STATIC_DATA || apiStatus ? "" : "offline"
              }`}
            />

            <div>
              <strong>
                {STATIC_DATA
                  ? "Static CI snapshot"
                  : apiStatus
                    ? "API connected"
                    : "API not reachable"}
              </strong>

              <span>
                {STATIC_DATA ? "GitHub Pages" : "127.0.0.1:8000"}
              </span>
            </div>
          </div>

          <div className="version">
            <span>ReproLens</span>
            <code>v0.3.0</code>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>ReproLens</span>

            <ChevronRight size={13} />

            <strong>
              {
                NAV.concat(
                  SECONDARY
                ).find(
                  (item) =>
                    item.id === active
                )?.label
              }
            </strong>
          </div>

          <div className="topbar-actions">
            {STATIC_DATA && snapshot && (
              <a
                className="search-pill"
                href={snapshot.run_url || undefined}
                target="_blank"
                rel="noreferrer"
                title={`Generated ${snapshot.generated_at}`}
              >
                <span>
                  CI snapshot · commit{" "}
                  {(snapshot.commit || "local").slice(0, 7)}
                </span>
              </a>
            )}
            {!STATIC_DATA && (
              <button
                className="search-pill"
                onClick={focusRepository}
              >
                <Search size={14} />
                <span>Analyse a repository</span>
                <kbd>Ctrl K</kbd>
              </button>
            )}

            <div className="avatar">
              RC
            </div>
          </div>
        </header>

        <div className="content">
          {error && (
            <div className="error-banner">
              <XCircle size={18} />

              <div>
                <strong>
                  Request failed
                </strong>

                <span>{error}</span>
              </div>

              <button
                onClick={() => {
                  void rerun(useLlm, draft);
                }}
              >
                Retry
              </button>
            </div>
          )}

          {renderAnalyzeBar()}

          {renderProgress()}

          {/* While an analysis runs, the previous result is hidden so it is
              not mistaken for the new one; pages that do not depend on the
              analysis stay visible. */}
          {progress?.running && !["pipeline", "models", "developer"].includes(active)
            ? null
            : renderContent()}
        </div>

        <footer className="footer">
          <span>
            <span className={`live-dot ${error ? "offline" : ""}`} />
            {error
              ? "Last request failed"
              : lastRun
                ? `Last analysis ${lastRun.toLocaleTimeString()} · ${repoName}`
                : "Ready"}
          </span>

          <span>
            Controlled benchmark ·{" "}
            {models?.dataset_size ?? 20}{" "}
            examples
          </span>
        </footer>
      </main>
    </div>
  );
}