"""
Deterministic evidence validator for ReproLens LLM explanations.

After an LLM generates an explanation, this module checks it against the same
evidence bundle the prompt was built from (``evidence_bundle``):

1. Citation IDs ([F#], [C#], [R#]) must exist in the bundle.
2. Cited file paths must be fingerprint evidence or a retrieved context that
   was shown to the model; invented paths (including extensionless ones such
   as ``Makefile`` or ``.github/workflows/ci``) are flagged.
3. Test or fixture context must not be presented as active configuration.
4. Numeric claims about compatibility features must equal the structured
   value, whatever markdown or filler words surround them; null features
   must not be given a known value.
5. Values attached to a cited fact must be recorded in that fact (with
   accepted paraphrases such as "3.11 or newer" for ``>=3.11``).
6. Pass/fail wording about a check must agree with its outcome; unknown
   checks must not be described as passing or failing.
7. Uncited claims that CI declares a different runtime version than the one
   recorded are flagged.
8. Known role confusions are flagged: a Docker base image presented as CI
   configuration, a requirement presented as a CI or installed version, and a
   CI runner label presented as a language runtime.
9. Declared versions must not be described as observed runtimes when no
   runtime was observed.
10. Wording about conflicting CI declarations must match the per-value
    results ("at least one" versus "all"/"none").
11. With the user's question supplied: the response must begin with
    "Answer:"; a yes/no question needs a leading Yes/No/Unknown that agrees
    with the relevant check outcome, any other question an Answer that cites
    evidence or states a recorded value; the asked runtime and the relevant
    evidence must be engaged somewhere in the response (not only in the
    Answer section); it must not lead with an unrelated prediction verdict.
12. Check attribution: a cited [C#] must not be paired with another check's
    name or value, a sentence naming a check is judged against that check,
    and a named CI value must be given its recorded per-value result.
13. Declarations: claiming CI declares no version when it declares a literal
    one, or blaming an unknown declaration on the runtime not being
    observed, is flagged.
14. Uncertainty: "none identified", "no unknowns", "Verification steps: none
    required" and similar claims are flagged while relevant checks are
    unknown or no runtime was observed; a question that asks about
    uncertainty must get a statement of what is unknown.
15. With the prediction supplied: a risk question must report the recorded
    risk score, and any stated score or class must match it.

Verification instructions ("Verify that Python 3.11 is installed") are not
read as pass/fail or observation claims; the instruction verbs are a short
fixed list, and role confusion and fact values are still checked in them.

These are bounded pattern checks, not natural-language understanding. A
passing result means none of these specific defects was found; it does not
prove that every statement, role description or line of reasoning is right.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evidence_bundle import (
    build_evidence_bundle,
    citable_paths,
    question_concerns_prediction,
    relevant_checks,
    source_file,
)
from .rag_service import classify_source
from ..version_constraints import npm_requirement_violation, requirement_violation


@dataclass
class ValidationResult:
    valid: bool
    violations: list[str] = field(default_factory=list)
    safe_fallback: str = ""


# Features that are reported as null-contradictions even when the key is
# absent from the feature dictionary.
_NULL_FEATURES_TO_WATCH = frozenset(
    {
        "os_match",
        "architecture_match",
        "libc_match",
        "python_version_match",
        "node_version_match",
        "java_version_match",
        "ruby_version_match",
        "python_declaration_version_match",
        "node_declaration_version_match",
        "python_requirement_violation",
        "node_requirement_violation",
        "java_requirement_violation",
        "dependency_environment_conflict",
        "required_env_missing",
        "resource_constraint_detected",
    }
)

_RUNTIMES = ("python", "node", "java", "ruby")
_RUNTIME_WORD = r"(?:python|node(?:\.js)?|java|ruby)"

# ── Paths ─────────────────────────────────────────────────────────────────────

_EXTENSIONS = (
    "toml|ya?ml|json|cfg|ini|txt|lock|py|jsx?|tsx?|mjs|cjs|md|rst|xml|gradle|kts"
)
_PATH_RE = re.compile(
    r"(?<![\w@/.-])((?:[\w.-]+/)*[\w-][\w.-]*\.(?:" + _EXTENSIONS + r"))(?![\w-])",
    re.IGNORECASE,
)
_NAMED_CONFIG_RE = re.compile(
    r"(?<![\w./-])((?:[\w.-]+/)*(?:Dockerfile|Containerfile|Pipfile|Makefile|"
    r"Jenkinsfile|Procfile|Gemfile|Vagrantfile|\.nvmrc|\.node-version|"
    r"\.python-version|\.ruby-version|\.tool-versions))(?![\w.-])"
)
# CI configuration paths without an extension, e.g. ".github/workflows/ci".
_CI_DIR_PATH_RE = re.compile(
    r"(?<![\w@/.:-])(\.(?:github|gitlab|circleci)/[\w./-]*[\w-])(?![\w.-]*\.(?:"
    + _EXTENSIONS + r")\b)",
    re.IGNORECASE,
)
# Prose names that look like file names.
_NOT_PATHS = frozenset(
    {"node.js", "next.js", "vue.js", "nuxt.js", "express.js", "three.js", "d3.js"}
)

# ── Citations, quotes and sentences ──────────────────────────────────────────

_ID_GROUP_RE = re.compile(r"\[([^\[\]]{1,80})\]")
_ID_RE = re.compile(r"^\s*([FCR])(\d+)\s*$")
_QUOTED_RE = re.compile(r"`([^`]+)`|\"([^\"]+)\"")
_SENTENCE_RE = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\betc\.)(?<!\bvs\.)(?<=[.!?])\s+|\n+"
)

# ── Outcome wording ──────────────────────────────────────────────────────────

_NEGATION_BEFORE_RE = re.compile(
    r"(?:\b(?:no|not|never|without)\b|n't)\W+(?:\w+\W+){0,2}$", re.IGNORECASE
)
# A pass/fail word inside a hypothetical clause is not a claim about the
# recorded result ("Python 3.10 would fail", "whether it violates ...").
_HYPOTHETICAL_BEFORE_RE = re.compile(
    r"\b(?:would|could|whether|if|unless|suppose|hypothetically)\b[^,;:.]*$",
    re.IGNORECASE,
)
_FAIL_RE = re.compile(
    r"\b(?:violat\w*|mismatch\w*|incompatib\w*|differ\w*|fail(?:s|ed|ing|ure)?|"
    r"unsatisf\w*)\b"
    r"|\b(?:does|do|did|is|are|was|were)\s+not\s+(?:match|satisf\w*|meet|met|compatible)\b"
    r"|n't\s+(?:match|satisf\w*|meet|compatible)\b",
    re.IGNORECASE,
)
_PASS_RE = re.compile(
    r"\b(?:satisf(?:ies|ied|y|ying)|(?:is|are|was|were)\s+met|requirement\s+met|"
    r"compatible|match(?:es|ed)?|pass(?:es|ed)?|identical|same|consistent)\b",
    re.IGNORECASE,
)
# Statements that a check itself is unknown (consistent with an unknown outcome).
_STATES_UNKNOWN_RE = re.compile(
    r"\b(?:unknown|undetermined|not\s+evaluable|unverified|unclear|unavailable|"
    r"(?:cannot|could\s+not)\s+be\s+(?:determined|established|evaluated|checked)|"
    r"not\s+(?:been\s+)?(?:observed|recorded|evaluated|checked|available)|"
    r"no\s+(?:\w+\s+)?(?:evidence|data))\b",
    re.IGNORECASE,
)
# Natural-language names for platform checks.
_CHECK_ALIASES = {
    "os_match": re.compile(r"\b(?:operating\s+systems?|os|platforms?)\b", re.IGNORECASE),
    "architecture_match": re.compile(r"\b(?:cpu\s+)?architectures?\b", re.IGNORECASE),
    "libc_match": re.compile(r"\b(?:libc|glibc|musl)\b", re.IGNORECASE),
}
_REQUIREMENT_WORDS_RE = re.compile(
    r"\b(?:requirement|requires|requires-python|constraint|engines)\b", re.IGNORECASE
)

# ── Conflicts ────────────────────────────────────────────────────────────────

_EXISTENTIAL_RE = re.compile(
    r"\b(?:at\s+least\s+one|one\s+or\s+more|some|only\s+one|one\s+of|not\s+all|"
    r"\d+\s+of\s+\d+)\b",
    re.IGNORECASE,
)
_NONE_RE = re.compile(
    r"\b(?:no|none\s+of\s+the)\s+(?:recorded\s+)?(?:ci\s+)?(?:workflows?|jobs?|declarations?)\b",
    re.IGNORECASE,
)
_UNIVERSAL_RE = re.compile(
    r"\b(?:all|every|each|both)\b[^.]{0,60}?\b(?:workflows?|jobs?|declarations?|ci)\b"
    r"|\b(?:workflows|jobs|declarations)\b",
    re.IGNORECASE,
)

# ── Roles and runtime claims ─────────────────────────────────────────────────

_CI_CUE_RE = re.compile(
    r"\b(?:ci|github\s+actions|workflows?|setup-python|setup-node|setup-java|pipeline)\b",
    re.IGNORECASE,
)
_REQUIREMENT_CUE_RE = re.compile(
    r"\b(?:requires|requirement|required|constraint|requires-python|supports?|"
    r"supported|allows?|minimum|at\s+least|or\s+(?:newer|later|higher|above|greater))\b"
    r"|[<>]=?",
    re.IGNORECASE,
)
_DOCKER_CUE_RE = re.compile(
    r"\b(?:dockerfile|docker|base\s+image|container|image)\b", re.IGNORECASE
)
_PIN_WORDS_RE = re.compile(
    r"\b(?:pinned|pins?|configured|configures|declares?|declared|sets?|uses|"
    r"installed|installs|runs?)\b",
    re.IGNORECASE,
)
_RUNTIME_ROLE_RE = re.compile(
    r"\b" + _RUNTIME_WORD + r"\b[^.]{0,30}\b(?:runtime|interpreter)\b"
    r"|\b(?:runtime|interpreter)\b[^.]{0,30}\b" + _RUNTIME_WORD + r"\b",
    re.IGNORECASE,
)
_RUNTIME_VERSION_RE = re.compile(
    r"\b(" + _RUNTIME_WORD + r")\s*v?(\d+(?:\.\d+)*)\b", re.IGNORECASE
)
_OBSERVATION_CLAIM_RES = (
    re.compile(
        r"\b(?:observed|installed|measured|detected|running|executing)\b[^.]{0,40}?"
        r"\bv?\d+\.\d+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bruns?\s+(?:on\s+|with\s+|under\s+)?" + _RUNTIME_WORD + r"\s*v?\d+(?:\.\d+)*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b" + _RUNTIME_WORD + r"\s*v?\d+(?:\.\d+)*\s+(?:is|was)\s+"
        r"(?:used|installed|running|executed|present|available)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bruntime\s+(?:is|was|=|:)\s*(?:python\s*|node\s*|v)?\d+\.\d+", re.IGNORECASE
    ),
)
# Only explicit statements that the runtime was not observed, or that the
# version is merely declared/expected, neutralise an observation claim.
_OBSERVATION_DISCLAIMER_RE = re.compile(
    r"\b(?:not\s+(?:been\s+)?(?:observed|measured|recorded|verified|confirmed)|"
    r"no\s+runtime\s+was\s+observed|unobserved|unverified|unknown|"
    r"(?:does|do)\s+not\s+(?:prove|show|confirm)|cannot\s+(?:confirm|prove|verify)|"
    r"would|should|is\s+expected\s+to|(?:is|are)\s+(?:declared|configured)\s+to)\b",
    re.IGNORECASE,
)
# Sentences that instruct the developer to perform a check. A leading section
# header ("Verification steps: Record ...") or list marker is allowed, so a
# recommendation such as "Verify that Python 3.11 is installed" is not read as
# a pass/fail or observation claim. The verb list stays narrow: "Ensure the
# installed Python 3.11 ..." presupposes an installation and is still checked.
# Role confusion is checked inside instructions too ("compare with the CI
# version (python:3.11-slim)" still mislabels the Docker image).
_IMPERATIVE_RE = re.compile(
    r"^[\s\-*•\d.)]*"
    r"(?:\W*(?:verification\s+steps?|next\s+steps?|recommendations?)\W*:[\s\-*•\d.)]*)?"
    r"(?:record|run|compare|check|verify|measure|inspect|confirm)\b",
    re.IGNORECASE,
)

# ── Question awareness ───────────────────────────────────────────────────────

_PREDICTION_TALK_RE = re.compile(
    r"risk\s+score|prediction\s+class|prototype\s+prediction|risk\s+class|"
    r"higher-risk|lower-risk",
    re.IGNORECASE,
)
_SECTION_HEADER_RE = re.compile(
    r"^\W*(?:evidence|how it was determined|unknowns and limitations|"
    r"verification steps|prediction)\W*:", re.IGNORECASE | re.MULTILINE
)
_YES_NO_QUESTION_RE = re.compile(
    r"^\W*(?:does|do|did|is|are|was|were|can|could|will|would|should|has|have)\b",
    re.IGNORECASE,
)
_NEGATIVE_QUESTION_RE = re.compile(
    r"\b(?:violat\w*|conflict\w*|incompatib\w*|mismatch\w*|differ\w*|break\w*|fail\w*)\b",
    re.IGNORECASE,
)
_ANSWER_LEAD_RE = re.compile(
    r"^\W*answer\W*:\W*(yes|no|unknown|unclear|it\s+cannot\s+be\s+determined|"
    r"cannot\s+be\s+determined)\b",
    re.IGNORECASE,
)
_DIMENSION_FIELDS = {
    "os": {"os", "os_version", "ci_runner", "docker_base_image", "devcontainer_image"},
    "architecture": {"architecture"},
    "libc": {"libc"},
}
_DECISIVE_ORDER = (
    "_requirement_violation",
    "_declaration_version_match",
    "_version_match",
)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _plain(text: str) -> str:
    """Remove markdown emphasis and code markers that hide claims."""
    return text.replace("`", "").replace("**", "").replace("__", "")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s and s.strip()]


def _cited_paths(text: str) -> list[str]:
    normalised = re.sub(r"\\+", "/", text)
    found = []
    for regex in (_PATH_RE, _NAMED_CONFIG_RE, _CI_DIR_PATH_RE):
        for match in regex.finditer(normalised):
            token = match.group(1)
            if token.lower() in _NOT_PATHS:
                continue
            found.append(token[2:] if token.startswith("./") else token)
    return found


def _supported_kind(token: str, citable: dict[str, str]) -> str | None:
    lowered = token.lower().rstrip("/")
    if lowered in citable:
        return citable[lowered]
    for path, kind in citable.items():
        if path.endswith("/" + lowered):
            return kind
        if path.startswith(lowered + "/"):
            return "directory"  # a directory that contains cited evidence
    return None


def _cited_ids(text: str) -> list[str]:
    ids = []
    for group in _ID_GROUP_RE.finditer(text):
        for part in re.split(r"[,;]", group.group(1)):
            match = _ID_RE.match(part)
            if match:
                ids.append(match.group(1) + match.group(2))
    return ids


def _live_hits(regex: re.Pattern, sentence: str) -> tuple[list, list]:
    """Return (asserted, negated) matches, ignoring hypothetical clauses."""
    asserted, negated = [], []
    for match in regex.finditer(sentence):
        before = sentence[: match.start()]
        if _HYPOTHETICAL_BEFORE_RE.search(before):
            continue
        (negated if _NEGATION_BEFORE_RE.search(before) else asserted).append(match)
    return asserted, negated


def _claimed_outcome(sentence: str) -> str | None:
    """'passed', 'failed' or None for no / mixed pass-fail wording."""
    fails, negated_fails = _live_hits(_FAIL_RE, sentence)
    passes, _negated_passes = _live_hits(_PASS_RE, sentence)
    # "no violation", "does not violate": a negated failure is a pass claim.
    if fails and not passes:
        return "failed"
    if (passes or negated_fails) and not fails:
        return "passed"
    return None


def _referenced_checks(sentence: str, checks: list[dict]) -> list[dict]:
    """Checks a sentence is about.

    Explicit references (a cited [C#] ID, the feature name or a platform
    alias) take precedence. Only when there are none is a requirement check
    inferred from "<runtime> ... requirement" wording, so a sentence that names
    one check is judged against that check and not against a related one.
    """
    lowered = sentence.lower()
    cited = set(_cited_ids(sentence))
    explicit, inferred = [], []
    for check in checks:
        feature = check["feature"]
        alias = _CHECK_ALIASES.get(feature)
        if (
            check["id"] in cited
            or re.search(r"\b" + re.escape(feature) + r"\b", lowered)
            or feature.replace("_", " ") in lowered
            or (alias is not None and alias.search(sentence))
        ):
            explicit.append(check)
            continue
        runtime = feature.split("_", 1)[0]
        if (
            feature.endswith("_requirement_violation")
            and re.search(r"\b" + runtime + r"\b", lowered)
            and _REQUIREMENT_WORDS_RE.search(lowered)
        ):
            inferred.append(check)
    return explicit or inferred


def _fact_values_lower(fact: dict) -> set[str]:
    if isinstance(fact.get("declared_values"), list):
        return {str(e["value"]).strip().lower() for e in fact["declared_values"]}
    return {str(fact["value"]).strip().lower()} if "value" in fact else set()


def _fact_sources(fact: dict) -> list[str]:
    sources = list(fact.get("sources") or [])
    if isinstance(fact.get("declared_values"), list):
        for entry in fact["declared_values"]:
            sources.extend(entry["sources"])
    return sources


def _ci_declared_values(bundle: dict, runtime: str) -> set[str]:
    ci_label = bundle["fingerprint_labels"]["ci"]
    values: set[str] = set()
    for fact in bundle["facts"]:
        if (
            fact["fingerprint"] == ci_label
            and fact["section"] == "runtime_declarations"
            and fact["field"] == runtime
        ):
            values |= _fact_values_lower(fact)
    return values


def _version_matches(claimed: str, recorded: set[str]) -> bool:
    """True if a claimed version equals or refines/abbreviates a recorded one."""
    claimed = claimed.lower().lstrip("v")
    for value in recorded:
        value = value.lstrip("v")
        if claimed == value or claimed.startswith(value + ".") or value.startswith(claimed + "."):
            return True
    return False


# ── Individual checks ─────────────────────────────────────────────────────────


def _check_citation_ids(explanation: str, bundle: dict) -> list[str]:
    known = {f["id"] for f in bundle["facts"]} | {c["id"] for c in bundle["checks"]} | {
        r["id"] for r in bundle["retrieved"]
    }
    return [
        f"Explanation cites evidence ID [{cid}], which was not supplied to the model."
        for cid in dict.fromkeys(_cited_ids(explanation))
        if cid not in known
    ]


def _check_path_citations(
    explanation: str, repo_root: Path | None, citable: dict[str, str]
) -> list[str]:
    violations: list[str] = []
    for token in dict.fromkeys(_cited_paths(explanation)):
        if _supported_kind(token, citable) is not None:
            continue
        exists_on_disk = repo_root is not None and (repo_root / token).exists()
        if not exists_on_disk:
            violations.append(
                f"Explanation cites path '{token}' which is not in fingerprint "
                f"evidence, not in retrieved context, and does not exist in "
                f"the repository. Potential hallucination."
            )
        else:
            violations.append(
                f"Explanation cites path '{token}' which exists on disk but was "
                f"not provided as fingerprint evidence or retrieved context. "
                f"The file's existence does not validate the claim."
            )
    return violations


def _check_test_context_as_configuration(
    explanation: str, bundle: dict, citable: dict[str, str]
) -> list[str]:
    retrieved_types = {r["id"]: r["source_type"] for r in bundle["retrieved"]}
    assertion = re.compile(
        r"\b(?:declar\w*|configur\w*|sets?|pins?|specif\w*|requires?|uses|"
        r"install\w*|active|python-version|node-version|requires-python)\b",
        re.IGNORECASE,
    )
    disclaimer = re.compile(
        r"\b(?:tests?|fixtures?|mocks?|examples?|samples?|not\s+(?:the\s+)?active|"
        r"does\s+not\s+establish|only\s+describes?)\b",
        re.IGNORECASE,
    )
    violations = []
    for sentence in _sentences(explanation):
        test_refs = [
            cid for cid in _cited_ids(sentence) if retrieved_types.get(cid) == "test"
        ]
        for token in _cited_paths(sentence):
            kind = _supported_kind(token, citable) or classify_source(token)
            if kind == "test":
                test_refs.append(token)
        if not test_refs:
            continue
        # Judge the wording without the cited paths/IDs themselves, whose
        # names (e.g. tests/fixtures/...) would otherwise act as disclaimers.
        prose = _ID_GROUP_RE.sub(" ", re.sub(r"\\+", "/", sentence))
        for token in _cited_paths(sentence):
            prose = prose.replace(token, " ")
        if assertion.search(prose) and not disclaimer.search(prose):
            violations.append(
                f"Explanation presents test or fixture context ({', '.join(test_refs)}) "
                "as active configuration."
            )
    return violations


_FILLER = (
    r"(?:\s*(?:==|=|:|->|→|\(|\b(?:is|was|were|are|equals?|of|be|to|found|"
    r"reported|recorded|as|has|had|a|value|set|shows?|returns?|returned|gives?|"
    r"at|now|currently)\b)\s*){1,6}"
)


def _check_numeric_feature_claims(explanation: str, features: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    lower = _plain(explanation).lower()
    for feat in sorted(set(features) | _NULL_FEATURES_TO_WATCH):
        actual = features.get(feat)
        pattern = re.compile(
            r"\b" + re.escape(feat) + r"\b" + _FILLER
            + r"(-?\d+(?:\.\d+)?|null|none|true|false|unknown)\b"
        )
        for match in pattern.finditer(lower):
            claimed = match.group(1)
            if "." in claimed:
                continue  # a version number, not a feature value
            if actual is None or isinstance(actual, bool) or not isinstance(actual, (int, float)):
                if actual is None and claimed not in ("null", "none", "unknown"):
                    violations.append(
                        f"Feature '{feat}' is null in structured data but explanation "
                        f"claims value {claimed}. This contradicts the fingerprint."
                    )
                continue
            if claimed in ("null", "none", "unknown", "true", "false"):
                violations.append(
                    f"Feature '{feat}' is {actual} in structured data but explanation "
                    f"describes it as {claimed}."
                )
            elif int(claimed) != actual:
                violations.append(
                    f"Feature '{feat}' is {actual} in structured data but explanation "
                    f"claims value {claimed}."
                )
    return violations


def _per_value_consistent(sentence: str, check: dict, claimed: str | None) -> bool:
    """True if the sentence names recorded CI values whose results match the claim.

    Under conflicting declarations a check can fail overall while one value
    satisfies the requirement; a sentence about that value is not a claim
    about the overall outcome. A value named with the wrong result is not
    exempt.
    """
    wanted = {"passed": "satisfies", "failed": "violates"}.get(claimed or "")
    entries = _named_ci_values(sentence, check)
    return bool(wanted and entries) and all(e["result"] == wanted for e in entries)


_CONSTRAINT_EXPR_RE = re.compile(r"(?:>=|<=|>|<|==|~=|!=|\^|~)\s*v?\d+(?:\.\d+)*")


def _named_ci_values(sentence: str, check: dict) -> list[dict]:
    """per_ci_value entries whose CI value the sentence names (not inside a constraint)."""
    prose = _CONSTRAINT_EXPR_RE.sub(" ", sentence)
    return [
        e for e in check.get("per_ci_value") or []
        if re.search(r"(?<![\w.])" + re.escape(str(e["ci_value"])) + r"(?![\w]|\.\d)", prose)
    ]


def _check_per_value_claims(explanation: str, checks: list[dict]) -> list[str]:
    """A named CI value must be given its recorded result against the requirement."""
    violations = []
    for sentence in _sentences(_plain(explanation)):
        if _IMPERATIVE_RE.match(sentence) or not re.search(
            r"\b(?:satisf\w*|violat\w*|requirement|requires|constraint|engines)\b",
            sentence, re.IGNORECASE,
        ):
            continue
        claimed = _claimed_outcome(sentence)
        wanted = {"passed": "satisfies", "failed": "violates"}.get(claimed or "")
        if not wanted:
            continue
        for check in checks:
            wrong = [e for e in _named_ci_values(sentence, check) if e["result"] != wanted]
            if wrong:
                values = ", ".join(f"{e['ci_value']} {e['result']}" for e in wrong)
                violations.append(
                    f"Explanation describes CI value(s) as {'satisfying' if wanted == 'satisfies' else 'violating'} "
                    f"the requirement, but the recorded results are: {values}: \"{sentence[:160]}\""
                )
    return violations


def _without_paths(sentence: str) -> str:
    prose = re.sub(r"\\+", "/", sentence)
    for token in _cited_paths(prose):
        prose = prose.replace(token, " ")
    return re.sub(r"\S*\.github/\S*", " ", prose)


def _check_outcome_wording(explanation: str, checks: list[dict]) -> list[str]:
    violations: list[str] = []
    for sentence in _sentences(_plain(explanation)):
        if _IMPERATIVE_RE.match(sentence):
            continue  # a verification instruction, not a claim about the outcome
        referenced = _referenced_checks(sentence, checks)
        outcomes = {c["outcome"] for c in referenced}
        if len(outcomes) != 1:
            continue
        outcome = outcomes.pop()
        if outcome == "unknown" and _STATES_UNKNOWN_RE.search(sentence):
            continue  # saying the check is unknown is consistent
        claimed = _claimed_outcome(sentence)
        if claimed is None or claimed == outcome:
            continue
        if any(_per_value_consistent(sentence, c, claimed) for c in referenced):
            continue  # "CI value 3.12 satisfies the requirement": a per-value fact
        names = ", ".join(c["feature"] for c in referenced)
        state = "are unknown" if outcome == "unknown" else outcome
        violations.append(
            f"Check(s) {names} {state} in structured data but the "
            f"explanation describes them as {claimed}: \"{sentence[:160]}\""
        )
    return violations


def _value_supported(token: str, fact: dict, sentence: str) -> bool:
    values = _fact_values_lower(fact)
    t = token.strip().lower()
    if t in values:
        return True
    for value in values:
        # key = value forms such as requires-python = ">=3.11".
        if re.fullmatch(r"[\w.-]+\s*[:=]\s*[\"']?" + re.escape(value) + r"[\"']?", t):
            return True
        bound = re.fullmatch(r"(>=|>|<=|<)\s*(\S+)", value)
        if bound and t == bound.group(2):
            lower_bound = bound.group(1).startswith(">")
            paraphrase = (
                r"\b(?:or\s+(?:newer|later|higher|above|greater)|at\s+least|minimum|and\s+(?:newer|above))\b"
                if lower_bound
                else r"\b(?:below|older\s+than|earlier\s+than|less\s+than|before|up\s+to)\b"
            )
            if re.search(paraphrase, sentence, re.IGNORECASE):
                return True
    return False


def _is_value_like(token: str, feature_names: set[str]) -> bool:
    t = token.strip()
    if not re.search(r"\d", t) or len(t) > 40 or "/" in t:
        return False
    if _ID_RE.match(t) or re.search(r"\.(?:" + _EXTENSIONS + r")\b", t, re.IGNORECASE):
        return False
    return not any(name in t.lower() for name in feature_names)


def _check_fact_value_binding(explanation: str, bundle: dict) -> list[str]:
    """Flag values attached to cited facts that those facts do not record.

    Quoted or code-formatted values, comparison constraints, and runtime
    versions written next to a cited fact must be recorded in a cited fact.
    """
    facts = {f["id"]: f for f in bundle["facts"]}
    owners: dict[str, set[str]] = {}
    for fid, fact in facts.items():
        for value in _fact_values_lower(fact):
            owners.setdefault(value, set()).add(fid)
    feature_names = {c["feature"] for c in bundle["checks"]}
    violations = []
    for sentence in _sentences(explanation):
        cited = [facts[i] for i in dict.fromkeys(_cited_ids(sentence)) if i in facts]
        if not cited:
            continue
        candidates = [next(g for g in groups if g) for groups in _QUOTED_RE.findall(sentence)]
        plain = _plain(sentence)
        if any(f["section"] == "requirements" for f in cited):
            candidates += re.findall(r"(?:>=|<=|>|<|==|~=|!=)\s*\d+(?:\.\d+)*", plain)
        if any(f["section"] == "runtime_declarations" for f in cited):
            candidates += [m.group(2) for m in _RUNTIME_VERSION_RE.finditer(plain)]
        for candidate in dict.fromkeys(candidates):
            if not _is_value_like(candidate, feature_names):
                continue
            if any(_value_supported(candidate, f, plain) for f in cited):
                continue
            if any(
                f["section"] == "runtime_declarations"
                and _version_matches(candidate, _fact_values_lower(f))
                for f in cited
            ):
                continue
            quoted = re.sub(r"\s+", "", candidate.strip().lower())
            holders = owners.get(quoted, set()) | owners.get(candidate.strip().lower(), set())
            ids = ", ".join(f"[{f['id']}]" for f in cited)
            if holders:
                violations.append(
                    f"Explanation attributes value '{candidate.strip().lower()}' to {ids}, "
                    f"but that value belongs to {', '.join(f'[{h}]' for h in sorted(holders))}."
                )
            else:
                recorded = sorted(v for f in cited for v in _fact_values_lower(f))
                violations.append(
                    f"Explanation attributes value '{candidate.strip()}' to {ids}, "
                    f"which records {recorded}; the value is not in the evidence."
                )
    return violations


def _check_uncited_ci_versions(explanation: str, bundle: dict) -> list[str]:
    """Flag claims that CI declares a runtime version other than the recorded one."""
    violations = []
    for sentence in _sentences(_plain(explanation)):
        if not _CI_CUE_RE.search(sentence) or _REQUIREMENT_CUE_RE.search(sentence):
            continue
        if _DOCKER_CUE_RE.search(sentence) or _IMPERATIVE_RE.match(sentence):
            continue
        claims: dict[str, list[str]] = {}
        for match in _RUNTIME_VERSION_RE.finditer(sentence):
            runtime = match.group(1).lower().split(".")[0]
            claims.setdefault(runtime, []).append(match.group(2))
        for runtime, versions in claims.items():
            recorded = _ci_declared_values(bundle, runtime)
            if recorded and not any(_version_matches(v, recorded) for v in versions):
                violations.append(
                    f"Explanation states CI uses {runtime} {', '.join(versions)}, but the "
                    f"recorded CI declaration is {', '.join(sorted(recorded))}: "
                    f"\"{sentence[:160]}\""
                )
    return violations


def _check_role_confusion(explanation: str, bundle: dict) -> list[str]:
    """Flag the known role confusions between platform, requirement and runtime facts.

    Targets specific, observed failure patterns only; it cannot verify role
    descriptions in arbitrary prose.
    """
    docker = [str(f["value"]).lower() for f in bundle["facts"]
              if f["field"] == "docker_base_image" and "value" in f]
    runners = [str(f["value"]).lower() for f in bundle["facts"]
               if f["field"] == "ci_runner" and "value" in f]
    requirements = [str(f["value"]).lower() for f in bundle["facts"]
                    if f["section"] == "requirements" and "value" in f]
    violations = []
    for sentence in _sentences(_plain(explanation)):
        lowered = sentence.lower()
        prose = _ID_GROUP_RE.sub(" ", lowered)
        if any(v in lowered for v in docker) and _CI_CUE_RE.search(prose) and not _DOCKER_CUE_RE.search(prose):
            violations.append(
                "Explanation presents the Dockerfile base image as CI configuration: "
                f"\"{sentence[:160]}\""
            )
        # An instruction to check a version against the constraint ("Check
        # whether the installed interpreter satisfies >=3.11") is not a pin.
        if not _IMPERATIVE_RE.match(sentence) and any(v and v in lowered for v in requirements) and (
            _CI_CUE_RE.search(prose) or re.search(r"\binstalled\b", prose)
        ) and _PIN_WORDS_RE.search(prose) and not re.search(
            r"\b(?:requires|requirement|required|constraint|requires-python|supports?|"
            r"supported|allows?)\b", prose
        ):
            violations.append(
                "Explanation presents a project requirement (a constraint) as a CI or "
                f"installed version: \"{sentence[:160]}\""
            )
        if any(v in lowered for v in runners) and _RUNTIME_ROLE_RE.search(prose) and not re.search(
            r"\bnot\b|n't", prose
        ):
            violations.append(
                "Explanation presents the CI runner label (an operating-system image) "
                f"as a language runtime: \"{sentence[:160]}\""
            )
    return violations


def _check_runtime_claims(explanation: str, bundle: dict) -> list[str]:
    if bundle["observed_runtimes_recorded"]:
        return []
    violations = []
    for sentence in _sentences(_plain(explanation)):
        if _IMPERATIVE_RE.match(sentence):
            continue  # a verification instruction, not an observation claim
        if any(r.search(sentence) for r in _OBSERVATION_CLAIM_RES) and not (
            _OBSERVATION_DISCLAIMER_RE.search(sentence)
        ):
            violations.append(
                "Explanation describes a runtime version as observed, but no "
                f"runtime was observed (only declarations): \"{sentence[:160]}\""
            )
    return violations


def _check_conflict_wording(explanation: str, checks: list[dict]) -> list[str]:
    violations = []
    for check in checks:
        per_value = check.get("per_ci_value") or []
        if len(per_value) < 2:
            continue
        results = {p["result"] for p in per_value}
        runtime = check["feature"].split("_", 1)[0]
        for sentence in _sentences(_plain(explanation)):
            if _IMPERATIVE_RE.match(sentence):
                continue
            if not re.search(r"\b" + runtime + r"\b", sentence, re.IGNORECASE) and (
                check["feature"] not in sentence.lower()
            ):
                continue
            if _EXISTENTIAL_RE.search(sentence):
                claimed = _claimed_outcome(sentence)
                needed = {"failed": "violates", "passed": "satisfies"}.get(claimed)
                if needed and needed not in results:
                    violations.append(
                        f"Explanation says some CI declaration {needed} the {runtime} "
                        f"requirement, but none does: \"{sentence[:160]}\""
                    )
                continue
            if _NONE_RE.search(sentence):
                # The "no" is the quantifier here, so count pass/fail words
                # whether or not it also reads as their negation.
                passes = sum(_live_hits(_PASS_RE, sentence), [])
                fails = sum(_live_hits(_FAIL_RE, sentence), [])
                # "no workflow satisfies" = all violate; "no workflow violates" = all satisfy.
                implied = "violates" if passes and not fails else "satisfies" if fails and not passes else None
                if implied and results != {implied}:
                    violations.append(
                        f"Explanation implies every CI declaration {implied} the {runtime} "
                        f"requirement, but the recorded values differ: \"{sentence[:160]}\""
                    )
                continue
            # A path such as .github/workflows/b.yml is not a quantifier.
            if not _UNIVERSAL_RE.search(_without_paths(sentence)):
                continue
            claimed = _claimed_outcome(sentence)
            if _per_value_consistent(sentence, check, claimed):
                continue
            if claimed == "failed" and results != {"violates"}:
                violations.append(
                    "Explanation implies every CI declaration violates the "
                    f"{runtime} requirement, but only some recorded values do: "
                    f"\"{sentence[:160]}\""
                )
            elif claimed == "passed" and results != {"satisfies"}:
                violations.append(
                    "Explanation implies every CI declaration satisfies the "
                    f"{runtime} requirement, but not every recorded value does: "
                    f"\"{sentence[:160]}\""
                )
    return violations


# ── Phase 3.2: attribution, declarations, uncertainty and prediction ─────────

_FEATURE_TOKEN = r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+"
_ID_THEN_FEATURE_RE = re.compile(
    r"\[\s*(C\d+)\s*\]\s*(?:[:=\-–]\s*)?(?:the\s+)?(?:check\s+)?(" + _FEATURE_TOKEN + r")\b",
    re.IGNORECASE,
)
_FEATURE_THEN_ID_RE = re.compile(
    r"\b(" + _FEATURE_TOKEN + r")\s*(?:check\s*)?\(?\[\s*(C\d+)\s*\]", re.IGNORECASE
)
_ID_VALUE_RE = re.compile(
    r"\[\s*(C\d+)\s*\]\s*(?:" + _FEATURE_TOKEN + r"\s*)?(?:=|:|is)\s*(-?\d+|null|none)\b",
    re.IGNORECASE,
)


def _check_check_attribution(explanation: str, bundle: dict) -> list[str]:
    """Flag a cited check ID paired with another check's name or value."""
    checks = {c["id"]: c for c in bundle["checks"]}
    names = {c["feature"] for c in bundle["checks"]}
    plain = _plain(explanation)
    violations = []
    pairs = [(m.group(1).upper(), m.group(2).lower()) for m in _ID_THEN_FEATURE_RE.finditer(plain)]
    pairs += [(m.group(2).upper(), m.group(1).lower()) for m in _FEATURE_THEN_ID_RE.finditer(plain)]
    for cid, feature in dict.fromkeys(pairs):
        check = checks.get(cid)
        if check is None or feature not in names or feature == check["feature"]:
            continue
        violations.append(
            f"Explanation attributes [{cid}] to {feature}, but [{cid}] is "
            f"{check['feature']} (outcome: {check['outcome']})."
        )
    for match in _ID_VALUE_RE.finditer(plain):
        check = checks.get(match.group(1).upper())
        if check is None:
            continue
        claimed = match.group(2).lower()
        actual = check["value"]
        claimed_value = None if claimed in ("null", "none") else int(claimed)
        if claimed_value != actual:
            violations.append(
                f"Explanation gives [{check['id']}] the value {claimed}, but "
                f"{check['feature']} is {_json_value(actual)}."
            )
    return violations


def _json_value(value: Any) -> str:
    return "null" if value is None else str(value)


_ABSENCE_RE = re.compile(
    r"\b(?:does|do|did)\s+not\s+(?:explicitly\s+)?(?:specify|declare|set|configure|pin|define)\b"
    r"|\b(?:is|are|was|were)\s+not\s+(?:explicitly\s+)?(?:specified|declared|set|configured|pinned|defined)\b"
    r"|\bno\s+(?:explicit\s+)?(?:" + _RUNTIME_WORD + r"\s+)?(?:version\s+)?(?:is\s+|was\s+)?"
    r"(?:specified|declared|configured|pinned)\b"
    r"|\bwithout\s+(?:specifying|declaring|configuring|pinning)\b",
    re.IGNORECASE,
)
_REPOSITORY_FILE_RE = re.compile(
    r"pyproject|package\.json|dockerfile|setup\.(?:py|cfg)|requirements|"
    r"\.python-version|\.nvmrc|engines|requires-python",
    re.IGNORECASE,
)
# "<configured/declared> ... unknown ... because ... <observation>": a
# declaration is read from configuration and never depends on observing a
# runtime, so this gives an invented reason for the unknown.
_DECLARATION_WORD_RE = re.compile(
    r"\b(?:configured|declared|specified|pinned)\b", re.IGNORECASE
)
_UNKNOWN_WORD_RE = re.compile(
    r"\b(?:unknown|not\s+known|cannot\s+be\s+(?:determined|known|established))\b",
    re.IGNORECASE,
)
_OBSERVATION_CAUSE_RE = re.compile(
    r"\b(?:because|since|as|due\s+to)\b[^.]{0,60}?"
    r"\b(?:observ\w*|no\s+runtime|runtime\s+was\s+not)\b",
    re.IGNORECASE,
)
_EXECUTION_WORDS_RE = re.compile(
    r"\b(?:actual\w*|execut\w*|install\w*|runs?|running|observ\w*|used)\b|\d", re.IGNORECASE
)


def _check_declaration_claims(explanation: str, bundle: dict) -> list[str]:
    """Flag false absence claims and invented causes for CI declarations."""
    violations = []
    for sentence in _sentences(_plain(explanation)):
        if _IMPERATIVE_RE.match(sentence):
            continue
        prose = _ID_GROUP_RE.sub(" ", sentence)
        if _CI_CUE_RE.search(prose):
            for match in _ABSENCE_RE.finditer(prose):
                before = prose[: match.start()]
                if _HYPOTHETICAL_BEFORE_RE.search(before) or _REPOSITORY_FILE_RE.search(
                    re.split(r"[;,]", before)[-1]
                ):
                    continue  # hypothetical, or the subject is a repository file
                for runtime in _RUNTIMES:
                    if not re.search(r"\b" + runtime + r"\b", prose, re.IGNORECASE):
                        continue
                    literal = sorted(
                        v for v in _ci_declared_values(bundle, runtime) if "${{" not in v
                    )
                    if literal:
                        violations.append(
                            f"Explanation says CI does not declare a {runtime} version, "
                            f"but CI declares {', '.join(literal)}: \"{sentence[:160]}\""
                        )
                break
        for decl in _DECLARATION_WORD_RE.finditer(prose):
            unknown = _UNKNOWN_WORD_RE.search(prose, decl.end())
            if not unknown or unknown.start() - decl.end() > 80:
                continue
            if _EXECUTION_WORDS_RE.search(prose[decl.end(): unknown.start()]):
                continue  # about the executed runtime, not the declaration
            if _OBSERVATION_CAUSE_RE.search(prose, unknown.end()):
                violations.append(
                    "Explanation attributes an unknown CI declaration to the runtime "
                    "not being observed; declarations come from configuration, so the "
                    f"stated reason is not the recorded one: \"{sentence[:160]}\""
                )
                break
    return list(dict.fromkeys(violations))


# Claims that nothing is uncertain. Each match is judged by the scope that
# follows it ("... about the CI operating-system label"): a claim scoped to an
# established fact passes even when unrelated checks are unknown; an unscoped,
# vague ("here", "for this question") or residual ("Otherwise, none.") claim is
# judged against every unknown relevant to the question.
_NO_UNCERTAINTY_RE = re.compile(
    r"\b(?:no|none\s+of\s+the)\s+(?:remaining\s+|further\s+|other\s+|additional\s+|known\s+|"
    r"significant\s+|material\s+|relevant\s+|outstanding\s+|open\s+)?"
    r"(?:unknowns?|limitations?|uncertaint(?:y|ies)|caveats?|gaps|ambiguit(?:y|ies)|"
    r"open\s+questions)\b"
    r"|\bnothing\s+(?:else\s+)?(?:is\s+|remains\s+)?(?:unknown|unverified|uncertain)\b"
    r"|\bnothing\s+(?:else\s+|further\s+)?(?:left\s+)?to\s+(?:report|verify|check)\b"
    r"|\bno\s+(?:further|additional|other)\s+(?:verification|checks?|steps?)\s+"
    r"(?:steps?\s+)?(?:are|is)\s+(?:needed|required|necessary)\b"
    r"|\b(?:fully|completely)\s+(?:verified|confirmed|established|determined|known)\b"
    r"|\ball\s+(?:relevant\s+)?evidence\s+(?:is|was)\s+(?:provided|available|complete|known)\b"
    r"|\ball\s+(?:relevant\s+)?evidence\s+(?:matches|is\s+consistent)\b"
    r"|\bevidence\s+is\s+complete\b"
    r"|\bnone\s+(?:were|was)\s+(?:identified|found)\b|\bthere\s+(?:are|is)\s+none\b"
    r"|\b(?:aren't|are\s+not|isn't|is\s+not)\s+any\s+"
    r"(?:unknowns|limitations|uncertaint\w*|caveats)\b"
    r"|\bzero\s+unknowns\b"
    r"|\beverything\s+(?:relevant\s+|else\s+)?(?:is\s+)?"
    r"(?:known|confirmed|verified|certain|established)\b"
    r"|\b(?:answer|result|conclusion)\s+is\s+(?:certain|definitive)\b"
    r"|\bno\s+\w+\s+(?:are|is)\s+uncertain\b"
    r"|\b(?:otherwise|beyond\s+(?:this|that)|apart\s+from\s+(?:this|that)|else)\W+"
    r"(?:there\s+(?:are|is)\s+)?none\b",
    re.IGNORECASE,
)
# Claims that no verification is needed: the clause after them is a reason,
# not a scope, so they are judged against what the reason leaves unknown.
# "No unknowns beyond <named checks>": an exhaustive list, correct only if every
# relevant unknown is named or disclosed. "Beyond this" names nothing: global.
_EXCEPTION_SCOPE_RE = re.compile(
    r"^\W*(?:\w+\W+){0,3}?(?:beyond|other\s+than|except(?:\s+for)?|besides|"
    r"apart\s+from|aside\s+from)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_VAGUE_REFERENCE_RE = re.compile(
    r"^\W*(?:this|that|these|those|the\s+above|above|it|them)\b", re.IGNORECASE
)
_RUNTIME_DISCLOSED_RE = re.compile(
    r"\b(?:not\s+(?:been\s+)?observed|unobserved|no\s+(?:\w+\s+){0,2}(?:was|were)\s+"
    r"observed)\b",
    re.IGNORECASE,
)
_VERIFICATION_CLAIM_RE = re.compile(r"verification|steps?|checks?|verify", re.IGNORECASE)
_CLAIM_SCOPE_RE = re.compile(
    r"^\W*(?:\w+\W+){0,2}?(related\s+to|about|regarding|concerning|with\s+respect\s+to|"
    r"as\s+to|in|for|on|of|as|because|since)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
# The scope ends at a clause boundary ("...comparison itself; the runtime ...").
_SCOPE_END_RE = re.compile(
    r"[;:]|\s[-–—]\s|,\s*(?:but|and|while|although|though|so|because|as)\b|\bbut\b",
    re.IGNORECASE,
)
_SCOPE_EXEC_RE = re.compile(
    r"\b(?:actual\w*|execut\w*|install\w*|running|runs\s+(?:with|under)|observ\w*|"
    r"interpreter|runtimes?|used|uses|environments?)\b",
    re.IGNORECASE,
)
_SCOPE_LOCAL_RE = re.compile(
    r"\b(?:local\w*|development|developer|machine|host|laptop|between|same|"
    r"differ\w*|match\w*|compar\w*)\b",
    re.IGNORECASE,
)
_SCOPE_OS_RE = re.compile(
    r"\b(?:operating[- ]systems?|os|runners?|runs-on|platforms?|ubuntu|windows|macos|"
    r"ci_runner)\b",
    re.IGNORECASE,
)
_SCOPE_DOCKER_RE = re.compile(r"\b(?:dockerfile|docker|base\s+image|container)\b", re.IGNORECASE)
_SCOPE_CI_RE = re.compile(
    r"\b(?:ci|github\s+actions|workflows?|setup-\w+|pipeline)\b", re.IGNORECASE
)
_SCOPE_DECLARATION_RE = re.compile(
    r"\b(?:declar\w*|configur\w*|specif\w*|pinned|setup-\w+)\b", re.IGNORECASE
)
_SCOPE_REPOSITORY_RE = re.compile(r"\b(?:repository|repo|project)\b", re.IGNORECASE)
_SCOPE_COMPARISON_RE = re.compile(
    r"\b(?:comparison|compar\w*|check|satisf\w*|evaluat\w*|met|meets?|violat\w*|result)\b",
    re.IGNORECASE,
)
_SCOPE_VERSION_RE = re.compile(r"\bversions?\b", re.IGNORECASE)
_PLATFORM_MATCH_CHECKS = frozenset({"os_match", "architecture_match", "libc_match"})
_NONE_BODY_RE = re.compile(
    r"^\W*(?:none(?:\s+(?:identified|known|found|required|needed|necessary))?|"
    r"n/?a|not\s+applicable|nothing)\s*(?:$|[.;,])",
    re.IGNORECASE,
)
# Body text that does say something is unknown or unobserved.
_BODY_STATES_UNKNOWN_RE = re.compile(
    r"\b(?:not|never)\s+(?:been\s+)?(?:observed|recorded|measured|verified|confirmed|"
    r"known|tested|determined|evaluated|established)\b|\bunobserved\b|\bdynamic\b|"
    r"\bmatrix\b|\bno\s+(?:\w+\s+){0,2}(?:was|were)\s+(?:observed|recorded|measured)\b|"
    r"\b(?:does|do|did)\s+not\s+(?:prove|show|confirm|establish)\b|"
    r"\bcannot\s+(?:confirm|prove|verify|establish|tell)\b",
    re.IGNORECASE,
)
# Section headers, with or without a colon ("### Unknowns and limitations").
_SECTION_RE = re.compile(
    r"^\W*(answer|evidence|how it was determined|unknowns and limitations|"
    r"verification steps|prediction)[ \t*#]*(?::|$)",
    re.IGNORECASE | re.MULTILINE,
)
_UNCERTAINTY_ASKED_RE = re.compile(
    r"\b(?:uncertain\w*|unknowns?|limitations?|caveats?|confiden\w*|assumptions?)\b",
    re.IGNORECASE,
)


def _sections(explanation: str) -> dict[str, str]:
    """Body text of each response-format section, keyed by lower-case name."""
    matches = list(_SECTION_RE.finditer(explanation))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(explanation)
        name = match.group(1).lower()
        sections[name] = sections.get(name, "") + explanation[match.end(): end]
    return sections


def _relevant_unknowns(question: str | None, bundle: dict) -> list[str]:
    """What remains unknown for the question (all checks without a question)."""
    scope = relevant_checks(question, bundle) if question else []
    scope = scope or bundle["checks"]
    unknowns = [c["feature"] for c in scope if c["outcome"] == "unknown"]
    versioned = any(
        c["feature"].endswith(("_requirement_violation", "_version_match")) for c in scope
    )
    if versioned and not bundle["observed_runtimes_recorded"]:
        unknowns.append("the runtime that actually executes (none was observed)")
    return unknowns


def _named_runtimes(text: str) -> list[str]:
    """Runtimes a text names, in _RUNTIMES order ("Node.js" and "npm" are node)."""
    lowered = (text or "").lower()
    named = {r for r in _RUNTIMES if re.search(r"\b" + r + r"\b", lowered)}
    if re.search(r"\b(?:nodejs|npm)\b", lowered):
        named.add("node")
    return [r for r in _RUNTIMES if r in named]


def _states_unknown(text: str) -> bool:
    return bool(_STATES_UNKNOWN_RE.search(text) or _BODY_STATES_UNKNOWN_RE.search(text))


def _literal(values) -> bool:
    values = list(values)
    return bool(values) and all("${{" not in str(v) for v in values)


def _scope_status(scope: str, question: str | None, bundle: dict) -> str:
    """How established the thing a certainty claim is scoped to is.

    'known' when the scope names recorded evidence and all of it is
    established; 'unknown' when it names anything unestablished (an unknown
    check, an unobserved runtime, a dynamic value, a missing fact);
    'unidentified' when it names nothing specific ("here", "this question").
    """
    checks = {c["feature"]: c for c in bundle["checks"]}
    observed = bool(bundle["observed_runtimes_recorded"])
    named = _named_runtimes(scope)
    runtimes = named or _named_runtimes(question or "") or [
        r for r in _RUNTIMES
        if f"{r}_requirement_violation" in checks or _ci_declared_values(bundle, r)
    ]
    lowered = scope.lower()
    os_scope = bool(_SCOPE_OS_RE.search(scope))
    local = bool(_SCOPE_LOCAL_RE.search(scope))
    requirement = bool(_REQUIREMENT_WORDS_RE.search(scope))
    declaration = bool(_SCOPE_DECLARATION_RE.search(scope))
    runtime_talk = bool(named) or bool(
        re.search(r"\b(?:interpreters?|runtimes?|versions?)\b", scope, re.IGNORECASE)
    )
    if _SCOPE_EXEC_RE.search(scope) and runtime_talk and not observed:
        return "unknown"  # the executing runtime was not observed

    known: list[bool] = []
    cited = set(_cited_ids(scope))
    for check in bundle["checks"]:
        feature = check["feature"]
        if (
            check["id"] in cited
            or re.search(r"\b" + re.escape(feature) + r"\b", lowered)
            or feature.replace("_", " ") in lowered
        ):
            known.append(check["outcome"] != "unknown")
    if local and not requirement:
        # A local-vs-CI comparison is established only by its match check.
        targets = []
        if os_scope:
            targets.append("os_match")
        if re.search(r"\barchitectures?\b", scope, re.IGNORECASE):
            targets.append("architecture_match")
        if re.search(r"\b(?:libc|glibc|musl)\b", scope, re.IGNORECASE):
            targets.append("libc_match")
        if runtime_talk:
            suffix = "_declaration_version_match" if declaration else "_version_match"
            targets += [r + suffix for r in runtimes]
        if not targets:
            return "unknown"
        known += [t in checks and checks[t]["outcome"] != "unknown" for t in targets]
    elif os_scope:
        runners = [f for f in bundle["facts"] if f["field"] == "ci_runner"]
        known.append(_literal(v for f in runners for v in _fact_values_lower(f)))
    if _SCOPE_DOCKER_RE.search(scope):
        known.append(any(f["field"] == "docker_base_image" for f in bundle["facts"]))
    if requirement:
        if not runtimes:
            known.append(False)
        for runtime in runtimes:
            if _SCOPE_COMPARISON_RE.search(scope):
                check = checks.get(f"{runtime}_requirement_violation")
                known.append(check is not None and check["outcome"] != "unknown")
            else:
                known.append(any(
                    f["section"] == "requirements" and f["field"] == runtime
                    for f in bundle["facts"]
                ))
    elif declaration and not os_scope and not local:
        if _SCOPE_CI_RE.search(scope):
            if not runtimes:
                known.append(False)
            for runtime in runtimes:
                known.append(_literal(_ci_declared_values(bundle, runtime)))
        elif _SCOPE_REPOSITORY_RE.search(scope):
            for runtime in runtimes or [None]:
                known.append(any(
                    f["fingerprint"] != bundle["fingerprint_labels"]["ci"]
                    and f["section"] == "runtime_declarations"
                    and f["field"] == runtime
                    for f in bundle["facts"]
                ))
    elif runtime_talk and _SCOPE_VERSION_RE.search(scope) and not os_scope and not local:
        # "the CI Python version": the declared or the executing one? Without an
        # observed runtime the executing version is unknown, so do not accept it.
        known.append(observed)
    if not known:
        return "unidentified"
    return "known" if all(known) else "unknown"


def _reason_supports_certainty(reason: str, question: str | None, bundle: dict) -> bool:
    """'No verification needed because <reason>' holds only if the reason is
    established and nothing relevant to the question remains unknown, apart
    from local-vs-CI platform checks when the reason concerns the CI runner."""
    if _scope_status(reason, question, bundle) != "known":
        return False
    scope = (relevant_checks(question, bundle) if question else []) or bundle["checks"]
    ci_platform_reason = (
        _SCOPE_OS_RE.search(reason)
        and not _SCOPE_LOCAL_RE.search(reason)
        and not _LOCAL_SUBJECT_RE.search(question or "")
    )
    for check in scope:
        if check["outcome"] != "unknown":
            continue
        if ci_platform_reason and check["feature"] in _PLATFORM_MATCH_CHECKS:
            continue
        return False
    versioned = any(
        c["feature"].endswith(("_requirement_violation", "_version_match")) for c in scope
    )
    return not (versioned and not bundle["observed_runtimes_recorded"])


def _unknowns_disclosed(text: str, question: str | None, bundle: dict) -> bool:
    """True if every unknown relevant to the question is stated as unknown."""
    sentences = [s for s in _sentences(text) if _states_unknown(s)]
    scope = (relevant_checks(question, bundle) if question else []) or bundle["checks"]
    for check in scope:
        if check["outcome"] != "unknown":
            continue
        if not any(check in _referenced_checks(s, [check]) for s in sentences):
            return False
    versioned = any(
        c["feature"].endswith(("_requirement_violation", "_version_match")) for c in scope
    )
    if versioned and not bundle["observed_runtimes_recorded"]:
        return bool(_RUNTIME_DISCLOSED_RE.search(text))
    return True


def _claim_status(
    claim: str, tail: str, question: str | None, bundle: dict, context: str = ""
) -> str:
    """'ok' (scoped to established evidence), 'unknown' (scoped to something
    unestablished) or 'global' (unscoped, vague or residual)."""
    exception = _EXCEPTION_SCOPE_RE.match(tail)
    if exception:
        named = _SCOPE_END_RE.split(exception.group(1), maxsplit=1)[0]
        if _VAGUE_REFERENCE_RE.match(named) or not _referenced_checks(named, bundle["checks"]):
            return "global"
        return "ok" if _unknowns_disclosed(context, question, bundle) else "global"
    match = _CLAIM_SCOPE_RE.match(tail)
    scope = reason = None
    if match:
        text = _SCOPE_END_RE.split(match.group(2), maxsplit=1)[0].strip()
        if match.group(1).lower() in ("as", "because", "since"):
            reason = text
        else:
            scope = text
    if _VERIFICATION_CLAIM_RE.search(claim):
        reason = reason or scope
        scope = None
    if reason is not None:
        return "ok" if _reason_supports_certainty(reason, question, bundle) else "global"
    if not scope:
        return "global"
    status = _scope_status(scope, question, bundle)
    return {"known": "ok", "unknown": "unknown"}.get(status, "global")


def _certainty_claims(
    text: str, question: str | None, bundle: dict, context: str | None = None
) -> list[tuple[str, str]]:
    """(sentence, status) for every no-uncertainty claim outside instructions."""
    context = text if context is None else context
    found = []
    for sentence in _sentences(text):
        if _IMPERATIVE_RE.match(sentence):
            continue
        matches = list(_NO_UNCERTAINTY_RE.finditer(sentence))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(sentence)
            found.append((
                sentence,
                _claim_status(
                    match.group(0), sentence[match.end(): end], question, bundle, context
                ),
            ))
    return found


def _check_uncertainty_claims(
    explanation: str, question: str | None, bundle: dict
) -> list[str]:
    """Flag certainty claims that the evidence does not support, claim by claim.

    A claim scoped to established evidence ("no unknowns about the CI
    operating-system label") passes even when unrelated checks are unknown.
    A claim scoped to something unestablished always fails. An unscoped,
    vague or residual claim ("None.", "No unknowns here.", "Otherwise,
    none.") fails while anything relevant to the question remains unknown.
    """
    unknowns = _relevant_unknowns(question, bundle)
    plain = _plain(explanation)
    sections = _sections(plain)
    bad: list[str] = []
    for sentence, status in _certainty_claims(plain, question, bundle):
        if status == "unknown" or (status == "global" and unknowns):
            bad.append(sentence)
    if unknowns:
        for name in ("unknowns and limitations", "verification steps"):
            body = sections.get(name)
            if body is None:
                continue
            stripped = body.strip(" \t*-•#\n")
            lines = [line.strip(" \t*-•#") for line in stripped.splitlines()]
            if _NONE_BODY_RE.match(stripped) or any(
                line and _NONE_BODY_RE.match(line) for line in lines
            ):
                bad.append(f"{name.capitalize()}: {stripped[:80]}")
            elif (
                name == "unknowns and limitations"
                and stripped
                and not _states_unknown(stripped)
                and not any(
                    status == "ok"
                    for _sentence, status in _certainty_claims(
                        stripped, question, bundle, plain
                    )
                )
            ):
                # The section is present but names nothing unknown: an implicit "none".
                bad.append(f"{name.capitalize()} states nothing unknown: {stripped[:80]}")
    violations = [
        "Explanation claims there is no remaining uncertainty, but these remain "
        f"unknown: {', '.join(unknowns) or 'the aspect the claim is scoped to'}: "
        f"\"{claim[:160]}\""
        for claim in dict.fromkeys(bad)
    ]
    if question and unknowns and _UNCERTAINTY_ASKED_RE.search(question):
        body = (sections.get("unknowns and limitations") or "").strip(" \t*-•#\n")
        if not (_states_unknown(body) or _STATES_UNKNOWN_RE.search(plain)):
            violations.append(
                "The question asks about remaining uncertainty, but the explanation "
                f"does not state what is unknown ({', '.join(unknowns)})."
            )
    return violations


def _score_forms(score: float) -> set[str]:
    forms = {f"{score:g}", f"{round(score, 2):g}", f"{round(score, 3):g}"}
    percent = score * 100
    forms |= {f"{round(percent, 1):g}%", f"{round(percent):g}%"}
    return forms


_SCORE_CLAIM_RE = re.compile(
    r"\b(?:risk\s+score|score)\s*(?:is|of|was|=|:)?\s*(?:approximately\s+|about\s+)?"
    r"(\d+(?:\.\d+)?%?)",
    re.IGNORECASE,
)


def _check_prediction_reporting(
    explanation: str, question: str | None, prediction: dict | None
) -> list[str]:
    """Risk questions must report the recorded score; stated scores and classes must match."""
    if not prediction:
        return []
    score = prediction.get("risk_score")
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        return []
    plain = _plain(explanation)
    forms = _score_forms(float(score))
    violations = []
    for match in _SCORE_CLAIM_RE.finditer(plain):
        if match.group(1) not in forms:
            violations.append(
                f"Explanation states a risk score of {match.group(1)}, but the "
                f"recorded prototype risk score is {score}."
            )
    cls = prediction.get("prediction")
    wrong = {0: r"high(?:er)?[- ]risk", 1: r"low(?:er)?[- ]risk"}.get(cls)
    if wrong and re.search(
        r"\b(?:is|in|into|as|falls\s+in|classified\s+as)\s+(?:the\s+|a\s+)?" + wrong + r"\b",
        plain, re.IGNORECASE,
    ):
        violations.append(
            f"Explanation places the repository in the wrong prediction class; the "
            f"recorded class is {cls}."
        )
    if question and question_concerns_prediction(question):
        mentioned = any(
            re.search(r"(?<![\d.])" + re.escape(form) + r"(?![\d])", plain) for form in forms
        )
        if not mentioned:
            violations.append(
                "The question asks about risk, but the explanation does not report "
                f"the prototype risk score ({score})."
            )
    return violations


def _answer_section(explanation: str) -> str:
    header = _SECTION_HEADER_RE.search(explanation)
    return explanation[: header.start()] if header else explanation


def _decisive_check(relevant: list[dict]) -> dict | None:
    for suffix in _DECISIVE_ORDER:
        for check in relevant:
            if check["feature"].endswith(suffix) and check["outcome"] != "unknown":
                return check
    known = [c for c in relevant if c["outcome"] != "unknown"]
    return known[0] if known else None


def _engages_relevant_evidence(answer: str, relevant: list[dict], bundle: dict) -> bool:
    facts = {f["id"]: f for f in bundle["facts"]}
    retrieved = {r["id"]: r for r in bundle["retrieved"]}
    cited = set(_cited_ids(answer))
    plain = _plain(answer).lower()
    dimensions = {c["feature"].split("_", 1)[0] for c in relevant}
    related_ids = {c["id"] for c in relevant} | {i for c in relevant for i in c.get("inputs", [])}
    if cited & related_ids:
        return True
    if any(c["feature"] in plain for c in relevant):
        return True
    for fid in related_ids & set(facts):
        if any(v and v in plain for v in _fact_values_lower(facts[fid])):
            return True
    for fid in cited & set(facts):
        fact = facts[fid]
        if fact["field"] in dimensions or any(
            fact["field"] in _DIMENSION_FIELDS.get(d, set()) for d in dimensions
        ):
            return True
    for rid in cited & set(retrieved):
        text = (retrieved[rid]["path"] + " " + retrieved[rid]["text"]).lower()
        if any(re.search(r"\b" + d + r"\b", text) for d in dimensions):
            return True
    return False


# ── Expected answer to a yes/no question ─────────────────────────────────────
#
# Conservative by construction. A yes/no question receives a definite Yes or
# No only when its wording fits one of a few supported templates, word for
# word, and the template names the check or fact that decides it with a known
# polarity. Every word of the question must belong to that template's
# vocabulary, so any wording the resolver does not model (negation,
# comparatives, "only", hypotheticals, Docker images, unknown runner labels,
# words nobody anticipated) makes the question unresolved: Unknown. The
# validator then rejects a definite Yes or No for it and the fallback answers
# Unknown. A conservative Unknown is acceptable; a confidently wrong Yes or No
# is not.

_LOCAL_SUBJECT_RE = re.compile(
    r"\b(?:local\w*|development\s+(?:machine|environment)|developer|"
    r"dev\s+(?:machine|environment)|my\s+(?:machine|computer|laptop)|this\s+machine|"
    r"host\s+machine|laptop|workstation|installed)\b",
    re.IGNORECASE,
)
_REQUIREMENT_SUBJECT_RE = re.compile(
    r"\b(?:requir\w*|constraints?|engines|requires-python|supported|allowed|permitted|"
    r"pyproject(?:\.toml)?|package\.json)\b",
    re.IGNORECASE,
)
_QUESTION_INSTRUCTION_RE = re.compile(
    r"^\s*(?:identify|explain|list|cite|show|describe|include|state|mention|give|"
    r"provide|name)\b",
    re.IGNORECASE,
)
_FILLER_WORDS = frozenset(
    "does do did is are was were the a an in on by of for with to from at and "
    "version versions value values declared declaration declarations configured "
    "configuration specified".split()
)
_CI_WORDS = frozenset(
    "ci ci's github actions workflow workflows job jobs pipeline setup-python "
    "setup-node".split()
)
_REQUIREMENT_WORDS = frozenset(
    "project repository repo requirement requirements required constraint "
    "constraints engines requires-python pyproject.toml package.json".split()
)
_RUNTIME_TOKENS = {
    "python": "python", "node": "node", "node.js": "node", "nodejs": "node",
    "npm": "node", "java": "java", "ruby": "ruby",
}
_POSITIVE_REQUIREMENT_RELATIONS = frozenset(
    "satisfy satisfies satisfied meet meets met match matches compatible".split()
)
_NEGATIVE_REQUIREMENT_RELATIONS = frozenset("violate violates violated conflict conflicts".split())
# Relations that by themselves mean "allowed by the project requirement".
_SUPPORT_RELATIONS = frozenset("supported allowed".split())
_DECLARE_RELATIONS = frozenset("declare declares".split())
_EXISTENTIAL_WORDS = frozenset({"any"})
_UNIVERSAL_WORDS = frozenset("all every each".split())
_RUNNER_WORDS = frozenset("runner runners runs-on os operating system run runs use uses".split())
_OS_TERMS = frozenset("ubuntu linux windows macos".split())
_LOCAL_WORDS = frozenset("local locally development developer my machine".split())
_POSITIVE_LOCAL_RELATIONS = frozenset("same match matches".split())
_NEGATIVE_LOCAL_RELATIONS = frozenset("differ differs different".split())
_LOCAL_EXTRA = frozenset("as than os operating system".split())
_RUNNER_LABEL_RE = re.compile(r"\b(?:ubuntu|windows|macos)-[a-z0-9.\-]+", re.IGNORECASE)
_QUESTION_VERSION_RE = re.compile(r"(?<![\w.])v?(\d+(?:\.\d+)*)(?![\w.])")
_QUESTION_TOKEN_RE = re.compile(r"[a-z][a-z0-9.'\-]*[a-z0-9]|[a-z]")
_REQUIREMENT_EVALUATORS = {
    "python": requirement_violation,
    "java": requirement_violation,
    "node": npm_requirement_violation,
}
_UNRESOLVED_WORDING = (
    "ReproLens does not map this question's wording to a single recorded check "
    "with a known polarity, so it is not answered Yes or No."
)


def _flip(lead: str, negative: bool) -> str:
    if negative and lead in ("yes", "no"):
        return "no" if lead == "yes" else "yes"
    return lead


def _outcome_lead(outcome: str) -> str:
    return {"passed": "yes", "failed": "no"}.get(outcome, "unknown")


def _not_established(checks: list[dict]) -> str:
    return "The relevant check(s) could not be established: " + " ".join(
        _describe_check(c) for c in checks
    )


def _parse_question(question: str) -> dict | None:
    """Split the question sentence into tokens, versions, constraints and labels.

    Only the first sentence ending in "?" is analysed; anything after it must
    be an instruction ("Identify the supporting evidence ..."). Returns None
    when the text does not have that shape.
    """
    head, mark, rest = question.partition("?")
    if not mark:
        return None
    for sentence in _sentences(rest):
        if not _QUESTION_INSTRUCTION_RE.match(sentence):
            return None
    text = " " + head.lower() + " "
    text = re.sub(r"\bat\s+least\s+one\b", " any ", text)
    constraints = [c.replace(" ", "") for c in _CONSTRAINT_EXPR_RE.findall(text)]
    text = _CONSTRAINT_EXPR_RE.sub(" ", text)
    labels = _RUNNER_LABEL_RE.findall(text)
    text = _RUNNER_LABEL_RE.sub(" ", text)
    versions = _QUESTION_VERSION_RE.findall(text)
    text = _QUESTION_VERSION_RE.sub(" ", text)
    text = re.sub(r"\bnode\.js\b", " nodejs ", text)
    tokens = _QUESTION_TOKEN_RE.findall(text)
    if re.sub(r"[\s,;:()\"'`]", "", _QUESTION_TOKEN_RE.sub("", text)):
        return None  # leftover symbols the templates do not model
    return {"tokens": tokens, "versions": versions, "constraints": constraints, "labels": labels}


def _only_words(tokens: list[str], *allowed: frozenset) -> bool:
    vocabulary = frozenset().union(*allowed)
    return all(t in vocabulary or t in _RUNTIME_TOKENS for t in tokens)


def _resolve_runner_question(parsed: dict, bundle: dict):
    """'Is the CI runner Windows?', 'Does CI run on Linux?', 'Does the CI runner
    use ubuntu-22.04?'. Decided only from literal labels that name an OS."""
    tokens = parsed["tokens"]
    terms = [t for t in tokens if t in _OS_TERMS]
    labels = [label.lower() for label in parsed["labels"]]
    if (
        parsed["versions"] or parsed["constraints"]
        or len(terms) + len(labels) != 1
        or not _only_words(tokens, _FILLER_WORDS, _CI_WORDS, _RUNNER_WORDS, _OS_TERMS)
        or any(t in _RUNTIME_TOKENS for t in tokens)
    ):
        return "unknown", _UNRESOLVED_WORDING, None
    runners = [f for f in bundle["facts"] if f["field"] == "ci_runner"]
    values = sorted({v for f in runners for v in _fact_values_lower(f)})
    if not values:
        return "unknown", "No CI runner label was recorded.", None
    sources = ", ".join(s for f in runners for s in _fact_sources(f))
    basis = f"The recorded CI runner label is {', '.join(values)}" + (
        f" ({sources})." if sources else "."
    )
    if not _literal(values):
        return "unknown", basis + " It is a dynamic expression, so the OS is not established.", None
    if labels:
        if all(v == labels[0] for v in values):
            return "yes", basis, None
        return "unknown", basis, None
    families = []
    for value in values:
        family = next((os for os in ("ubuntu", "windows", "macos") if value.startswith(os)), None)
        if family is None:
            return "unknown", basis + " The label does not name an operating system.", None
        families.append(family)
    wanted = {"linux": {"ubuntu"}}.get(terms[0], {terms[0]})
    hits = [family in wanted for family in families]
    if all(hits):
        return "yes", basis, None
    if not any(hits):
        return "no", basis, None
    return "unknown", basis + " The labels differ, so the question has no single answer.", None


def _resolve_local_question(parsed: dict, runtimes: list[str], bundle: dict):
    """'Does the CI Python version differ from the local Python version?':
    decided only by an established observed-runtime or OS match check."""
    tokens = parsed["tokens"]
    positive = [t for t in tokens if t in _POSITIVE_LOCAL_RELATIONS]
    negative = [t for t in tokens if t in _NEGATIVE_LOCAL_RELATIONS]
    if (
        parsed["versions"] or parsed["constraints"] or parsed["labels"]
        or bool(positive) == bool(negative)
        or not _only_words(
            tokens, _FILLER_WORDS, _CI_WORDS, _LOCAL_WORDS, _POSITIVE_LOCAL_RELATIONS,
            _NEGATIVE_LOCAL_RELATIONS, _LOCAL_EXTRA,
        )
    ):
        return "unknown", _UNRESOLVED_WORDING, None
    checks = {c["feature"]: c for c in bundle["checks"]}
    if runtimes:
        features = [f"{r}_version_match" for r in runtimes]
    elif {"os", "operating"} & set(tokens):
        features = ["os_match"]
    else:
        return "unknown", _UNRESOLVED_WORDING, None
    missing = [f for f in features if f not in checks]
    if missing:
        return "unknown", (
            f"No {', '.join(missing)} comparison was recorded, so the local and CI "
            "values cannot be compared."
        ), None
    targets = [checks[f] for f in features]
    unknown = [c for c in targets if c["outcome"] == "unknown"]
    if unknown:
        return "unknown", _not_established(unknown), unknown[0]
    lead = "no" if any(c["outcome"] == "failed" for c in targets) else "yes"
    return _flip(lead, bool(negative)), " ".join(_describe_check(c) for c in targets), targets[0]


def _resolve_named_version(parsed, runtime, bundle, negative, support_only):
    """'Is Python 3.12 supported?', 'Does Node 21 satisfy the requirement?',
    'Does the Node.js 20.5.0 version satisfy <=20?'."""
    version = parsed["versions"][0]
    label = "Node.js" if runtime == "node" else runtime.capitalize()
    if parsed["constraints"]:
        target = (" " if runtime == "node" else ",").join(parsed["constraints"])
        against = f"the constraint {target} stated in the question"
    else:
        tokens = set(parsed["tokens"])
        if not (tokens & _REQUIREMENT_WORDS or support_only):
            return "unknown", _UNRESOLVED_WORDING, None
        facts = [
            f for f in bundle["facts"]
            if f["section"] == "requirements" and f["field"] == runtime and "value" in f
        ]
        if not facts:
            return "unknown", f"No {label} requirement was recorded.", None
        target = str(facts[0]["value"])
        sources = ", ".join(_fact_sources(facts[0]))
        against = f"the project requirement {target}" + (f" ({sources})" if sources else "")
    evaluator = _REQUIREMENT_EVALUATORS.get(runtime)
    result = evaluator(target, version) if evaluator else None
    # "allows"/"excludes", not pass/fail wording: the recorded check is about
    # the CI declarations, and this sentence is about the named version only.
    if result is None:
        return "unknown", f"{label} {version} cannot be evaluated against {against}.", None
    verb = "allows" if result == 0 else "excludes"
    basis = (
        f"{against[0].upper()}{against[1:]} {verb} {label} {version}. "
        "This evaluates the named version only."
    )
    return _flip("yes" if result == 0 else "no", negative), basis, None


def _resolve_declared_version(parsed, runtime, bundle, universal):
    """'Does CI declare Python 3.9?', 'Does every CI workflow declare Python 3.12?',
    'Does CI declare a Python version?'."""
    label = "Node.js" if runtime == "node" else runtime.capitalize()
    values = _ci_declared_values(bundle, runtime)
    if not values:
        return "unknown", f"No CI {label} declaration was recorded.", None
    listed = ", ".join(sorted(values))
    basis = f"The recorded CI {label} declaration is {listed}."
    if not parsed["versions"]:
        return ("yes", basis, None) if not universal else ("unknown", _UNRESOLVED_WORDING, None)
    if not _literal(values):
        return "unknown", basis + " It is a dynamic expression.", None
    version = parsed["versions"][0].lower()
    if universal:
        if all(v == version for v in values):
            return "yes", basis, None
        if any(not _version_matches(version, {v}) for v in values):
            return "no", basis, None
        return "unknown", basis, None
    if version in values:
        return "yes", basis, None
    if not _version_matches(version, values):
        return "no", basis, None
    return "unknown", basis, None


def _resolve_requirement_check(check, runtime, negative, quantifier):
    """The CI declarations against the project requirement."""
    label = "Node.js" if runtime == "node" else runtime.capitalize()
    if check is None:
        return "unknown", f"No {label} requirement check was recorded.", None
    per_value = check.get("per_ci_value") or []
    wanted = "violates" if negative else "satisfies"
    results = [e["result"] for e in per_value]
    evaluable = bool(results) and all(r in ("satisfies", "violates") for r in results)
    if quantifier == "any":
        hits = [str(e["ci_value"]) for e in per_value if e["result"] == wanted]
        if hits:
            return "yes", (
                f"At least one CI value ({', '.join(hits)}) {wanted} the requirement. "
                f"{_describe_check(check)}"
            ), check
        if evaluable:
            return "no", _describe_check(check), check
        return "unknown", _not_established([check]), check
    if quantifier == "all":
        if evaluable and all(r == wanted for r in results):
            return "yes", _describe_check(check), check
        if any(r in ("satisfies", "violates") and r != wanted for r in results):
            return "no", _describe_check(check), check
        return "unknown", _not_established([check]), check
    # No quantifier: the check's own definition. "Satisfy" means every CI value
    # satisfies it (passed); "violate" means at least one violates it (failed).
    if check["outcome"] == "unknown":
        return "unknown", _not_established([check]), check
    return _flip(_outcome_lead(check["outcome"]), negative), _describe_check(check), check


def _resolve_runtime_question(parsed, runtime, bundle):
    tokens = parsed["tokens"]
    if not _only_words(
        tokens, _FILLER_WORDS, _CI_WORDS, _REQUIREMENT_WORDS,
        _POSITIVE_REQUIREMENT_RELATIONS, _NEGATIVE_REQUIREMENT_RELATIONS,
        _SUPPORT_RELATIONS, _DECLARE_RELATIONS, _EXISTENTIAL_WORDS, _UNIVERSAL_WORDS,
    ):
        return "unknown", _UNRESOLVED_WORDING, None
    positive = [t for t in tokens if t in _POSITIVE_REQUIREMENT_RELATIONS]
    negative = [t for t in tokens if t in _NEGATIVE_REQUIREMENT_RELATIONS]
    support = [t for t in tokens if t in _SUPPORT_RELATIONS]
    declare = [t for t in tokens if t in _DECLARE_RELATIONS]
    kinds = sum(bool(k) for k in (positive, negative, support, declare))
    existential = [t for t in tokens if t in _EXISTENTIAL_WORDS]
    universal = [t for t in tokens if t in _UNIVERSAL_WORDS]
    if kinds != 1 or (existential and universal) or len(parsed["versions"]) > 1:
        return "unknown", _UNRESOLVED_WORDING, None
    if parsed["labels"]:
        return "unknown", _UNRESOLVED_WORDING, None
    quantifier = "any" if existential else "all" if universal else None
    if declare:
        if existential or parsed["constraints"]:
            return "unknown", _UNRESOLVED_WORDING, None
        return _resolve_declared_version(parsed, runtime, bundle, bool(universal))
    if parsed["versions"]:
        if quantifier:
            return "unknown", _UNRESOLVED_WORDING, None
        return _resolve_named_version(parsed, runtime, bundle, bool(negative), bool(support))
    if parsed["constraints"] or support:
        return "unknown", _UNRESOLVED_WORDING, None  # a constraint but no version to test
    check = next(
        (c for c in bundle["checks"] if c["feature"] == f"{runtime}_requirement_violation"),
        None,
    )
    return _resolve_requirement_check(check, runtime, bool(negative), quantifier)


def _combine_resolutions(resolutions):
    leads = {r[0] for r in resolutions}
    basis = " ".join(r[1] for r in resolutions)
    decisive = next((r[2] for r in resolutions if r[2] is not None), None)
    if len(leads) == 1:
        return leads.pop(), basis, decisive
    # Runtimes disagree: whether that means Yes or No depends on how the
    # question quantifies them, so it is not decided here.
    return "unknown", basis, decisive


def _resolve_yes_no(question: str, bundle: dict) -> tuple[str, str, dict | None] | None:
    """('yes' | 'no' | 'unknown', basis sentence, deciding check) for a yes/no
    question, or None when the lead is not checked (a risk question that names
    no runtime or platform)."""
    runtimes = _named_runtimes(question)
    platform = [
        c for c in relevant_checks(question, bundle) if c["feature"] in _PLATFORM_MATCH_CHECKS
    ]
    runner_like = bool(
        _RUNNER_LABEL_RE.search(question) or re.search(r"\brunners?\b|runs-on", question, re.I)
    )
    if not runtimes and not platform and not runner_like:
        if question_concerns_prediction(question):
            return None
        if not _REQUIREMENT_SUBJECT_RE.search(question):
            return "unknown", "The structured evidence has no check that answers this question.", None
    if _DOCKER_CUE_RE.search(question):
        return "unknown", (
            "No recorded check compares the Docker base image with the CI "
            "configuration or the project requirement."
        ), None
    parsed = _parse_question(question)
    if parsed is None:
        return "unknown", _UNRESOLVED_WORDING, None
    tokens = set(parsed["tokens"])
    if tokens & _LOCAL_WORDS:
        return _resolve_local_question(parsed, runtimes, bundle)
    if not runtimes:
        if tokens & (_RUNNER_WORDS | _OS_TERMS) or parsed["labels"]:
            return _resolve_runner_question(parsed, bundle)
        requirement_runtimes = [
            r for r in _RUNTIMES
            if any(c["feature"] == f"{r}_requirement_violation" for c in bundle["checks"])
        ]
        if len(requirement_runtimes) != 1:
            return "unknown", _UNRESOLVED_WORDING, None
        runtimes = requirement_runtimes
    return _combine_resolutions(
        [_resolve_runtime_question(parsed, r, bundle) for r in runtimes]
    )


def _answer_body(explanation: str) -> str:
    """Text of the Answer section after its 'Answer:' label."""
    section = _answer_section(explanation)
    return re.sub(r"^\W*answer\W*:\W*", "", section.strip(), flags=re.IGNORECASE)


def _answer_is_substantive(
    body: str, question: str, relevant: list[dict], bundle: dict, prediction: dict | None
) -> bool:
    """A non-yes/no Answer must carry evidence: a citation, a recorded value or check."""
    plain = _plain(body).lower()
    if not re.search(r"\w", plain):
        return False
    if _cited_ids(body):
        return True
    if any(c["feature"] in plain for c in bundle["checks"]):
        return True
    for fact in bundle["facts"]:
        if any(len(v) > 1 and v in plain for v in _fact_values_lower(fact)):
            return True
    score = (prediction or {}).get("risk_score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        if any(form in plain for form in _score_forms(float(score))):
            return True
    if prediction is None and question_concerns_prediction(question) and (
        _PREDICTION_TALK_RE.search(plain) and re.search(r"\d", plain)
    ):
        return True  # a stated score; its value is checked when the prediction is supplied
    # "Unknown" is an answer only when nothing relevant is known: no relevant
    # check has an outcome and no relevant fact (e.g. the CI runner) is recorded.
    return (
        bool(_STATES_UNKNOWN_RE.search(plain))
        and _decisive_check(relevant) is None
        and not _relevant_facts(relevant, bundle)
    )


def _check_question_addressed(
    explanation: str, question: str, bundle: dict, prediction: dict | None = None
) -> list[str]:
    """Question awareness over the whole response, with a direct answer first.

    Topic and evidence engagement are judged on the complete response (the
    model often cites in Evidence or How it was determined); the Answer
    section itself must still answer: a Yes/No/Unknown lead for a yes/no
    question, otherwise an answer that carries a citation or recorded value.
    """
    violations = []
    answer = _answer_section(explanation)
    first_line = explanation.lstrip().splitlines()[0] if explanation.strip() else ""
    if not re.match(r"^\W*answer\W*:", first_line, re.IGNORECASE):
        violations.append(
            "Response does not begin with a direct 'Answer:' to the user's question."
        )
    if not question_concerns_prediction(question) and _PREDICTION_TALK_RE.search(answer):
        violations.append(
            "Answer leads with the prototype prediction although the question "
            "does not ask about risk or failure likelihood."
        )
    asked = {r for r in _RUNTIMES if re.search(r"\b" + r + r"\b", question, re.IGNORECASE)}
    checked = {
        c["feature"].split("_", 1)[0]
        for c in bundle["checks"]
        if c["feature"].endswith(("_requirement_violation", "_declaration_version_match"))
    }
    for runtime in sorted(asked & checked):
        if not re.search(r"\b" + runtime + r"\b", explanation, re.IGNORECASE):
            violations.append(
                f"Explanation does not address the {runtime} question that was asked."
            )

    relevant = relevant_checks(question, bundle)
    evidence_exists = any(c["outcome"] != "unknown" or c.get("inputs") for c in relevant)
    if relevant and evidence_exists and not _engages_relevant_evidence(
        explanation, relevant, bundle
    ):
        violations.append(
            "Explanation does not engage with the evidence relevant to the question "
            f"({', '.join(c['feature'] for c in relevant)})."
        )

    lead = _ANSWER_LEAD_RE.match(explanation.lstrip())
    yes_no = bool(_YES_NO_QUESTION_RE.match(question))
    if yes_no and not lead:
        violations.append(
            "The question is a yes/no question, but the Answer does not begin with "
            "Yes, No or Unknown."
        )
    elif not yes_no and not _answer_is_substantive(
        _answer_body(explanation), question, relevant, bundle, prediction
    ):
        violations.append(
            "The Answer section does not answer the question: it cites no evidence "
            "and states no recorded value."
        )
    resolution = _resolve_yes_no(question, bundle) if lead and yes_no else None
    if resolution is not None:
        given = lead.group(1).lower()
        given = "unknown" if given not in ("yes", "no") else given
        expected, basis, decisive = resolution
        if given != expected:
            subject = (
                f"{decisive['feature']} {decisive['outcome']}" if decisive
                else basis.rstrip(".")
            )
            violations.append(
                f"Answer begins with '{lead.group(1)}', which contradicts the "
                f"structured evidence ({subject}); expected '{expected.capitalize()}'."
            )
    return violations


# ── Public API ────────────────────────────────────────────────────────────────


def validate_explanation(
    explanation: str,
    development_fingerprint: dict[str, Any] | None,
    ci_fingerprint: dict[str, Any] | None,
    compatibility: dict[str, Any] | None,
    contexts: list[dict[str, Any]] | None,
    repo_root: Path | str | None = None,
    question: str | None = None,
    prediction: dict[str, Any] | None = None,
) -> ValidationResult:
    """Validate a generated LLM explanation against structured evidence.

    ``contexts`` must be the contexts the prompt was built from, so evidence
    IDs line up; only the contexts actually shown to the model are citable.
    ``question`` enables the question-awareness checks; omit it to validate
    free-form text. ``prediction`` (the prototype prediction shown in the
    prompt) enables the risk-score checks and a risk line in the fallback.
    """
    bundle = build_evidence_bundle(
        compatibility, contexts, development_fingerprint, ci_fingerprint,
        max_contexts=_max_prompt_contexts(),
    )
    if not explanation or not explanation.strip():
        return ValidationResult(
            valid=False,
            violations=["LLM returned an empty or whitespace-only explanation."],
            safe_fallback=_safe_fallback(compatibility, bundle, question, prediction),
        )

    features = (compatibility or {}).get("features", {})
    root = Path(repo_root) if repo_root else None
    citable = citable_paths(bundle)

    violations: list[str] = []
    violations.extend(_check_numeric_feature_claims(explanation, features))
    violations.extend(_check_citation_ids(explanation, bundle))
    violations.extend(_check_path_citations(explanation, root, citable))
    violations.extend(_check_test_context_as_configuration(explanation, bundle, citable))
    violations.extend(_check_outcome_wording(explanation, bundle["checks"]))
    violations.extend(_check_fact_value_binding(explanation, bundle))
    violations.extend(_check_uncited_ci_versions(explanation, bundle))
    violations.extend(_check_role_confusion(explanation, bundle))
    violations.extend(_check_runtime_claims(explanation, bundle))
    violations.extend(_check_conflict_wording(explanation, bundle["checks"]))
    violations.extend(_check_check_attribution(explanation, bundle))
    violations.extend(_check_per_value_claims(explanation, bundle["checks"]))
    violations.extend(_check_declaration_claims(explanation, bundle))
    violations.extend(_check_uncertainty_claims(explanation, question, bundle))
    violations.extend(_check_prediction_reporting(explanation, question, prediction))
    if question:
        violations.extend(
            _check_question_addressed(explanation, question, bundle, prediction)
        )

    if violations:
        return ValidationResult(
            valid=False,
            violations=list(dict.fromkeys(violations)),
            safe_fallback=_safe_fallback(compatibility, bundle, question, prediction),
        )
    return ValidationResult(valid=True)


def _max_prompt_contexts() -> int:
    from .llm_service import MAX_PROMPT_CONTEXTS

    return MAX_PROMPT_CONTEXTS


def _describe_check(check: dict) -> str:
    text = f"{check['feature']} {check['outcome']}"
    if check.get("meaning"):
        text += f" ({check['meaning'].rstrip('.')})"
    values = [
        f"CI value {e['ci_value']} "
        + ("cannot be evaluated against" if e["result"] == "not evaluable" else e["result"])
        + " the requirement"
        for e in check.get("per_ci_value") or []
    ]
    return text + (": " + "; ".join(values) if values else "") + "."


def _relevant_facts(relevant: list[dict], bundle: dict) -> list[dict]:
    dimensions = {c["feature"].split("_", 1)[0] for c in relevant}
    fields = set(dimensions)
    for dimension in dimensions:
        fields |= _DIMENSION_FIELDS.get(dimension, set())
    return [f for f in bundle["facts"] if f["field"] in fields]


def _describe_fact(fact: dict) -> str:
    if isinstance(fact.get("declared_values"), list):
        value = ", ".join(str(e["value"]) for e in fact["declared_values"])
        value = f"conflicting values {value}"
    else:
        value = str(fact.get("value"))
    sources = ", ".join(_fact_sources(fact))
    return (
        f"{fact['fingerprint']} {fact['field']} = {value}"
        + (f" ({sources})" if sources else "")
        + (f", {fact['role']}" if fact.get("role") else "")
    )


def _fallback_answer(
    question: str, bundle: dict, prediction: dict[str, Any] | None
) -> str:
    """A direct, evidence-only answer line for the fallback."""
    relevant = relevant_checks(question, bundle)
    parts: list[str] = []
    if _YES_NO_QUESTION_RE.match(question):
        resolution = _resolve_yes_no(question, bundle)
        if resolution is not None:
            lead, basis, decisive = resolution
            parts.append(f"{lead.capitalize()}. {basis}")
            facts = _relevant_facts(relevant, bundle)
            if _DOCKER_CUE_RE.search(question):
                facts += [
                    f for f in bundle["facts"]
                    if f["field"] in ("docker_base_image", "devcontainer_image")
                    and f not in facts
                ]
            if lead == "unknown" and decisive is None and facts:
                # Say what is recorded, so "Unknown" is still informative.
                parts.append(
                    "Recorded evidence:\n"
                    + "\n".join(f"  - {_describe_fact(f)}." for f in facts)
                    + "\n"
                )
    else:
        facts = _relevant_facts(relevant, bundle)
        if facts:
            # One fact per line, so a role note never runs into the next value.
            parts.append(
                "Recorded evidence:\n"
                + "\n".join(f"  - {_describe_fact(f)}." for f in facts)
                + "\n"
            )
        parts.extend(_describe_check(c) for c in relevant)
    if question_concerns_prediction(question) and prediction:
        from .llm_service import _prediction_interpretation

        parts.append(_prediction_interpretation(prediction)[1])
    if not parts:
        parts.append(
            "Unknown. The structured evidence does not establish an answer to this "
            "question; the recorded results are listed below."
        )
    return "Answer: " + " ".join(parts)


def _safe_fallback(
    compatibility: dict[str, Any] | None,
    bundle: dict[str, Any] | None = None,
    question: str | None = None,
    prediction: dict[str, Any] | None = None,
) -> str:
    """Return a deterministic summary built only from the evidence bundle.

    With ``question`` the summary opens with a direct answer (Yes/No/Unknown
    for a yes/no question, the recorded values otherwise) and, for a risk
    question with ``prediction``, the prototype risk score and class.
    """
    if not compatibility and not (bundle and (bundle["facts"] or bundle["checks"])):
        return (
            "ReproLens could not produce a grounded explanation for this analysis. "
            "Review the structured fingerprint and compatibility data directly."
        )
    if bundle is None:
        bundle = build_evidence_bundle(compatibility, [], None, None)
    facts = {f["id"]: f for f in bundle["facts"]}

    lines = [_fallback_answer(question, bundle, prediction)] if question else []
    lines.append(
        "ReproLens generated an explanation that could not be fully validated "
        "against the structured evidence"
        + (", so this answer was built from the structured evidence only" if question else "")
        + ". The raw structured results are:"
    )
    for name, status in sorted((bundle.get("statuses") or {}).items()):
        lines.append(f"  {name} compatibility status : {status}")

    known = [c for c in bundle["checks"] if c["outcome"] != "unknown"]
    unknown_with_inputs = [
        c for c in bundle["checks"] if c["outcome"] == "unknown" and c.get("inputs")
    ]
    unknown_without = [
        c["feature"] for c in bundle["checks"]
        if c["outcome"] == "unknown" and not c.get("inputs")
    ]

    def sources_of(check: dict) -> str:
        files = sorted({
            source_file(s)
            for fid in check.get("inputs", [])
            for s in _fact_sources(facts.get(fid, {}))
        })
        return f" Sources: {', '.join(files)}." if files else ""

    if known:
        lines.append("Checks with a known outcome:")
    for check in known:
        lines.append(
            f"  {check['feature']} = {check['value']} ({check['outcome']})"
            + (f"; {check['meaning']}" if check.get("meaning") else "")
            + sources_of(check)
        )
        for entry in check.get("per_ci_value") or []:
            lines.append(
                f"    CI value {entry['ci_value']} {entry['result']} the requirement"
                + (f" ({', '.join(entry['sources'])})" if entry.get("sources") else "")
            )
    if unknown_with_inputs:
        lines.append("Checks that could not be established:")
    for check in unknown_with_inputs:
        lines.append(
            f"  {check['feature']} = unknown"
            + (f"; {check['meaning']}" if check.get("meaning") else "")
            + sources_of(check)
        )
    if unknown_without:
        lines.append(f"No evidence was recorded for: {', '.join(unknown_without)}.")

    observed = [f for f in bundle["facts"] if f["section"] == "runtimes"]
    if observed:
        lines.append("Observed runtimes:")
        for fact in observed:
            lines.append(
                f"  {fact['field']} = {fact.get('value')}"
                + (f" ({', '.join(fact.get('sources', []))})" if fact.get("sources") else "")
            )
    else:
        lines.append(
            "No runtime was observed: declared versions do not show which "
            "runtime actually executes locally or in CI."
        )
    lines.append(
        "Review the full analysis JSON for authoritative feature values. "
        "Re-run with --no-llm to see only the structured output."
    )
    return "\n".join(lines)
