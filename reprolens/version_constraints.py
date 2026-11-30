"""Conservative evaluation of runtime version constraints.

This module answers one question: does a declared or observed runtime version
satisfy a project version constraint such as ``requires-python = ">=3.11"``?

It deliberately returns ``None`` (not evaluable) instead of guessing whenever
the inputs cannot be interpreted exactly. A ``None`` result must never be
presented as either a match or a mismatch.

Python constraints use PEP 440 semantics (``requirement_violation``). Node.js
``engines`` ranges use npm semver semantics (``npm_requirement_violation``,
documented further below); the two are deliberately separate because they
interpret partial versions differently (npm ``<=20`` means ``<21.0.0``).

Supported PEP 440 constraint syntax:

* Comparison clauses: ``>=``, ``>``, ``<=``, ``<``, ``==``, ``!=``, ``~=``
* Prefix wildcards in equality clauses: ``==3.11.*``, ``!=3.10.*``
* Several clauses joined by commas and/or whitespace (logical AND):
  ``>=3.10,<3.13`` or ``>=18 <21``

Anything else (``||``, ``^``, npm ``~``, ``x`` ranges, bare versions without an
operator, ``===``, pre-release/local segments, environment markers) is
reported as unsupported and evaluates to ``None``.

Version values (the CI or local runtime) are interpreted as:

* ``3.11.4`` (three or more numeric components): an exact version.
* ``3.11`` or ``3`` (fewer than three components): the *range* of releases
  sharing that prefix, because tools such as ``actions/setup-python``
  resolve a partial version to the newest matching release.
* ``3.x``, ``3.11.x``, ``20.*``: the same prefix range, written explicitly.
* Optional ``v`` or ``Python `` prefixes are accepted (``v20.11.0``,
  ``Python 3.12.1``).

Dynamic expressions (``${{ matrix.python-version }}``), aliases (``lts/*``),
alternative implementations (``pypy3.10``), free-threaded or development
builds (``3.13t``, ``3.12-dev``) and pre-releases are not evaluable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

# Clause outcomes.
SATISFIED = "satisfied"
VIOLATED = "violated"
UNDECIDABLE = "undecidable"

# Exact versions need at least this many components (major.minor.patch).
_EXACT_COMPONENTS = 3

_VERSION_VALUE_RE = re.compile(
    r"^(?:python\s*|v)?(\d+(?:\.\d+)*)(\.[x*])?$",
    re.IGNORECASE,
)
_CLAUSE_RE = re.compile(r"(~=|==|!=|<=|>=|<|>)\s*(\d+(?:\.\d+)*)(\.\*)?")
_CLAUSE_SEPARATOR_RE = re.compile(r"^[\s,]*$")


@dataclass(frozen=True)
class VersionValue:
    """A runtime version, either exact or a prefix range."""

    components: tuple[int, ...]
    exact: bool


@dataclass(frozen=True)
class Clause:
    operator: str
    components: tuple[int, ...]
    wildcard: bool = False


def parse_version_value(value: object) -> VersionValue | None:
    """Parse a runtime version value, or return ``None`` if not evaluable."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    match = _VERSION_VALUE_RE.match(text)
    if not match:
        return None
    components = tuple(int(part) for part in match.group(1).split("."))
    explicit_wildcard = match.group(2) is not None
    exact = not explicit_wildcard and len(components) >= _EXACT_COMPONENTS
    return VersionValue(components, exact)


def parse_constraint(constraint: object) -> list[Clause] | None:
    """Parse a constraint into AND-ed clauses, or ``None`` if unsupported."""
    if constraint is None or isinstance(constraint, bool):
        return None
    text = str(constraint).strip()
    if not text:
        return None
    clauses: list[Clause] = []
    position = 0
    for match in _CLAUSE_RE.finditer(text):
        # Only commas/whitespace may appear between clauses; anything else
        # (``||``, ``^``, markers, pre-release tags, ...) is unsupported.
        if not _CLAUSE_SEPARATOR_RE.match(text[position:match.start()]):
            return None
        if clauses and not text[position:match.start()]:
            return None  # e.g. ">=3.10<3.13" with no separator
        operator, version, wildcard = match.groups()
        components = tuple(int(part) for part in version.split("."))
        if wildcard and operator not in ("==", "!="):
            return None
        if operator == "~=" and len(components) < 2:
            return None
        clauses.append(Clause(operator, components, bool(wildcard)))
        position = match.end()
    if not clauses or not _CLAUSE_SEPARATOR_RE.match(text[position:]):
        return None
    return clauses


def _pad(components: tuple[int, ...], length: int) -> tuple[int, ...]:
    return components + (0,) * (length - len(components))


def _relation(value: VersionValue, target: tuple[int, ...]) -> str:
    """Relate every version in ``value`` to ``target``.

    Returns ``lt``/``eq``/``gt`` for an exact value. For a prefix range it
    returns ``lt``/``gt`` when the whole range lies on one side, ``min_eq``
    when the range's smallest member equals ``target`` and all others are
    greater, and ``mixed`` when the range straddles ``target``.
    """
    if value.exact:
        length = max(len(value.components), len(target))
        left, right = _pad(value.components, length), _pad(target, length)
        return "lt" if left < right else "gt" if left > right else "eq"

    prefix = value.components
    head = _pad(target, len(prefix))[: len(prefix)]
    if prefix < head:
        return "lt"
    if prefix > head:
        return "gt"
    remainder = target[len(prefix):]
    return "min_eq" if all(part == 0 for part in remainder) else "mixed"


_COMPARISON_TABLE = {
    # operator: {relation: outcome}
    ">=": {"gt": SATISFIED, "eq": SATISFIED, "min_eq": SATISFIED, "lt": VIOLATED},
    ">": {"gt": SATISFIED, "eq": VIOLATED, "lt": VIOLATED},
    "<=": {"lt": SATISFIED, "eq": SATISFIED, "gt": VIOLATED},
    "<": {"lt": SATISFIED, "eq": VIOLATED, "min_eq": VIOLATED, "gt": VIOLATED},
    "==": {"eq": SATISFIED, "lt": VIOLATED, "gt": VIOLATED},
    "!=": {"eq": VIOLATED, "lt": SATISFIED, "gt": SATISFIED},
}


def _negate(outcome: str) -> str:
    if outcome == SATISFIED:
        return VIOLATED
    if outcome == VIOLATED:
        return SATISFIED
    return UNDECIDABLE


def _prefix_match(value: VersionValue, prefix: tuple[int, ...]) -> str:
    """Evaluate ``== prefix.*`` for ``value``."""
    components = value.components
    if value.exact:
        components = _pad(components, len(prefix))
        return SATISFIED if components[: len(prefix)] == prefix else VIOLATED
    if len(components) >= len(prefix):
        return SATISFIED if components[: len(prefix)] == prefix else VIOLATED
    # The range is broader than the wildcard: decidable only if it is disjoint.
    return VIOLATED if prefix[: len(components)] != components else UNDECIDABLE


def evaluate_clause(value: VersionValue, clause: Clause) -> str:
    if clause.operator == "~=":
        # ~=X.Y.Z  is  >=X.Y.Z, ==X.Y.*
        lower = evaluate_clause(value, Clause(">=", clause.components))
        upper = _prefix_match(value, clause.components[:-1])
        return combine_outcomes([lower, upper])
    if clause.wildcard:
        outcome = _prefix_match(value, clause.components)
        return outcome if clause.operator == "==" else _negate(outcome)
    relation = _relation(value, clause.components)
    return _COMPARISON_TABLE[clause.operator].get(relation, UNDECIDABLE)


def combine_outcomes(outcomes: Iterable[str]) -> str:
    """AND-combine clause outcomes: any violation is definite."""
    outcomes = list(outcomes)
    if VIOLATED in outcomes:
        return VIOLATED
    if outcomes and all(outcome == SATISFIED for outcome in outcomes):
        return SATISFIED
    return UNDECIDABLE


def _to_violation(version: VersionValue, clauses: list[Clause]) -> int | None:
    outcome = combine_outcomes(evaluate_clause(version, c) for c in clauses)
    if outcome == VIOLATED:
        return 1
    if outcome == SATISFIED:
        return 0
    return None


def requirement_violation(constraint: object, value: object) -> int | None:
    """Return 1 if ``value`` violates ``constraint``, 0 if it satisfies it.

    PEP 440 semantics (Python ``requires-python``). Returns ``None`` when
    either input is unsupported, dynamic or unparsable, or when the outcome
    depends on information that is not available (for example ``>=3.11.4``
    against a CI declaration of ``3.11``).
    """
    clauses = parse_constraint(constraint)
    version = parse_version_value(value)
    if clauses is None or version is None:
        return None
    return _to_violation(version, clauses)


# ── npm / Node.js semver ranges ──────────────────────────────────────────────
#
# npm interprets a partial version in a comparator as the whole range it names,
# not as a zero-padded version (node-semver "partial" desugaring):
#
#   >=X     ->  >=X.0.0          >=X.Y     ->  >=X.Y.0
#   >X      ->  >=(X+1).0.0      >X.Y      ->  >=X.(Y+1).0
#   <=X     ->  <(X+1).0.0       <=X.Y     ->  <X.(Y+1).0
#   <X      ->  <X.0.0           <X.Y      ->  <X.Y.0
#
# Full X.Y.Z comparators are kept as written. After desugaring, every bound has
# three components, where plain numeric ordering is identical in npm and PEP
# 440, so the shared range evaluation above applies unchanged.
#
# Supported: the four comparators above, 1-3 numeric components, optional
# space after the operator, several comparators separated by whitespace (AND).
# Unsupported (-> None): ``^``, ``~``, ``||``, hyphen ranges, ``x``/``*``
# ranges, bare or ``=`` versions, ``v`` prefixes, pre-release/build tags,
# commas and anything else.

_NPM_COMPARATOR_RE = re.compile(r"(>=|<=|>|<)\s*(\d+(?:\.\d+){0,2})(?![\d.])")


def _npm_desugar(operator: str, components: tuple[int, ...]) -> Clause:
    if len(components) == 3:
        return Clause(operator, components)
    if operator in (">=", "<"):
        return Clause(operator, _pad(components, 3))
    # ">" and "<=" exclude/include the whole partial range: bump the last
    # given component and use the opposite half-open bound.
    bumped = components[:-1] + (components[-1] + 1,)
    return Clause(">=" if operator == ">" else "<", _pad(bumped, 3))


def parse_npm_range(constraint: object) -> list[Clause] | None:
    """Parse a simple npm range into AND-ed clauses, or ``None`` if unsupported."""
    if constraint is None or isinstance(constraint, bool):
        return None
    text = str(constraint).strip()
    if not text:
        return None
    clauses: list[Clause] = []
    position = 0
    for match in _NPM_COMPARATOR_RE.finditer(text):
        gap = text[position:match.start()]
        if gap.strip() or (clauses and not gap):
            return None  # foreign syntax, or comparators not space-separated
        operator, version = match.groups()
        components = tuple(int(part) for part in version.split("."))
        clauses.append(_npm_desugar(operator, components))
        position = match.end()
    if not clauses or text[position:].strip():
        return None
    return clauses


def _parse_node_version(value: object) -> VersionValue | None:
    """Node runtime version: ``20``, ``20.11``, ``20.11.0``, ``v20``, ``20.x``."""
    if value is None or isinstance(value, bool):
        return None
    if str(value).strip().lower().startswith("python"):
        return None
    version = parse_version_value(value)
    if version is None or len(version.components) > 3:
        return None
    return version


def npm_requirement_violation(constraint: object, value: object) -> int | None:
    """Return 1/0/None like ``requirement_violation``, using npm semantics."""
    clauses = parse_npm_range(constraint)
    version = _parse_node_version(value)
    if clauses is None or version is None:
        return None
    return _to_violation(version, clauses)
