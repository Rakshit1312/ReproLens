"""Phase 4b: full offline adversarial evaluation of the structured-claims contract.

Fixtures, provenance and the independent oracle live in tests/phase4b_fixtures.py.
Every fixture must reach its expected verdict; every accepted document must pass
the independent oracle (zero wrong answers accepted) and render identically with
extra model unknown claims (I6). Deterministic; no live services.
"""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase4b_fixtures as F  # noqa: E402

_TMP = tempfile.TemporaryDirectory(prefix="reprolens-phase4b-")
_REPOS: dict = {}


def repos(case):
    if case not in _REPOS:
        _REPOS[case] = F.build_repo(Path(_TMP.name) / case, case)
    return _REPOS[case]


FIXTURES = F.all_fixtures(repos)


@pytest.mark.parametrize("fx", FIXTURES, ids=[fx.fid for fx in FIXTURES])
def test_fixture(fx):
    outcome = F.run_fixture(fx, repos)
    assert outcome.verdict in ("true_accept", "true_reject"), (
        outcome.verdict, outcome.violations, fx.note)
    if outcome.accepted:
        assert outcome.oracle == [], outcome.oracle
        assert outcome.i6 == "invariant", outcome.i6


def _fallback_keys():
    keys = {}
    for fx in FIXTURES:
        key = (fx.case, fx.question, repr(fx.resolved_prediction()), fx.mutate)
        entry = keys.setdefault(key, {"fx": fx, "truth": None})
        if fx.truth and fx.expect in ("accept", "contract"):
            entry["truth"] = set(fx.truth) if entry["truth"] is None \
                else entry["truth"] & set(fx.truth)
    return list(keys.values())


FALLBACKS = _fallback_keys()


@pytest.mark.parametrize("entry", FALLBACKS,
                         ids=[f"{e['fx'].case}:{e['fx'].question[:40]}:{i}"
                              for i, e in enumerate(FALLBACKS)])
def test_fallback(entry):
    fx = entry["fx"]
    result = F.fallback_outcome(fx.case, fx.question, fx.resolved_prediction(), fx.mutate,
                                entry["truth"], repos)
    assert result["valid"] and not result["static"] and result["extra"] == [], result
    assert result["oracle"] == [], result["oracle"]
