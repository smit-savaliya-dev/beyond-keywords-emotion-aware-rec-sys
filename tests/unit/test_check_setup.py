"""Tests for scripts/tools/check_setup.py: requirement parsing, version comparison and the run level, with small fakes."""
import importlib
import sys

from src.config import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "tools"))
cs = importlib.import_module("check_setup")


def test_requirements_are_parsed_without_comments(tmp_path):
    f = tmp_path / "requirements.txt"
    f.write_text("# comment\npandas>=2.2\n\nlightgbm==4.7.0  # pinned\npytest\n", encoding="utf-8")
    assert cs.requirements(f) == [("pandas", ">=", "2.2"), ("lightgbm", "==", "4.7.0"), ("pytest", None, None)]


def test_versions_compare_by_number_not_by_text():
    assert cs.satisfied("2.10.1", ">=", "2.2") and not cs.satisfied("2.1.9", ">=", "2.2")
    assert cs.satisfied("4.7.0", "==", "4.7.0") and not cs.satisfied("4.7.1", "==", "4.7.0")
    assert cs.satisfied("2.11.0+cu128", ">=", "2.2") and cs.satisfied("1.0", None, None)


def test_run_level_follows_what_is_installed_and_present():
    ok = [("Python", cs.OK, ""), ("package pandas", cs.OK, ""), ("package datasets", cs.NOTE, "")]
    assert cs.level(ok, {"mind": False, "nrc": False}) == 1
    assert cs.level(ok, {"mind": True, "nrc": False}) == 2
    assert cs.level(ok, {"mind": True, "nrc": True}) == 3
    assert cs.level(ok + [("package torch", cs.MISSING, "")], {"mind": True, "nrc": True}) == 0
    assert cs.level(ok + [("package datasets", cs.MISSING, "")], {"mind": True, "nrc": True}) == 3     # optional package
