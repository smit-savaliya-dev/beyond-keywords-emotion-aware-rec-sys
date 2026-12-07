"""The project layout stays as documented (D123): six chart folders with PNGs only, the numbers behind each chart in results/figure_data/,
one index (results/figures/README.md) that lists every chart, the kept records in results/ (docs/ and archive/ were removed), and no
broken link in any document."""
import re
import subprocess

from src.config import FIGURE_DATA, FIGURES, ROOT

FOLDERS = ["1_method", "2_data", "3_results", "4_analysis", "5_eda", "6_supporting_evidence"]


def test_figures_hold_six_folders_of_pngs_only():
    assert sorted(p.name for p in FIGURES.iterdir() if p.is_dir()) == FOLDERS
    assert sorted(p.name for p in FIGURES.iterdir() if p.is_file()) == ["README.md"]
    for folder in FOLDERS:
        files = list((FIGURES / folder).iterdir())
        assert files and all(p.suffix == ".png" for p in files), folder


def test_every_chart_has_its_numbers_in_figure_data():
    assert sorted(p.name for p in FIGURE_DATA.iterdir()) == FOLDERS
    for folder in FOLDERS:
        if folder == "5_eda":                       # EDA charts are drawn from data/processed; their numbers: eda_stats.json
            assert (FIGURE_DATA / folder / "eda_stats.json").exists()
            continue
        charts = {p.stem for p in (FIGURES / folder).glob("*.png")}
        data = {p.stem for p in (FIGURE_DATA / folder).iterdir()}
        assert charts == data, folder


def test_readme_lists_every_chart_and_nothing_else():
    text = (FIGURES / "README.md").read_text(encoding="utf-8")
    listed = set()
    for folder in FOLDERS:
        section = text.split(f"## {folder}\n", 1)[1].split("\n## ", 1)[0]
        names = set(re.findall(r"`([\w]+)\.png`", section))
        if "..." in section:                        # 01_part_sizes.png ... 06_integrity.png
            names |= {p.stem for p in (FIGURES / folder).glob("0*.png")}
        assert names == {p.stem for p in (FIGURES / folder).glob("*.png")}, folder
        listed |= names
    assert len(listed) == sum(1 for _ in FIGURES.rglob("*.png"))


def test_every_relative_link_in_the_docs_resolves():
    link = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
    files = subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert files
    broken = []
    for f in files:
        p = ROOT / f
        if not p.exists():
            continue
        for target in link.findall(p.read_text(encoding="utf-8")):
            path = target.split("#")[0]
            if path and not re.match(r"^[a-z]+:", target) and not (p.parent / path).exists():
                broken.append(f"{f} -> {target}")
    assert not broken, broken


def test_docs_and_archive_are_removed_and_their_kept_files_moved_to_results():
    assert not (ROOT / "docs").exists() and not (ROOT / "archive").exists()
    for kept in ("decisions.md", "annotation/manual_sample.csv", "records/tidy_ast_baseline.json", "records/pre_cleanup_snapshot.json"):
        assert (ROOT / "results" / kept).is_file(), kept


def test_src_and_tests_use_the_documented_folders():
    src = ROOT / "src"
    assert sorted(p.name for p in src.iterdir() if p.is_dir() and p.name != "__pycache__") == \
        ["data", "emotion", "evaluation", "models", "ranking", "utils"]
    assert sorted(p.name for p in src.glob("*.py")) == ["__init__.py", "config.py"]
    for pkg in src.iterdir():
        if pkg.is_dir() and pkg.name != "__pycache__":
            assert (pkg / "__init__.py").read_text(encoding="utf-8").startswith('"""'), pkg.name
    tests = ROOT / "tests"
    assert sorted(p.name for p in tests.iterdir() if p.is_dir() and p.name != "__pycache__") == ["integration", "unit"]
    assert not list(tests.glob("test_*.py"))


def test_no_source_file_is_git_ignored():
    """A broad ignore rule (e.g. 'data/') must never hide code: every .py file under src/, scripts/ and tests/ is visible to git."""
    files = [str(p.relative_to(ROOT)) for d in ("src", "scripts", "tests") for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts]
    out = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert not out, out


def test_scripts_hold_the_entry_points_and_the_numbered_steps_in_steps():
    scripts = ROOT / "scripts"
    assert sorted(p.name for p in scripts.glob("*.py")) == ["_bootstrap.py", "demo.py", "run_pipeline.py", "show_results.py"]
    steps = {p.name for p in (scripts / "steps").glob("*.py")}
    assert "_bootstrap.py" in steps
    assert all(re.match(r"^\d\d_\d\d_[a-z0-9_]+\.py$", s) for s in steps - {"_bootstrap.py"}), sorted(steps)
