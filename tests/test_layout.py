"""The project layout stays as documented: six chart folders with PNGs only, the numbers behind each chart in results/figure_data/, and
one index (results/figures/README.md) that lists every chart."""
import re

from src.config import FIGURE_DATA, FIGURES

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
