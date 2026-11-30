# Configuration manual: verified material

The facts the Configuration Manual will be written from, each checked on 30 Nov 2026: on the development laptop and on a fresh clone of
the repository. Times are from that laptop (Windows 11, Python 3.11.9, 25 GB RAM, RTX 3050 6 GB). Start any new setup with
`python scripts/tools/check_setup.py`: it lists what is installed and present, what is missing, how to get it, and which run level works.

## System requirements

| Item | Requirement | Evidence |
|---|---|---|
| OS | tested on Windows 11; the code uses `pathlib` and no Windows-only calls in the pipeline, so Linux and macOS should work (not tested) | development laptop |
| Python | 3.11 (results made with 3.11.9); 3.10+ should work | `requirements-lock.txt` header |
| RAM | 16 GB recommended: the plan v7 tree runs peak near 12 GB; levels 1-2 ran on the 25 GB laptop (their peak was not measured) | README, plan v7 |
| GPU | optional; a CUDA GPU makes the emotion scoring, Sentence-BERT encoding and NRMS steps practical (used: RTX 3050 6 GB, CUDA 12.8 build of torch) | `requirements.txt` header |
| Disk | repository 29 MB; level 2 adds about 0.3 GB (MIND-small 0.2 GB + prepared tables); the full pipeline needs about 35 GB (`data/processed` 31 GB, saved predictions 1.1 GB, NRC 0.1 GB) | measured with `du` |
| Internet | downloads MIND-small, SemEval-2007 and two Hugging Face models (`SamLowe/roberta-base-go_emotions`, `sentence-transformers/all-mpnet-base-v2`) | `src/config.py` |
| Other software | Git; `curl` for step `01_05` (built into Windows 10+) | `scripts/steps/01_05_download_semeval.py` |

## Install

```bash
git clone https://github.com/smit-savaliya-dev/beyond-keywords-emotion-aware-rec-sys.git
cd beyond-keywords-emotion-aware-rec-sys
python -m venv .venv                          # Windows with several Pythons: py -3.11 -m venv .venv
.venv\Scripts\activate                        # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt               # or requirements-lock.txt for the exact versions used
python scripts/tools/check_setup.py           # what works now, what is missing
```
CUDA build of torch (optional): `pip install torch --index-url https://download.pytorch.org/whl/cu128`.

## Data

| Data | How to get it | Where it goes |
|---|---|---|
| MIND-small (Microsoft News; research licence) | step `01_01` downloads it (`python scripts/run_pipeline.py --only 01_01`), or download `MINDsmall_train.zip` and `MINDsmall_dev.zip` from the MIND site and unzip | `data/raw/train/`, `data/raw/dev/` (`news.tsv`, `behaviors.tsv`) |
| NRC EmoLex and NRC VAD (research-only licence, never committed) | manual download from saifmohammad.com, unzip | `data/external/nrc/NRC-Emotion-Lexicon/...` and `data/external/nrc/NRC-VAD-Lexicon-v2.1/...` (exact file names in README, Setup) |
| SemEval-2007 Task 14 | step `01_05` downloads it and checks its checksum | `data/external/semeval2007/` |
| Hugging Face models | downloaded on first use into the Hugging Face cache | user cache (outside the repository) |

## Configuration

No environment variables, API keys or passwords are needed. Settings live in files:
- `src/config.py`: every path, seed (`SEED = 42`), model grid, emotion setting and file name.
- `config/emotion_spec_v1.json` ... `v5.json`: frozen emotion specifications (a test checks their hashes).
- `results/frozen/*.json`: the frozen settings of every model, chosen on validation before its one test-day run.
- Optional: `HF_HOME` moves the Hugging Face cache; `HF_HUB_DISABLE_SYMLINKS_WARNING=1` hides a harmless Windows warning.

## Run levels (measured)

| Level | Needs | Commands | Time |
|---|---|---|---|
| 1 | Python + packages (no data) | `python -m pytest -q` | 2-2.5 min (313 passed, 5 skipped on a fresh clone) |
| 1 | | `python scripts/show_results.py`, `python scripts/show_results.py --final`, `python scripts/demo.py table`, `python scripts/demo.py rerank-example` | about 2 s |
| 1 | | the chart commands ([reproduction.md](reproduction.md), step 9): every chart from the saved tables | 32 s, byte-identical PNGs |
| 2 | + MIND-small | `python scripts/run_pipeline.py --only 01_02 01_03 01_04 04_01 04_02 --skip-tests` | 5-9 min on CPU |
| 3 | + NRC lexicons, GPU recommended | `python scripts/run_pipeline.py` (weeks 1-6, validation only); GPU steps need `--force-step 02_01 02_02 02_10 04_04` the first time | hours (GPU steps and LightGBM grids) |
| 3 | | weeks 7-10 scripts by hand, in order ([reproduction.md](reproduction.md), steps 5-9) | plan v7 about 4 CPU hours; NRMS about 1 GPU hour per seed |

## Verified: results are genuine and reproducible

On a fresh clone with only the raw MIND files added, the level-2 run rebuilt the prepared tables identically (65,238 news, 230,117
behaviours, 8,584,442 candidate rows), `data_summary.json` and `eda_stats.json` identically, the EDA charts byte for byte, and the
M0 / M1 validation results exactly (largest per-impression difference 0.0, same frozen setting hashes 5ade23b12a and 4c4afdcfbc). Every
final chart was rebuilt byte for byte from the saved tables. The reusable re-ranker reproduces the saved Meaning + emotion and Neural +
emotion validation scores bit for bit (`results/tables/rerank_equivalence_valid.json`). Code review: `docs/checks/code_review.md`.

## Troubleshooting (problems met during the project)

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: DLL load failed ... The paging file is too small` or `MemoryError` while loading scipy / pyarrow | Windows virtual memory exhausted (system drive nearly full, many programs open) | free space on the system drive or enlarge the page file; close other programs; run the tests in parts: `python -m pytest tests/unit`, then `tests/integration` |
| `ModuleNotFoundError: No module named 'src'` | a script or pytest started from another folder | run from the repository root: `python scripts/<name>.py`, `python -m pytest` |
| 5 tests reported as skipped | they need `data/processed` and the saved predictions, which are not in the repository | expected on a fresh clone |
| Hugging Face warning about symlinks on Windows | Windows without Developer Mode | harmless; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` |
| GPU not used | the default torch wheel is CPU-only | install the CUDA build (Install section) |
| `run_pipeline.py --dry-run` lists GPU steps as "held" | GPU scoring never starts on its own | `--force-step 02_01` (etc.) when you want to run it |
| On an existing checkout the dry run marks many steps out of date | the pipeline tracks code hashes; code changed after the last run | `--dry-run` shows the reason per step; `--adopt` records existing outputs as current without rerunning |
| Step `01_05` fails | `curl` missing or the SemEval URL unreachable | install curl or download the file in `src/config.py` (`SEMEVAL_URL`) by hand into `data/external/semeval2007/` |
| NRC steps fail with a missing file | the lexicons are not downloaded (licence) | download and unzip to the paths above |
| `git status` shows `results/tables/runs_log.csv`, `summary.csv` or `results/frozen/*.json` changed after a run | every run appends to the run log and re-saves its settings with a new time | expected; `git checkout -- results` restores the committed files |
| Warnings "LF will be replaced by CRLF" | Git line-ending conversion on Windows | harmless |

## Dashboard

The project has no Streamlit dashboard (the AURA demo platform is a separate repository, linked from the README). The interactive part is
the terminal demo: `python scripts/demo.py table | impression <id> | headline <id> | rerank-example [id]` (`docs/guides/demo_script.md`).
