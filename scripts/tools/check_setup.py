"""Check that this computer can run the project, and say what is missing and how to get it. Reads nothing large and writes nothing.

Reports: Python version, the packages in requirements.txt, GPU, memory and disk, the datasets and saved files, and which run level is
possible: 1 = tests, summaries and charts from saved tables (no data needed); 2 = the CPU smoke pipeline (needs MIND-small);
3 = the full pipeline (also the NRC lexicons; a GPU makes the scoring steps hours instead of days).
Run:    python scripts/tools/check_setup.py
"""
import importlib.metadata as md
import platform
import re
import shutil
import sys

import _bootstrap  # noqa: F401
from src.config import EMOLEX_PATH, PROCESSED, RAW, RESULTS, ROOT, SEMEVAL_DIR, TABLES, VAD_PATH

OK, MISSING, NOTE = "ok", "MISSING", "note"
OPTIONAL = {"datasets", "sentence-transformers"}


def requirements(path=ROOT / "requirements.txt"):
    """(name, operator, version) for every requirement line; comments and blank lines skipped."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            m = re.match(r"^([A-Za-z0-9_.-]+)\s*(==|>=)?\s*([\w.]+)?", line)
            out.append((m.group(1), m.group(2), m.group(3)))
    return out


def version_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])


def satisfied(installed, op, wanted):
    if op is None:
        return True
    a, b = version_tuple(installed), version_tuple(wanted)
    return a == b[:len(a)] if op == "==" else a >= b


def memory_gb():
    """Total physical memory in GB, or None if it cannot be read without extra packages."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong), ("page_avail", ctypes.c_ulonglong),
                            ("virt_total", ctypes.c_ulonglong), ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
            s = Status()
            s.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.total / 1e9
        with open("/proc/meminfo") as f:
            return int(f.readline().split()[1]) / 1e6
    except (OSError, AttributeError, ValueError):
        return None


def checks():
    rows = []
    py = sys.version_info
    rows.append(("Python", OK if py[:2] == (3, 11) else (NOTE if py >= (3, 10) else MISSING),
                 f"{platform.python_version()} (results made with 3.11.9; 3.10+ should work)"))
    for name, op, wanted in requirements():
        try:
            have = md.version(name)
            state = OK if satisfied(have, op, wanted) else NOTE
            rows.append((f"package {name}", state, have + ("" if state == OK else f" (wanted {op}{wanted})")))
        except md.PackageNotFoundError:
            optional = name in OPTIONAL
            rows.append((f"package {name}", NOTE if optional else MISSING,
                         ("optional, only for scripts/tools; " if optional else "") + "pip install -r requirements.txt"))
    try:
        import torch
        gpu = torch.cuda.is_available()
        rows.append(("GPU (CUDA)", OK if gpu else NOTE, torch.cuda.get_device_name(0) if gpu else
                     "none: everything runs on CPU; GPU scoring steps (02_01, 02_02, 02_10, 04_04) and NRMS are much slower"))
    except ImportError:
        pass
    mem = memory_gb()
    rows.append(("Memory", NOTE if mem is None else (OK if mem >= 16 else NOTE),
                 "unknown" if mem is None else f"{mem:.0f} GB (16 GB recommended; the plan v7 tree runs peak near 12 GB)"))
    free = shutil.disk_usage(ROOT).free / 1e9
    rows.append(("Disk free", OK if free >= 40 else NOTE, f"{free:.0f} GB here (level 1: under 0.1 GB; level 2: about 0.3 GB; full: about 35 GB)"))
    mind = all((RAW / p / f).exists() for p in ("train", "dev") for f in ("news.tsv", "behaviors.tsv"))
    rows.append(("MIND-small", OK if mind else MISSING,
                 "data/raw/{train,dev}" if mind else "python scripts/run_pipeline.py --only 01_01 (downloads it) or see README, Setup"))
    nrc = EMOLEX_PATH.exists() and VAD_PATH.exists()
    rows.append(("NRC lexicons", OK if nrc else MISSING,
                 "data/external/nrc" if nrc else f"research licence, manual download into {EMOLEX_PATH.parent.parent.relative_to(ROOT)} (README, Setup)"))
    rows.append(("SemEval-2007", OK if any(SEMEVAL_DIR.glob("*")) else NOTE,
                 "present" if any(SEMEVAL_DIR.glob("*")) else "downloaded by pipeline step 01_05 (needs curl)"))
    rows.append(("Processed tables", OK if (PROCESSED / "impressions.parquet").exists() else NOTE,
                 "data/processed" if (PROCESSED / "impressions.parquet").exists() else "made by the pipeline from MIND-small"))
    rows.append(("Saved result tables", OK if (TABLES / "final_metrics_all_models.csv").exists() else MISSING, "results/tables (in the repository)"))
    rows.append(("Saved predictions", OK if any((RESULTS / "scores").glob("*.parquet")) else NOTE,
                 "results/scores" if any((RESULTS / "scores").glob("*.parquet")) else "not in the repository (1.1 GB); rebuilt by the model scripts"))
    return rows, {"mind": mind, "nrc": nrc}


def level(rows, data):
    if any(s == MISSING for n, s, _ in rows if n == "Python" or (n.startswith("package") and n[8:] not in OPTIONAL)):
        return 0
    return 3 if data["mind"] and data["nrc"] else 2 if data["mind"] else 1


LEVELS = {0: "install Python 3.11 and the packages first (README, Setup)",
          1: "python -m pytest -q; python scripts/show_results.py; python scripts/demo.py table; the chart commands (docs/guides/reproduction.md, step 9)",
          2: "level 1 + python scripts/run_pipeline.py --only 01_02 01_03 01_04 04_01 04_02 --skip-tests (CPU smoke path)",
          3: "level 2 + python scripts/run_pipeline.py (the full pipeline; GPU steps need --force-step the first time)"}


def main():
    rows, data = checks()
    w = max(len(n) for n, _, _ in rows)
    for n, s, d in rows:
        print(f"{n:<{w}}  {s:<7}  {d}")
    lv = level(rows, data)
    print(f"\nYou can run level {lv}: {LEVELS[lv]}")
    return 0 if lv else 1


if __name__ == "__main__":
    sys.exit(main())
