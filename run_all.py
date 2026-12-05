"""Reproduce the project from the dataset to the four executed notebooks.

    python run_all.py                  # everything; skips feature matrices that already exist
    python run_all.py --notebooks-only # only regenerate and execute the notebooks

Order:
  1. manifest of the songs and of the songs restored for the ceiling   (src/make_manifest.py)
  2. cleaning: detectors, cleaned table, duplicates, exclusions        (src/cleaning.py)
  3. engineered feature matrices                                       (src/build_matrix.py)
  4. learned representations with the frozen models                    (ecac_extractors extract)
  5. the four notebooks, generated from src/make_*.py and executed in place

Step 3 took about 100 minutes on a laptop CPU (2.76 s per song, mostly the audio
descriptors), step 4 about 67 minutes (1.82 s per song: PANNs, MiniLM, ResNet-50), as
10.1 and 12.7 report; both are skipped when their outputs exist. Notebook 04 scores
the test partition the first time it runs and writes outputs/TEST_SCORED.lock; later
runs read the stored predictions.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
NOTEBOOKS = [("make_notebooks.py", "01_data.ipynb"), ("make_part2.py", "02_protocol.ipynb"),
             ("make_part3.py", "03_representations.ipynb"), ("make_part4.py", "04_final.ipynb")]


def run(arguments: list[str], cwd: Path = ROOT) -> None:
    print(">", " ".join(arguments), flush=True)
    subprocess.run(arguments, cwd=cwd, check=True)


def main(notebooks_only: bool) -> None:
    src = ROOT / "src"
    if not notebooks_only:
        run([PYTHON, "make_manifest.py"], cwd=src)
        run([PYTHON, "cleaning.py"], cwd=src)
        run([PYTHON, "build_matrix.py"], cwd=src)
        learned = [ROOT / "features" / name for name in ("audio_panns.csv", "lyrics_sbert.csv", "covers_resnet50.csv")]
        if not all(path.is_file() for path in learned):
            run([PYTHON, "-m", "ecac_extractors", "extract", "--media", str(ROOT / "dataset" / "dataset"),
                 "--out", str(ROOT / "features"), "--audio-tags"], cwd=ROOT / "base_app")
    for generator, notebook in NOTEBOOKS:
        run([PYTHON, generator], cwd=src)
        # python -m nbconvert (not "jupyter nbconvert"), so the kernel is this environment's Python.
        run([PYTHON, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
             "--ExecutePreprocessor.timeout=7200", str(ROOT / "notebooks" / notebook)])
    print("done: notebooks/01_data.ipynb to notebooks/04_final.ipynb are executed with their outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebooks-only", action="store_true")
    main(parser.parse_args().notebooks_only)
