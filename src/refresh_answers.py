"""Put the current answers into an executed notebook, keeping its outputs.

Regenerates the notebook from its generator and copies the outputs of the executed
notebook into it, cell by cell. It refuses when any code cell differs, because then
the outputs would no longer come from the code shown: the notebook must be executed
again. Only the Markdown cells (the answers) can change this way.

    python src/refresh_answers.py 03
"""

from __future__ import annotations

import importlib
import json
import sys

from make_notebooks import NOTEBOOKS

GENERATORS = {"01": ("make_notebooks", "part1", "01_data.ipynb"),
              "02": ("make_part2", "part2", "02_protocol.ipynb"),
              "03": ("make_part3", "part3", "03_representations.ipynb"),
              "04": ("make_part4", "part4", "04_final.ipynb")}


def refresh(key: str) -> None:
    module_name, function, file_name = GENERATORS[key]
    fresh = getattr(importlib.import_module(module_name), function)()
    path = NOTEBOOKS / file_name
    executed = json.loads(path.read_text(encoding="utf-8"))
    if len(fresh["cells"]) != len(executed["cells"]):
        raise SystemExit(f"{file_name}: the number of cells changed; execute the notebook again")
    changed = 0
    for new, old in zip(fresh["cells"], executed["cells"]):
        if new["cell_type"] != old["cell_type"]:
            raise SystemExit(f"{file_name}: the cell types changed; execute the notebook again")
        if new["cell_type"] == "code":
            if "".join(new["source"]) != "".join(old["source"]):
                raise SystemExit(f"{file_name}: code cell {new['id']} changed; execute the notebook again")
            new["outputs"] = old["outputs"]
            new["execution_count"] = old.get("execution_count")
        elif "".join(new["source"]) != "".join(old["source"]):
            changed += 1
    fresh["metadata"] = executed.get("metadata", fresh["metadata"])
    path.write_text(json.dumps(fresh, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{file_name}: {changed} Markdown cells updated, outputs kept")


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        refresh(argument)
