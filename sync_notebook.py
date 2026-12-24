"""Update the notebook's embedded modules after source edits."""

import argparse
import ast
from pathlib import Path

import nbformat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "notebook", type=Path, nargs="?", default=Path("COMP9517_BirdCV_RunAll.ipynb")
    )
    file = parser.parse_args().notebook.resolve()
    notebook = nbformat.read(file, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        first, _, _ = cell.source.partition("\n")
        if first.startswith("%%birdcv_source "):
            name = first.split(maxsplit=1)[1]
            path = (file.parent / name).resolve()
            if not path.is_relative_to(file.parent):
                raise ValueError(f"Module path leaves the project folder: {name}")
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=name)
            cell.source = first + "\n" + source
        cell.outputs = []
        cell.execution_count = None
    nbformat.validate(notebook)
    nbformat.write(notebook, file)
    print("Embedded sources synchronized. Run All to generate current outputs.")


if __name__ == "__main__":
    main()
