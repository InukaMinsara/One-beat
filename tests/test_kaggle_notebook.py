import json
from pathlib import Path


def test_kaggle_notebook_is_valid_json_and_compiles():
    path = Path("kaggle/MASTERAI_Kaggle_T4.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["cells"]
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for index, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        compile(source, f"{path}#cell-{index}", "exec")
    combined = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "RUN_FULL_TRAINING = False" in combined
    assert "audit_corpus" in combined
    assert "checkpoint_latest.pt" in notebook["cells"][8]["source"][0] or "checkpoint_latest.pt" in combined
