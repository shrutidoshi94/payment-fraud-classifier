"""Create the compatibility checkpoint notebook from the supplied benchmark copy."""

import argparse
import hashlib
import json
import re
from pathlib import Path

SOURCE_SHA256 = "ed799380eaab828de4a3dd2123ea73f8613ed5c1bab51fdd9eb4786521a4a756"
INPUT_DISCOVERY = '''from pathlib import Path
matches = sorted(Path("/kaggle/input").rglob("train_transaction.csv"))
benchmark_inputs = next((p.parent for p in matches if p.parent.name == "ieee-fraud-detection"), None)
assert benchmark_inputs is not None, f"Competition input not found: {matches}"
print("Competition input", benchmark_inputs, flush=True)
'''
REPORT = '''
import json
score = roc_auc_score(y_train.loc[idxV], clf.predict_proba(X_train.loc[idxV,cols])[:, 1])
report = dict(roc_auc=float(score), rows=len(idxV), positives=int(y_train.loc[idxV].sum()), first_id=int(idxV[0]), last_id=int(idxV[-1]), best_iteration=int(clf.best_iteration), xgboost=xgb.__version__, pandas=pd.__version__, numpy=np.__version__, python=platform.python_version())
print("REPLICATION_RESULT", report, flush=True)
with open("benchmark_replication_metrics.json", "w") as file: json.dump(report, file)
'''


def prepare(source: Path) -> dict:
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original supplied benchmark notebook.")
    notebook = json.loads(content)
    notebook["cells"] = notebook["cells"][:37]
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"]).removeprefix("%%time\n").replace("np.str(", "str(")
        rounds = 200 if index == 23 else 100
        code = code.replace(
            "tree_method='gpu_hist'", f"tree_method='hist', device='cuda', early_stopping_rounds={rounds}"
        )
        code = re.sub(r", early_stopping_rounds=(?:100|200)\)", ")", code)
        code = re.sub(
            r"(?m)^(\s*)([A-Za-z_]+\[[^\n]+?\])\.fillna\(-1,inplace=True\)",
            r"\1\2 = \2.fillna(-1)",
            code,
        )
        if index == 3:
            code += '\nimport sys, platform\nprint("Runtime", platform.python_version(), "pandas", pd.__version__, "numpy", np.__version__, flush=True)\n'
        if index == 4:
            code = INPUT_DISCOVERY + code
        if index in (4, 26):
            code = re.sub(r"'\.\./input/ieee-fraud-detection/([^']+)'", r'benchmark_inputs / "\1"', code)
        if index == 36:
            code += REPORT
        cell.update(source=code.splitlines(keepends=True), outputs=[], execution_count=None)
    notebook["metadata"].pop("kaggle", None)
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(prepare(args.source)))
