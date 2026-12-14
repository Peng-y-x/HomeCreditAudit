"""Execute the baseline notebook in two stages, with a local preprocessing checkpoint."""
import argparse
import contextlib
import io
import json
import os
import pickle
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preprocess", action="store_true")
    modes.add_argument("--train-from", type=Path, metavar="RUN_FOLDER")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault("MPLBACKEND", "Agg")
    notebook = json.loads(Path("phase1_baseline.ipynb").read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}
    cache_keys = ["X_train", "X_test", "y_train", "train_IDs", "test_IDs", "X_test_borrower_IDs"]
    if args.train_from:
        folder = args.train_from.resolve()
        with (folder / "features.pkl").open("rb") as stream:
            ns.update(pickle.load(stream))
        ns.update(out=folder, root=Path.cwd(), run_info=json.loads((folder / "run.json").read_text()))
        exec("import json\nfrom datetime import datetime, timezone\ndef save_state():\n p=out/'run.json.tmp'\n p.write_text(json.dumps(run_info, indent=2),encoding='utf-8')\n p.replace(out/'run.json')", ns)
        notebook = json.loads((folder / "executed.ipynb").read_text(encoding="utf-8"))
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code" or (args.preprocess and i > 31):
            continue
        if args.train_from and i <= 31 and i != 5:
            continue
        source = "".join(cell["source"])
        source = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
        print(f"Running notebook cell {i}: {source.splitlines()[0]}", flush=True)
        capture = io.StringIO()

        class Output:
            def write(self, message):
                capture.write(message)
                sys.__stdout__.write(message)
                sys.__stdout__.flush()
                return len(message)

            def flush(self):
                sys.__stdout__.flush()

        with contextlib.redirect_stdout(Output()):
            exec(compile(source, f"notebook_cell_{i}", "exec"), ns)
        cell["execution_count"] = i + 1
        cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": capture.getvalue()}]
        if "out" in ns:
            (ns["out"] / "executed.ipynb").write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    if args.preprocess:
        folder = ns["out"]
        temp = folder / "features.pkl.part"
        with temp.open("wb") as stream:
            pickle.dump({key: ns[key] for key in cache_keys}, stream, protocol=5)
        temp.replace(folder / "features.pkl")
        ns["run_info"]["status"] = "preprocessed"
        ns["save_state"]()
        print("Checkpoint:", folder, flush=True)


if __name__ == "__main__":
    main()
