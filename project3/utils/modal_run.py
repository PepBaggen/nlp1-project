"""
Run the project 3 prompting experiments (notebook questions 1.3 to 1.6) at full size on Modal GPUs,
one container per configuration. The configurations and the evaluation live in project3/utils/full_eval.py;
they are the exact choices from notebooks/project3.ipynb, but scored on all 5 CV folds (~6000 texts)
instead of 100 texts.

Results land in results/project3/modal/<config name>.json (per fold and seed: F1, accuracy, invalid
answers, predicted-label counts, every prediction and raw answer) plus a one-line summary per config
in results/project3/modal/results.txt.

One-time setup (Llama 3.2 is gated, so the containers need your Hugging Face token):
    modal secret create huggingface HF_TOKEN=<your token from huggingface.co/settings/tokens>

Usage (from the repo root):
    modal run project3/utils/modal_run.py --dry                  # list what would run
    modal run project3/utils/modal_run.py --limit 20             # smoke test: 20 texts per fold, cheap
    modal run project3/utils/modal_run.py                        # everything
    modal run project3/utils/modal_run.py --only instr           # only configs whose name contains "instr"
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "results" / "project3" / "modal"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"HF_HOME": "/cache/hf"})   # model downloads are kept on the volume between runs
    .add_local_dir(ROOT / "part1", "/root/part1", ignore=["*.ipynb", "__pycache__", "results"])
    .add_local_dir(ROOT / "project1", "/root/project1", ignore=["*.pptx", "__pycache__"])
    .add_local_dir(ROOT / "project3", "/root/project3",
                   ignore=["*.ipynb", "__pycache__", "predictions", "lora-models", "logs", "scripts"])
)
cache = modal.Volume.from_name("nlp1-hf-cache", create_if_missing=True)
app = modal.App("nlp1-project3", image=image)


@app.function(gpu="L4", timeout=3 * 60 * 60, volumes={"/cache": cache},
              secrets=[modal.Secret.from_name("huggingface")])
def run_config(name, cfg, limit=0):
    from project3.utils.full_eval import evaluate
    result = evaluate(name, cfg, device="cuda", limit=limit or None)
    cache.commit()
    return result


@app.local_entrypoint()
def main(only: str = "", dry: bool = False, limit: int = 0):
    import sys
    sys.path.insert(0, str(ROOT))
    from project3.utils.full_eval import CONFIGS

    todo = {n: c for n, c in CONFIGS.items() if only in n}
    print(f"{len(todo)} configs:", ", ".join(todo))
    if dry:
        return
    out_dir = OUT_DIR / ("smoke" if limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    progress = out_dir / "progress.txt"
    summary = out_dir / "results.txt"

    def log(line):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {line}"
        print(line)
        with open(progress, "a") as f:
            f.write(line + "\n")

    log(f"started {len(todo)} configs (limit={limit or 'none'}): {', '.join(todo)}")
    done = 0
    args = [(n, c, limit) for n, c in todo.items()]
    for result in run_config.starmap(args, return_exceptions=True, order_outputs=False):
        done += 1
        if isinstance(result, Exception):
            log(f"[{done}/{len(todo)}] FAILED: {result!r}")
            continue
        name = result["name"]
        (out_dir / f"{name}.json").write_text(json.dumps(result))
        line = (f"{name:28s} acc={result['accuracy_mean']:.4f} ± {result['accuracy_std']:.4f}  "
                f"F1(7)={result['f1_7_mean']:.4f} ± {result['f1_7_std']:.4f}  "
                f"invalid={result['invalid_total']}/{result['n_total']}  runs={len(result['runs'])}")
        log(f"[{done}/{len(todo)}] {line}")
        with open(summary, "a") as f:
            f.write(line + "\n")
    log("all done")
