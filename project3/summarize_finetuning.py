"""Summarise all LoRA fine-tuning runs into project3/results_finetuning.txt.

Finds every run in predictions/ft/ (files named qwen-0.5b-instruct-ft-lora_<tag>_0-shot_<fold>.json)
and combines them with the training logs in lora-models/<tag>/, the GPU log lora-models/gpu_<tag>.csv
and the Slurm log logs/slurm_<tag>_*.out. Rerun after new runs:

    python project3/summarize_finetuning.py
"""
import glob
import json
import os
import re
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from prompts import EMOTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(HERE, "predictions", "ft")
MODEL_DIR = os.path.join(HERE, "lora-models")
LOG_DIR = os.path.join(HERE, "logs")
OUT = os.path.join(HERE, "results_finetuning.txt")

# Reference numbers from elsewhere in the project (accuracy, mean ± std over 5 folds)
REFERENCES = [
    ("Qwen2.5-0.5B 0-shot, no fine-tuning (full_eval.py)", "0.415 ± 0.012"),
    ("Project 2 best: emb-lstm-fasttext300 (frozen)", "0.599 ± 0.021"),
    ("Project 2: embed-and-pool GloVe 50d", "0.555 ± 0.020"),
    ("Project 1", "~0.55"),
]


def find_runs():
    runs = defaultdict(dict)
    for path in glob.glob(os.path.join(PRED_DIR, "*.json")):
        m = re.search(r"ft-lora_(.+)_0-shot_(\d+)\.json$", os.path.basename(path))
        if m:
            runs[m.group(1)][int(m.group(2))] = path
    return runs


def read_config(tag):
    path = os.path.join(MODEL_DIR, tag, "qwen-0.5b-instruct-fold-0", "meta_data.json")
    if not os.path.exists(path):
        return {}
    meta = json.load(open(path))
    lc, tc = meta["lora_config"], meta["train_config"]
    modules = sorted(re.findall(r"(\w+_proj)", str(lc.get("target_modules"))))
    return {
        "r": lc.get("r"),
        "alpha": lc.get("lora_alpha"),
        "modules": ",".join(m.replace("_proj", "") for m in modules),
        "lr": tc.get("learning_rate"),
        "epochs": tc.get("num_train_epochs"),
        "batch": tc.get("per_device_train_batch_size"),
        "trainer_seed": tc.get("seed"),
    }


def summarise_run(tag, fold_files):
    accs, f1s, invalid, runtimes, eval_losses = [], [], 0, [], []
    y_all, yhat_all = [], []
    for fold in sorted(fold_files):
        preds = json.load(open(fold_files[fold])).values()
        y = [p["label"] for p in preds]
        yhat = [p["predicted_label"] for p in preds]
        y_all += y
        yhat_all += yhat
        accs.append(accuracy_score(y, yhat))
        f1s.append(f1_score(y, yhat, average="macro"))
        invalid += sum(v == -1 for v in yhat)

        hist_path = os.path.join(MODEL_DIR, tag, f"qwen-0.5b-instruct-fold-{fold}", "trainer_log_history.json")
        if os.path.exists(hist_path):
            hist = json.load(open(hist_path))
            runtimes.append(hist[-1].get("train_runtime", np.nan))
            ev = [e["eval_loss"] for e in hist if "eval_loss" in e]
            if ev:
                eval_losses.append(ev[-1])

    trainable = "?"
    logs = glob.glob(os.path.join(LOG_DIR, f"slurm_{tag}_*.out"))
    if logs:
        m = re.search(r"trainable params: ([\d,]+) \|\| all params: [\d,]+ \|\| trainable%: ([\d.]+)", open(logs[0]).read())
        if m:
            trainable = f"{m.group(1)} ({float(m.group(2)):.2f}%)"

    peak = np.nan
    gpu_path = os.path.join(MODEL_DIR, f"gpu_{tag}.csv")
    if os.path.exists(gpu_path):
        gpu = pd.read_csv(gpu_path, skipinitialspace=True)
        col = [c for c in gpu.columns if c.startswith("memory.used")][0]
        peak = gpu[col].astype(str).str.extract(r"(\d+)")[0].astype(float).max() / 1024

    per_class = f1_score(y_all, yhat_all, average=None, labels=list(range(len(EMOTIONS))))
    return {
        "run": tag,
        "folds": len(accs),
        "accuracy": f"{np.mean(accs):.3f} ± {np.std(accs):.3f}",
        "macro_F1": f"{np.mean(f1s):.3f} ± {np.std(f1s):.3f}",
        "invalid": invalid,
        "trainable_params": trainable,
        "train_s/fold": round(float(np.nanmean(runtimes)), 1) if runtimes else np.nan,
        "peak_GPU_GiB": round(float(peak), 1),
        "final_eval_loss": round(float(np.mean(eval_losses)), 3) if eval_losses else np.nan,
        "_acc_mean": np.mean(accs),
        "_per_class": dict(zip(EMOTIONS, np.round(per_class, 2))),
    }


def main():
    runs = find_runs()
    results = sorted((summarise_run(t, f) for t, f in runs.items()), key=lambda r: -r["_acc_mean"])
    configs = {r["run"]: read_config(r["run"]) for r in results}

    main_table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    config_table = pd.DataFrame([{"run": t, **c} for t, c in configs.items()])
    class_table = pd.DataFrame({r["run"]: r["_per_class"] for r in results}).T

    lines = [
        "LoRA fine-tuning resultaten — Qwen2.5-0.5B-Instruct op ISEAR",
        f"Gegenereerd door summarize_finetuning.py op {date.today()}",
        "",
        "Evaluatie: 5-fold CV (cross_validation_sets.pkl), 0-shot prompt, greedy decoding.",
        "accuracy / macro-F1 = gemiddelde ± std over folds. invalid = antwoorden zonder geldige emotie (alle folds).",
        "train_s/fold = train_runtime uit de Trainer (zonder laden/voorspellen). peak_GPU = max nvidia-smi tijdens training.",
        "final_eval_loss telt ook alle prompttokens mee (loss over de hele sequentie), dus alleen onderling vergelijken.",
        "",
        "== Resultaten (gesorteerd op accuracy) ==",
        main_table.to_string(index=False),
        "",
        "== Configuratie per run ==",
        config_table.to_string(index=False),
        "",
        "== F1 per emotie (alle folds samen) ==",
        class_table.to_string(),
        "",
        "== Referentie (accuracy) ==",
    ]
    lines += [f"  {name}: {acc}" for name, acc in REFERENCES]

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nGeschreven naar {OUT}")


if __name__ == "__main__":
    main()
