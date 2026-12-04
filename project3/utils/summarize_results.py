"""Summarise project 3 results into project3/results/:

- results_finetuning.txt: LoRA sweep on ISEAR (predictions/ft/, lora-models/, logs/)
- results_ood.txt:        domain shift to enISEAR (predictions/ood_enisear*/), compared with in-domain ISEAR

Rerun after new runs:
    python project3/utils/summarize_results.py
"""
import glob
import json
import os
import re
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from prompts import EMOTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)  # project3/
PRED_DIR = os.path.join(PROJ, "predictions")
MODEL_DIR = os.path.join(PROJ, "lora-models")
LOG_DIR = os.path.join(PROJ, "logs")
DATA_DIR = os.path.join(PROJ, "data")
OUT_DIR = os.path.join(PROJ, "results")

LABELS = list(range(len(EMOTIONS)))

# In-domain ISEAR accuracy of the base model, from full_eval.py (documentation.md, 1.3 and 1.4)
BASE_IN_DOMAIN = {
    "base 0-shot": "0.415 ± 0.012",
    "base few-shot (4/emotie)": "0.465 ± 0.013",
}
REFERENCES = [
    ("Qwen2.5-0.5B 0-shot, no fine-tuning (full_eval.py)", "0.415 ± 0.012"),
    ("Project 2 best: emb-lstm-fasttext300 (frozen)", "0.599 ± 0.021"),
    ("Project 2: embed-and-pool GloVe 50d", "0.555 ± 0.020"),
    ("Project 1", "~0.55"),
]


# ---------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------
def load_preds(path):
    """Return (y, yhat) lists in the original order of the test set."""
    preds = json.load(open(path))
    items = [preds[str(i)] for i in range(len(preds))]
    return [p["label"] for p in items], [p["predicted_label"] for p in items]


def mean_std(values):
    if len(values) == 1:
        return f"{values[0]:.3f} (1 run)"
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def fold_files(directory, prefix, instruction_type="0-shot"):
    """{fold: path} for files named <prefix>_<instruction_type>_<fold>.json"""
    out = {}
    for path in glob.glob(os.path.join(directory, f"{prefix}_{instruction_type}_*.json")):
        m = re.search(rf"{re.escape(prefix)}_{instruction_type}_(\d+)\.json$", os.path.basename(path))
        if m:
            out[int(m.group(1))] = path
    return dict(sorted(out.items()))


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nGeschreven naar {os.path.normpath(path)}\n")


# ---------------------------------------------------------------------------------------------
# Fine-tuning sweep
# ---------------------------------------------------------------------------------------------
def find_ft_runs():
    runs = defaultdict(dict)
    for path in glob.glob(os.path.join(PRED_DIR, "ft", "*.json")):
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


def summarise_ft_run(tag, files):
    accs, f1s, invalid, runtimes, eval_losses = [], [], 0, [], []
    y_all, yhat_all = [], []
    for fold, path in sorted(files.items()):
        y, yhat = load_preds(path)
        y_all += y
        yhat_all += yhat
        accs.append(accuracy_score(y, yhat))
        f1s.append(f1_score(y, yhat, average="macro", labels=LABELS))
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
        m = re.search(r"trainable params: ([\d,]+) \|\| all params: [\d,]+ \|\| trainable%: ([\d.]+)",
                      open(sorted(logs)[-1]).read())
        if m:
            trainable = f"{m.group(1)} ({float(m.group(2)):.2f}%)"

    peak = np.nan
    gpu_path = os.path.join(MODEL_DIR, f"gpu_{tag}.csv")
    if os.path.exists(gpu_path):
        gpu = pd.read_csv(gpu_path, skipinitialspace=True)
        col = [c for c in gpu.columns if c.startswith("memory.used")][0]
        peak = gpu[col].astype(str).str.extract(r"(\d+)")[0].astype(float).max() / 1024

    per_class = f1_score(y_all, yhat_all, average=None, labels=LABELS)
    return {
        "run": tag,
        "folds": len(accs),
        "accuracy": mean_std(accs),
        "macro_F1": mean_std(f1s),
        "invalid": invalid,
        "trainable_params": trainable,
        "train_s/fold": round(float(np.nanmean(runtimes)), 1) if runtimes else np.nan,
        "peak_GPU_GiB": round(float(peak), 1),
        "final_eval_loss": round(float(np.mean(eval_losses)), 3) if eval_losses else np.nan,
        "_acc_mean": np.mean(accs),
        "_per_class": dict(zip(EMOTIONS, np.round(per_class, 2))),
    }


def summarise_finetuning():
    runs = find_ft_runs()
    if not runs:
        print("Geen fine-tuning resultaten gevonden.")
        return
    results = sorted((summarise_ft_run(t, f) for t, f in runs.items()), key=lambda r: -r["_acc_mean"])
    configs = {r["run"]: read_config(r["run"]) for r in results}

    main_table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    config_table = pd.DataFrame([{"run": t, **c} for t, c in configs.items()])
    class_table = pd.DataFrame({r["run"]: r["_per_class"] for r in results}).T

    lines = [
        "LoRA fine-tuning resultaten — Qwen2.5-0.5B-Instruct op ISEAR",
        f"Gegenereerd door summarize_results.py op {date.today()}",
        "",
        "Evaluatie: 5-fold CV (cross_validation_sets.pkl), 0-shot prompt, greedy decoding.",
        "accuracy / macro-F1 = gemiddelde ± std over folds. invalid = antwoorden zonder geldige emotie (alle folds).",
        "train_s/fold = train_runtime uit de Trainer (zonder laden/voorspellen). peak_GPU = max nvidia-smi tijdens training.",
        "final_eval_loss telt ook alle prompttokens mee (loss over de hele sequentie), dus alleen onderling vergelijken.",
        "trainer_seed: fine_tuning.py geeft --seed niet door aan de Trainer, dus alle runs gebruikten seed 42.",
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
    write(os.path.join(OUT_DIR, "results_finetuning.txt"), lines)


# ---------------------------------------------------------------------------------------------
# Out-of-domain: enISEAR
# ---------------------------------------------------------------------------------------------
def ood_approaches(directory):
    """Approaches found in an OOD prediction folder: name -> {fold: path}."""
    found = {}
    zero = fold_files(directory, "qwen-0.5b-instruct", "0-shot")
    if zero:
        found["base 0-shot"] = zero
    few = fold_files(directory, "qwen-0.5b-instruct", "few-shot")
    if few:
        found["base few-shot (4/emotie)"] = few
    for path in sorted(glob.glob(os.path.join(directory, "qwen-0.5b-instruct-ft-lora_*_0-shot_*.json"))):
        tag = re.search(r"ft-lora_(.+)_0-shot_\d+\.json$", os.path.basename(path)).group(1)
        found.setdefault(f"LoRA {tag}", fold_files(directory, f"qwen-0.5b-instruct-ft-lora_{tag}", "0-shot"))
    return found


def in_domain_lora(tag):
    files = find_ft_runs().get(tag)
    if not files:
        return "?"
    return mean_std([accuracy_score(*load_preds(p)) for p in files.values()])


def summarise_ood():
    meta_path = os.path.join(DATA_DIR, "ood_enisear_meta.csv")
    variants = {"raw": "ood_enisear", "clean": "ood_enisear_clean"}
    if not os.path.exists(meta_path) or not os.path.isdir(os.path.join(PRED_DIR, "ood_enisear")):
        print("Geen OOD-resultaten gevonden.")
        return
    meta = pd.read_csv(meta_path)
    agree = meta["human_agrees"].values.astype(bool)
    human = meta["human_majority"].values

    rows, per_class, pred_dist, confusions = [], {}, {}, {}
    for variant, folder in variants.items():
        directory = os.path.join(PRED_DIR, folder)
        if not os.path.isdir(directory):
            continue
        for name, files in ood_approaches(directory).items():
            accs, f1s, acc_agree, acc_human, invalid = [], [], [], [], 0
            y_all, yhat_all = [], []
            for path in files.values():
                y, yhat = load_preds(path)
                y, yhat = np.array(y), np.array(yhat)
                accs.append(accuracy_score(y, yhat))
                f1s.append(f1_score(y, yhat, average="macro", labels=LABELS))
                acc_agree.append(accuracy_score(y[agree], yhat[agree]))
                acc_human.append(accuracy_score(human, yhat))
                invalid += int((yhat == -1).sum())
                y_all += list(y)
                yhat_all += list(yhat)

            if name.startswith("LoRA"):
                in_dom = in_domain_lora(name.split(" ", 1)[1])
            else:
                in_dom = BASE_IN_DOMAIN.get(name, "?")
            in_dom_mean = float(in_dom.split()[0]) if in_dom[0].isdigit() else np.nan

            rows.append({
                "aanpak": name,
                "variant": variant,
                "runs": len(accs),
                "ISEAR_acc": in_dom,
                "enISEAR_acc": mean_std(accs),
                "verschil": f"{np.mean(accs) - in_dom_mean:+.3f}",
                "macro_F1": mean_std(f1s),
                "acc_eens(797)": f"{np.mean(acc_agree):.3f}",
                "acc_vs_mensen": f"{np.mean(acc_human):.3f}",
                "invalid": invalid,
            })
            key = f"{name} [{variant}]"
            per_class[key] = dict(zip(EMOTIONS, np.round(f1_score(y_all, yhat_all, average=None, labels=LABELS), 2)))
            counts = pd.Series(yhat_all).value_counts(normalize=True)
            pred_dist[key] = {e: round(float(counts.get(i, 0)), 2) for i, e in enumerate(EMOTIONS)}
            if variant == "raw":
                cm = confusion_matrix(y_all, yhat_all, labels=LABELS)
                confusions[name] = pd.DataFrame(cm, index=[f"echt {e}" for e in EMOTIONS], columns=EMOTIONS)

    human_per_class = {e: round(float(agree[meta["label"].values == i].mean()), 2) for i, e in enumerate(EMOTIONS)}

    lines = [
        "Domain shift: ISEAR -> enISEAR (Troiano et al., 2019) — Qwen2.5-0.5B-Instruct",
        f"Gegenereerd door summarize_results.py op {date.today()}",
        "",
        "enISEAR: 1001 teksten, 143 per emotie. raw = 'I felt ... when ...', clean = sjabloon aan het begin weggehaald.",
        "Few-shot voorbeelden komen uit de ISEAR-training van elke fold; LoRA: elke fold-adapter getest op heel enISEAR.",
        "base 0-shot is 1 run (greedy, voor elke fold identiek), de andere zijn 5 runs (gemiddelde ± std).",
        "",
        "Kolommen:",
        "  ISEAR_acc      in-domain accuracy (base: full_eval.py, LoRA: predictions/ft)",
        "  verschil       enISEAR_acc - ISEAR_acc",
        "  acc_eens(797)  accuracy op de 797 teksten waar de meerderheid van 5 menselijke validators het label koos",
        "  acc_vs_mensen  hoe vaak het model hetzelfde kiest als de meerderheid van de validators",
        "  Let op: few-shot in full_eval.py pakt de eerste 4 voorbeelden per emotie, generate.py kiest ze willekeurig",
        "  (en een iets ander kopje). Het ISEAR-getal voor few-shot is dus niet exact dezelfde opzet.",
        "",
        "== Accuracy in-domain vs. enISEAR ==",
        pd.DataFrame(rows).to_string(index=False),
        "",
        f"Menselijk plafond: meerderheid validators = label in {agree.mean():.3f} van de teksten.",
        "Per emotie: " + ", ".join(f"{e} {v:.2f}" for e, v in human_per_class.items()),
        "",
        "== F1 per emotie op enISEAR ==",
        pd.DataFrame(per_class).T.to_string(),
        "",
        "== Verdeling van voorspellingen (aandeel; echte verdeling is 0.14 per emotie) ==",
        pd.DataFrame(pred_dist).T.to_string(),
        "",
    ]
    for name, cm in confusions.items():
        lines += [f"== Confusion matrix {name} [raw], alle runs opgeteld (rij = echt, kolom = voorspeld) ==",
                  cm.to_string(), ""]
    lines += ["Nog niet gedaan: project 1 en 2 op enISEAR (nodig voor de vergelijking in vraag 4)."]
    write(os.path.join(OUT_DIR, "results_ood.txt"), lines)


if __name__ == "__main__":
    summarise_finetuning()
    summarise_ood()
