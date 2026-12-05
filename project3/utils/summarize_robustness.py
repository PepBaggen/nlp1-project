# Writes project3/results/results_robustness.txt (project 1/2 on enISEAR + stress test)
# usage: python project3/utils/summarize_robustness.py
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "predictions"
lines = []
def say(s=""):
    print(s)
    lines.append(s)


data = {n: pickle.load(open(ROOT / f"data/{n}.pkl", "rb"))[0]
        for n in ["cross_validation_sets", "ood_enisear", "ood_enisear_clean", "stress_masked"]}
gold = {"in_domain": {f: [l for _, l in s["validation"]] for f, s in data["cross_validation_sets"].items()},
        "enisear_raw": {f: [l for _, l in s["validation"]] for f, s in data["ood_enisear"].items()},
        "enisear_clean": {f: [l for _, l in s["validation"]] for f, s in data["ood_enisear_clean"].items()}}
acc = lambda p, y: float(np.mean(np.array(p) == np.array(y)))

old = {"Project 1: MLP + BPE-indicator": "p1_mlp_indicator", "Project 2: LSTM + fastText": "p2_lstm_fasttext"}
say("== 1. Project 1 en 2 op enISEAR (5 folds, seed 0, accuracy gemiddelde ± std) ==")
say(f"{'model':32s} {'ISEAR':>14s} {'enISEAR raw':>14s} {'enISEAR clean':>14s} {'verschil raw':>13s} {'verschil clean':>15s}")
for name, file in old.items():
    p = json.load(open(PRED / f"old_models/{file}.json"))
    r = {t: [acc(p[t][str(f)], gold[t][f]) for f in gold[t]] for t in gold}
    m = {t: np.mean(v) for t, v in r.items()}
    fmt = lambda t: f"{m[t]:.3f} ± {np.std(r[t]):.3f}"
    say(f"{name:32s} {fmt('in_domain'):>14s} {fmt('enisear_raw'):>14s} {fmt('enisear_clean'):>14s} "
        f"{m['enisear_raw'] - m['in_domain']:>+13.3f} {m['enisear_clean'] - m['in_domain']:>+15.3f}")
say("(LLM-cijfers: zie results_ood.txt)")

say()
say("== 2. Stresstest: emotiewoorden gemaskeerd (fold 0) ==")
orig = [t for t, _ in data["cross_validation_sets"][0]["validation"]]
masked = [t for t, _ in data["stress_masked"][0]["validation"]]
y = np.array(gold["in_domain"][0])
hit = np.array([a != b for a, b in zip(orig, masked)])
say(f"{hit.sum()} van {len(y)} teksten bevatten een emotiewoord; alleen die worden vergeleken.")
llm_file = lambda d, f: [v["predicted_label"] for v in json.load(open(PRED / d / f"{f}_0.json")).values()]
runs = {
    "Qwen 0-shot": (llm_file("paraphrases/original", "qwen-0.5b-instruct_0-shot"),
                    llm_file("stress_masked", "qwen-0.5b-instruct_0-shot")),
    "Qwen few-shot (4/emotie)": (llm_file("paraphrases/original", "qwen-0.5b-instruct_few-shot"),
                                 llm_file("stress_masked", "qwen-0.5b-instruct_few-shot")),
    "LoRA r32": (llm_file("paraphrases/original", "qwen-0.5b-instruct-ft-lora_r32-modal_0-shot"),
                 llm_file("stress_masked", "qwen-0.5b-instruct-ft-lora_r32-modal_0-shot")),
}
for name, file in old.items():
    p = json.load(open(PRED / f"old_models/{file}.json"))
    runs[name] = (p["in_domain"]["0"], p["stress_masked"]["0"])
say(f"{'model':32s} {'origineel':>9s} {'gemaskeerd':>10s} {'verschil':>9s} {'goed->fout':>10s} {'fout->goed':>10s} {'McNemar p':>9s}"
    f" {'rest (geen woord)':>17s}")
for name, (po, pm) in runs.items():
    po, pm = np.array(po)[hit], np.array(pm)[hit]
    yy = y[hit]
    b, c = int(((po == yy) & (pm != yy)).sum()), int(((po != yy) & (pm == yy)).sum())
    rest = acc(np.array(runs[name][0])[~hit], y[~hit])
    say(f"{name:32s} {acc(po, yy):9.3f} {acc(pm, yy):10.3f} {acc(pm, yy) - acc(po, yy):+9.3f} {b:10d} {c:10d}"
        f" {binomtest(b, b + c).pvalue if b + c else 1:9.3f} {rest:17.3f}")
say("rest = accuracy op de teksten zonder emotiewoord (die verandert de stresstest niet).")

(ROOT / "results/results_robustness.txt").write_text("\n".join(lines) + "\n")
