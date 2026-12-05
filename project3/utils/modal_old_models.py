# Project 1 (MLP, BPE indicator) and project 2 (LSTM, fastText) retrained on the same 5 folds,
# tested in-domain, on enISEAR raw/clean and on the stress test.
# usage: modal run project3/utils/modal_old_models.py
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "project3/predictions/old_models"
PKLS = ["cross_validation_sets", "ood_enisear", "ood_enisear_clean", "stress_masked"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .run_commands("python -m nltk.downloader -d /usr/share/nltk_data punkt_tab stopwords")
    .add_local_dir(ROOT / "part1", "/root/part1", ignore=["*.ipynb", "__pycache__", "results"])
    .add_local_dir(ROOT / "part2", "/root/part2", ignore=["*.ipynb", "__pycache__"])
    .add_local_dir(ROOT / "project2", "/root/project2", ignore=["*.zip", "*.npz", "*.vec", "__pycache__"])
    .add_local_dir(ROOT / "project3/data", "/root/data", ignore=["paraphrases", "*.csv"])
)
cache = modal.Volume.from_name("nlp1-embeddings", create_if_missing=True)
app = modal.App("nlp1-old-models", image=image)


def load_sets():
    import pickle
    sets = {n: pickle.load(open(f"/root/data/{n}.pkl", "rb"))[0] for n in PKLS}
    folds = sets["cross_validation_sets"]
    tests = {"in_domain": {f: folds[f]["validation"] for f in folds},
             "enisear_raw": {f: sets["ood_enisear"][f]["validation"] for f in folds},
             "enisear_clean": {f: sets["ood_enisear_clean"][f]["validation"] for f in folds},
             "stress_masked": {0: sets["stress_masked"][0]["validation"]}}
    return folds, tests


@app.function(cpu=8, timeout=2 * 60 * 60)
def project1():
    import numpy as np
    import torch
    from part1 import experiment, smlp

    class Indicator:
        def __init__(self, tok): self.tok = tok
        def __len__(self): return len(self.tok.get_vocab())
        def __call__(self, x):
            v = np.zeros(len(self)); v[list(set(self.tok.encode(x).ids))] = 1; return v

    folds, tests = load_sets()
    out = {t: {} for t in tests}
    for f, split in folds.items():
        torch.manual_seed(f)
        enc = Indicator(experiment.train_tokenizer([t for t, _ in split["training"]], 5000, 2))
        smlp.train_neural_network_model(split["training"], split["validation"], 7, enc, save_to=f"/tmp/p1-{f}",
                                        hidden_dim=128, dropout=0.5, weight_decay=0.1, num_epochs=20)
        model = smlp.load(f"/tmp/p1-{f}")
        for t in tests:
            if f in tests[t]:
                probs = smlp.predict_probs([x for x, _ in tests[t][f]], model, enc, batch_size=256)
                out[t][f] = np.asarray(probs).argmax(-1).tolist()
    return "p1_mlp_indicator", out


@app.function(gpu="T4", timeout=3 * 60 * 60, volumes={"/cache": cache})
def project2():
    import os
    import re
    import numpy as np
    import torch
    import part2
    from project2 import embeddings

    folds, tests = load_sets()
    # vocab also needs the words of enISEAR
    os.makedirs("/cache/ood", exist_ok=True)
    zip_name = embeddings.OPTIONS["fasttext300"]["file"]
    if os.path.exists(f"/cache/{zip_name}") and not os.path.exists(f"/cache/ood/{zip_name}"):
        os.symlink(f"/cache/{zip_name}", f"/cache/ood/{zip_name}")
    embeddings.EMB_DIR = Path("/cache/ood")
    texts = [x for t in tests.values() for s in t.values() for x, _ in s] + \
            [x for s in folds.values() for x, _ in s["training"]]
    keep = set()
    for tok in [part2.clslib.BasicTokenizer(True, True, True), part2.clslib.BasicTokenizer(True, False, False)]:
        for x in texts:
            keep.update(tok.tokens(x))
    keep |= {p for w in list(keep) for p in w.split("-")}
    emb = embeddings.load("fasttext300", keep)
    cache.commit()

    class HyphenSplitTokenizer(part2.clslib.BasicTokenizer):
        def tokens(self, text):
            return super().tokens(re.sub(r"(?<=\w)-(?=\w)", " ", text))
    tokenizer = HyphenSplitTokenizer(lowercase=True, remove_punct=False, remove_stopwords=False,
                                     language="english", vocab=emb.vocab)

    out = {t: {} for t in tests}
    for f, split in folds.items():
        torch.manual_seed(f)
        np.random.seed(f)
        part2.experiment.train(
            split["training"], split["validation"], tokenizer, emb, num_classes=7, save_to=f"/tmp/p2-{f}",
            enc_type="lstm", enc_kwargs={"freeze_embeddings": True, "hidden_size": 100, "word_dropout": 0.2},
            regressor_kwargs={"hidden_size1": 200, "hidden_size2": 200, "dropout": 0.5},
            opt_kwargs={"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "num_epochs": 50},
            device="cuda")
        model = part2.experiment.load(f"/tmp/p2-{f}", emb, device="cuda")
        for t in tests:
            if f in tests[t]:
                lp = part2.experiment.predict_logprobs(model, tokenizer, [x for x, _ in tests[t][f]],
                                                       batch_size=256, device="cuda")
                out[t][f] = np.asarray(lp).argmax(-1).tolist()
    return "p2_lstm_fasttext", out


@app.local_entrypoint()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for call in [project1.spawn(), project2.spawn()]:
        name, out = call.get()
        (OUT / f"{name}.json").write_text(json.dumps(out))
        print("saved", OUT / f"{name}.json")
