"""Build the out-of-domain test set from enISEAR (Troiano, Padó & Klinger, ACL 2019; ODC-By licence).

enISEAR: 1001 English event descriptions, crowdsourced in 2018 (UK workers), 143 per emotion,
same 7 labels as ISEAR. Workers completed "I felt [EMOTION] when/because ...", and the emotion
word is replaced by "..." in the released text.

Output pickle has the same layout as cross_validation_sets.pkl, so generate.py works unchanged:
    [ {fold: {"training": <ISEAR training of that fold>, "validation": <enISEAR>}} ]
- "training" stays ISEAR, so few-shot examples come from the source domain only.
- "validation" is enISEAR for every fold, so each fold's LoRA adapter is tested on the same OOD set.

Two variants are written:
- ood_enisear.pkl:       text as released ("I felt ... when my dog died.")
- ood_enisear_clean.pkl: template prefix removed ("When my dog died.") to look more like ISEAR,
                         so we can tell how much of any drop is caused by the template alone.
"""
import io
import os
import pickle
import re
import urllib.request
import zipfile

import pandas as pd

from prompts import EMOTIONS

URL = "https://www.ims.uni-stuttgart.de/documents/ressourcen/korpora/emotions/deISEARenISEAR.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")


def load_enisear() -> pd.DataFrame:
    raw = urllib.request.urlopen(URL).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        with z.open("deISEARenISEAR/enISEAR.tsv") as f:
            return pd.read_csv(f, sep="\t")


def strip_template(text: str) -> str:
    # "I felt ... when X" -> "When X";  "I felt … because X" -> "Because X"
    text = re.sub(r"^\s*I (felt|feel)\s*(\.\.\.|…)\s*", "", text)
    return text[:1].upper() + text[1:]


def main():
    df = load_enisear()
    labels = [EMOTIONS.index(e.lower()) for e in df["Prior_Emotion"]]

    # Validators (5 per text) had to guess the hidden emotion; keep their majority vote for analysis.
    vote_cols = ["Anger", "Disgust", "Fear", "Guilt", "Joy", "Sadness", "Shame"]
    majority = [EMOTIONS.index(df.loc[i, vote_cols].astype(int).idxmax().lower()) for i in df.index]

    with open(os.path.join(DATA_DIR, "cross_validation_sets.pkl"), "rb") as f:
        folds = pickle.load(f)[0]

    variants = {
        "ood_enisear.pkl": list(df["Sentence"]),
        "ood_enisear_clean.pkl": [strip_template(s) for s in df["Sentence"]],
    }
    for fname, texts in variants.items():
        pairs = list(zip(texts, labels))
        ood = {fold: {"training": folds[fold]["training"], "validation": pairs} for fold in folds}
        with open(os.path.join(DATA_DIR, fname), "wb") as f:
            pickle.dump([ood], f)
        print(f"{fname}: {len(pairs)} OOD texts, example: {pairs[0][0][:80]!r} -> {EMOTIONS[pairs[0][1]]}")

    # Extra info for the analysis (not used by generate.py)
    meta = pd.DataFrame({
        "sentence_id": df["Sentence_id"],
        "label": labels,
        "human_majority": majority,
        "human_agrees": [l == m for l, m in zip(labels, majority)],
    })
    meta.to_csv(os.path.join(DATA_DIR, "ood_enisear_meta.csv"), index=False)
    print(f"human majority vote == prompted emotion: {meta['human_agrees'].mean():.3f}")


if __name__ == "__main__":
    main()
