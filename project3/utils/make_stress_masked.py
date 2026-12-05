# Stress test: replace emotion words (angry, guilty, ...) in fold 0 validation by "..."
# usage: python project3/utils/make_stress_masked.py
import pickle
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

KEYWORDS = {
    "joy": "joy joyful happy happiness happily glad delighted pleased",
    "fear": "fear feared fearful afraid scared frightened terrified",
    "anger": "anger angry angered angrily furious annoyed irritated",
    "sadness": "sad sadness sadly unhappy depressed",
    "disgust": "disgust disgusted disgusting disgusts",
    "shame": "shame ashamed shameful embarrassed embarrassing humiliated",
    "guilt": "guilt guilty",
}
PATTERN = re.compile(r"\b(" + "|".join(w for ws in KEYWORDS.values() for w in ws.split()) + r")\b", re.IGNORECASE)


def mask(text):
    return PATTERN.sub("...", text)


if __name__ == "__main__":
    with open(DATA / "cross_validation_sets.pkl", "rb") as f:
        fold0 = pickle.load(f)[0][0]
    validation = [(mask(t), l) for t, l in fold0["validation"]]
    changed = sum(m != t for (m, _), (t, _) in zip(validation, fold0["validation"]))
    with open(DATA / "stress_masked.pkl", "wb") as f:
        pickle.dump([{0: {"training": fold0["training"], "validation": validation}}], f)
    print(f"masked {changed} of {len(validation)} texts -> {DATA / 'stress_masked.pkl'}")
