"""
Full-size version of the experiments in notebooks/project3.ipynb (questions 1.3 to 1.6).

The notebook is the light version: 100 train texts, on a laptop. This file runs the SAME choices
(same instructions, same few-shot amounts, same sampling values, same models) on all 5 CV folds
(the folds in project3/data/cross_validation_sets.pkl, also used by project 1 and 2), so every
setting is scored on the full train split (about 6000 texts, each text once, in its own fold).

It has no Modal code, so it also runs locally for a quick check:
    cd notebooks && ../.venv/bin/python -c "import sys; sys.path.append('..'); \
        from project3.utils.full_eval import CONFIGS, evaluate; print(evaluate('instr-baseline', CONFIGS['instr-baseline'], device='mps', limit=5))"
Modal runs it through project3/utils/modal_run.py.
"""
import pickle
import random
from collections import Counter
from pathlib import Path

EMOTIONS = ["joy", "fear", "anger", "sadness", "disgust", "shame", "guilt"]
CV_PICKLE = Path(__file__).resolve().parent.parent / "data" / "cross_validation_sets.pkl"

# ---------------------------------------------------------------------------------------------
# 1.3 instructions: copied exactly from the 1.3 cell of notebooks/project3.ipynb.
# ---------------------------------------------------------------------------------------------
baseline = """You are a bot that predicts the emotion in a text.
The options are: joy, fear, anger, sadness, disgust, shame, guilt.
Just respond with the emotion."""

INSTRUCTIONS = {
    "baseline": baseline,

    "no_role": """The options are: joy, fear, anger, sadness, disgust, shame, guilt.
Just respond with the emotion.""",

    "other_order": """You are a bot that predicts the emotion in a text.
The options are: guilt, shame, disgust, sadness, anger, fear, joy.
Just respond with the emotion.""",

    # explicit \n so the trailing space and indentation from the notebook survive editors
    "other_language": ("je bent een bot die de emotie in een tekst voorspelt. \n"
                       "    De opties zijn: joy, fear, anger, sadness, disgust, shame, guilt.\n"
                       "    Reageer alleen met de emotie."),

    "definitions": """You are a bot that predicts the emotion in a text.
The options are:
- joy: feeling happy or pleased
- fear: feeling afraid of danger or a threat
- anger: feeling mad at someone or something
- sadness: feeling unhappy about a loss
- disgust: feeling repulsed by something unpleasant
- shame: feeling bad about how others see you
- guilt: feeling bad about something you did wrong
Just respond with the emotion.""",

    "expert_role": """You are an expert psychologist who classifies the emotion in personal stories.
The options are: joy, fear, anger, sadness, disgust, shame, guilt.
Just respond with the emotion.""",
}
for _seed in [1, 2, 3]:
    _volgorde = random.Random(_seed).sample(EMOTIONS, len(EMOTIONS))
    INSTRUCTIONS[f"random_order_{_seed}"] = f"""You are a bot that predicts the emotion in a text.
The options are: {", ".join(_volgorde)}.
Just respond with the emotion."""

# ---------------------------------------------------------------------------------------------
# Configurations. Each one changes ONE thing relative to qwen + baseline + 0-shot + greedy.
# ---------------------------------------------------------------------------------------------
BASE = dict(model="qwen-0.5b-instruct", instruction="baseline", shots=0,
            decoding="greedy", temperature=None, top_p=None, seeds=[0])

def variant(**changes):
    return {**BASE, **changes}

CONFIGS = {}
# 1.3 instruction (instr-baseline is also the 0-shot reference for 1.4, 1.5 and 1.6)
for name in INSTRUCTIONS:
    CONFIGS[f"instr-{name}"] = variant(instruction=name)
# 1.4 number of examples per emotion (the notebook ran 1.4 on the baseline instruction)
for n in [1, 2, 4, 8]:
    CONFIGS[f"shots-{n}"] = variant(shots=n)
# 1.5 sampling: one knob at a time, 3 seeds because sampling is random
for t in [0.3, 0.7, 1.0, 1.5]:
    CONFIGS[f"temp-{t}"] = variant(decoding="sample", temperature=t, top_p=1.0, seeds=[0, 1, 2])
for p in [0.3, 0.7]:   # top_p 1.0 at temperature 1.0 is temp-1.0
    CONFIGS[f"top_p-{p}"] = variant(decoding="sample", temperature=1.0, top_p=p, seeds=[0, 1, 2])
# 1.6 other model family
CONFIGS["llama1b-baseline"] = variant(model="llama-1b-instruct")


# ---------------------------------------------------------------------------------------------
def parse(answer):
    """Same as classify() in the notebook: first emotion name in the answer, else -1 (invalid).
    The task is to output one of the 7 labels, so anything else ('sad', 'happy', ...) counts as wrong."""
    answer = answer.lower()
    for i, emo in enumerate(EMOTIONS):
        if emo in answer:
            return i
    return -1


def few_shot_instruction(instruction, training, amount):
    """Notebook 1.4: first `amount` examples per emotion, from the TRAINING part of the fold only."""
    voorbeelden = "Here are some examples:\n"
    for i, emo in enumerate(EMOTIONS):
        gevonden = 0
        for tekst, label in training:
            if label == i:
                voorbeelden += f"Input: {tekst.strip()}\nAnswer: {emo}\n"
                gevonden += 1
                if gevonden == amount:
                    break
    return instruction + "\n" + voorbeelden


def evaluate(name, cfg, device="cuda", limit=None, batch_size=64, gen=None):
    """Score one configuration on every fold (and every seed when sampling). Returns a JSON-able dict."""
    from sklearn.metrics import accuracy_score, f1_score
    from project3.utils.generate import Generation

    with open(CV_PICKLE, "rb") as f:
        folds = pickle.load(f)[0]
    if gen is None:
        gen = Generation(cfg["model"], device=device)

    result = {"name": name, "config": cfg, "runs": []}
    for fold, split in folds.items():
        instruction = INSTRUCTIONS[cfg["instruction"]]
        if cfg["shots"]:
            instruction = few_shot_instruction(instruction, split["training"], cfg["shots"])
        data = list(split["validation"])[:limit] if limit else list(split["validation"])
        texts = [t for t, _ in data]
        labels = [int(l) for _, l in data]

        for seed in cfg["seeds"]:
            raw = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                if cfg["decoding"] == "greedy":
                    _, answers = gen.generate_greedy_batch(batch, instruction)
                else:
                    _, answers = gen.generate_samples_batch(batch, instruction, temperature=cfg["temperature"],
                                                            top_p=cfg["top_p"], seed=seed * 100000 + start)
                raw += answers
            preds = [parse(a) for a in raw]
            counts = Counter(preds)
            result["runs"].append({
                "fold": fold, "seed": seed,
                # macro-F1 exactly as in the notebook: invalid (-1) counts as an extra (always wrong) class
                "f1": float(f1_score(labels, preds, average="macro")),
                # macro-F1 over the 7 emotions only
                "f1_7": float(f1_score(labels, preds, average="macro", labels=list(range(7)), zero_division=0)),
                "accuracy": float(accuracy_score(labels, preds)),
                "invalid": counts.get(-1, 0), "n": len(preds),
                "predicted": {(EMOTIONS[k] if k >= 0 else "invalid"): v for k, v in counts.most_common()},
                "labels": labels, "preds": preds, "raw": raw,
            })

    def mean_std(key):
        xs = [r[key] for r in result["runs"]]
        m = sum(xs) / len(xs)
        return m, (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5

    for key in ["f1", "f1_7", "accuracy"]:
        result[f"{key}_mean"], result[f"{key}_std"] = mean_std(key)
    result["invalid_total"] = sum(r["invalid"] for r in result["runs"])
    result["n_total"] = sum(r["n"] for r in result["runs"])
    result["instruction_fold0"] = (few_shot_instruction(INSTRUCTIONS[cfg["instruction"]], folds[0]["training"], cfg["shots"])
                                   if cfg["shots"] else INSTRUCTIONS[cfg["instruction"]])
    return result
