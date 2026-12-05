# LoRA r32 on original vs paraphrased fold 0. Adapters from Snellius are not in the repo,
# so this retrains fold 0 with the same settings first.
# usage: modal run project3/utils/modal_lora_paraphrases.py
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
ORIG = "project3/data/cross_validation_sets.pkl"
PARA = "project3/data/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl"
LORA = "/cache/lora"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "accelerate", "peft", "trl", "datasets", "tqdm")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(ROOT / "project3/utils", "/root/project3/utils", ignore=["__pycache__"])
    .add_local_file(ROOT / ORIG, f"/root/{ORIG}")
    .add_local_file(ROOT / PARA, f"/root/{PARA}")
)
cache = modal.Volume.from_name("nlp1-hf-cache", create_if_missing=True)
app = modal.App("nlp1-lora-paraphrases", image=image)


@app.function(gpu="A100-40GB", timeout=2 * 60 * 60, volumes={"/cache": cache})
def run():
    import subprocess
    py = lambda *a: subprocess.run(["python", *a], check=True, cwd="/root")

    if not Path(f"{LORA}/r32/qwen-0.5b-instruct-fold-0/lora-adapter").exists():
        py("project3/utils/fine_tuning.py", "--fold", "0", "--model_name", "qwen-0.5b-instruct",
           "--input_path", ORIG, "--output_dir", LORA, "--run_tag", "r32", "--r", "32", "--lora_alpha", "64")
        cache.commit()

    files = {}
    for name, data in [("original", ORIG), ("paraphrased", PARA)]:
        out = f"project3/predictions/paraphrases/{name}"
        py("project3/utils/generate.py", "--fold", "0", "--instruction_type", "0-shot",
           "--model_name", "qwen-0.5b-instruct-ft-lora", "--input_path", data, "--output_path", out,
           "--adapter_path", f"{LORA}/r32", "--run_tag", "r32-modal")
        for f in (Path("/root") / out).glob("*r32-modal*"):
            files[f"{out}/{f.name}"] = f.read_bytes()
    return files


@app.local_entrypoint()
def main():
    for path, data in run.remote().items():
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_bytes(data)
        print("saved", path)
