# Qwen 0-shot and few-shot on original vs paraphrased fold 0 (Modal version of generate-paraphrases.sh)
# usage: modal run project3/utils/modal_generate_paraphrases.py
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
ORIG = "project3/data/cross_validation_sets.pkl"
PARA = "project3/data/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "accelerate", "peft", "tqdm")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(ROOT / "project3/utils", "/root/project3/utils", ignore=["__pycache__"])
    .add_local_file(ROOT / ORIG, f"/root/{ORIG}")
    .add_local_file(ROOT / PARA, f"/root/{PARA}")
)
cache = modal.Volume.from_name("nlp1-hf-cache", create_if_missing=True)
app = modal.App("nlp1-generate-paraphrases", image=image)


@app.function(gpu="L4", timeout=60 * 60, volumes={"/cache": cache})
def generate(data, out, shot):
    import subprocess
    extra = ["--num_examples_per_class", "4"] if shot == "few-shot" else []
    subprocess.run(["python", "project3/utils/generate.py", "--fold", "0", "--instruction_type", shot,
                    "--model_name", "qwen-0.5b-instruct", "--input_path", data, "--output_path", out, *extra],
                   check=True, cwd="/root")
    cache.commit()
    return out, {f.name: f.read_bytes() for f in (Path("/root") / out).iterdir()}


@app.local_entrypoint()
def main():
    jobs = [(data, f"project3/predictions/paraphrases/{name}", shot)
            for name, data in [("original", ORIG), ("paraphrased", PARA)]
            for shot in ["0-shot", "few-shot"]]
    for out, files in generate.starmap(jobs):
        (ROOT / out).mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (ROOT / out / name).write_bytes(data)
        print(f"saved {', '.join(files)} to {out}")
