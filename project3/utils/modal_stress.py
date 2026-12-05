# Stress test for the LLMs (0-shot, few-shot, LoRA r32) on stress_masked.pkl
# usage: python project3/utils/make_stress_masked.py && modal run project3/utils/modal_stress.py
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = "project3/data/stress_masked.pkl"
OUT = "project3/predictions/stress_masked"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "accelerate", "peft", "tqdm")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(ROOT / "project3/utils", "/root/project3/utils", ignore=["__pycache__"])
    .add_local_file(ROOT / DATA, f"/root/{DATA}")
)
cache = modal.Volume.from_name("nlp1-hf-cache", create_if_missing=True)
app = modal.App("nlp1-stress", image=image)

RUNS = {
    "0-shot": ["--instruction_type", "0-shot", "--model_name", "qwen-0.5b-instruct"],
    "few-shot": ["--instruction_type", "few-shot", "--num_examples_per_class", "4", "--model_name", "qwen-0.5b-instruct"],
    "lora": ["--instruction_type", "0-shot", "--model_name", "qwen-0.5b-instruct-ft-lora",
             "--adapter_path", "/cache/lora/r32", "--run_tag", "r32-modal"],
}


@app.function(gpu="L4", timeout=60 * 60, volumes={"/cache": cache})
def generate(run):
    import subprocess
    subprocess.run(["python", "project3/utils/generate.py", "--fold", "0", "--input_path", DATA,
                    "--output_path", OUT, *RUNS[run]], check=True, cwd="/root")
    return {f.name: f.read_bytes() for f in (Path("/root") / OUT).iterdir()}


@app.local_entrypoint()
def main():
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    for files in generate.map(list(RUNS)):
        for name, data in files.items():
            (ROOT / OUT / name).write_bytes(data)
            print("saved", f"{OUT}/{name}")
