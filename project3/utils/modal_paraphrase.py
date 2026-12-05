# Runs paraphrase.py (DIPPER) on a Modal A100, too big for a laptop.
# usage: modal run project3/utils/modal_paraphrase.py
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "accelerate", "sentencepiece", "protobuf", "nltk")
    .run_commands("python -m nltk.downloader -d /usr/share/nltk_data punkt_tab")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_file(ROOT / "project3/utils/paraphrase.py", "/root/paraphrase.py")
    .add_local_file(ROOT / "project3/data/cross_validation_sets.pkl", "/root/cross_validation_sets.pkl")
)
cache = modal.Volume.from_name("nlp1-hf-cache", create_if_missing=True)
app = modal.App("nlp1-paraphrase", image=image)


@app.function(gpu="A100-40GB", timeout=5 * 60 * 60, volumes={"/cache": cache})
def paraphrase(fold, n):
    import subprocess
    out = "/tmp/paraphrases"
    subprocess.run(["python", "/root/paraphrase.py", "--fold", str(fold), "--num_samples_per_class", str(n),
                    "--input_path", "/root/cross_validation_sets.pkl", "--output_path", out], check=True)
    cache.commit()
    folder = Path(out) / "DipperParaphraser" / str(fold)
    return {f.name: f.read_bytes() for f in folder.iterdir()}


@app.local_entrypoint()
def main(fold: int = 0, n: int = 100):
    files = paraphrase.remote(fold, n)
    folder = ROOT / "project3/data/paraphrases/DipperParaphraser" / str(fold)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    print(f"saved {', '.join(files)} to {folder}")
