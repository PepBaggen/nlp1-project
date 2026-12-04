import argparse
import json
import os
import pickle
import random
import time

import torch
from nltk.tokenize import sent_tokenize
from transformers import T5ForConditionalGeneration, T5Tokenizer


# The DipperParaphraser class is borrowed from the authors of the original paper (Krishna et al., 2023).
# See https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl for more details.
class DipperParaphraser(object):
    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", verbose=True):
        time1 = time.time()
        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        self.model = T5ForConditionalGeneration.from_pretrained(model, device_map="auto", dtype=torch.bfloat16)
        if verbose:
            print(f"{model} model loaded in {time.time() - time1:.0f}s")
        self.model.eval()

    def paraphrase(self, input_text, lex_diversity, order_diversity, prefix="", sent_interval=3, **kwargs):
        """Paraphrase a text using the DIPPER model.

        lex_diversity / order_diversity: multiples of 20 from 0 to 100 (0 = no change, 100 = maximal change).
        **kwargs: generation arguments like do_sample, top_p, top_k, max_length.
        """
        assert lex_diversity in [0, 20, 40, 60, 80, 100], "Lexical diversity must be one of 0, 20, 40, 60, 80, 100."
        assert order_diversity in [0, 20, 40, 60, 80, 100], "Order diversity must be one of 0, 20, 40, 60, 80, 100."

        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)

        input_text = " ".join(input_text.split())
        sentences = sent_tokenize(input_text)
        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        for sent_idx in range(0, len(sentences), sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + sent_interval])
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"

            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.to(self.model.device) for k, v in final_input.items()}

            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text.strip()


def save(output_path, paraphrases, training, fold):
    with open(f"{output_path}/paraphrases.json", "w") as f:
        json.dump(paraphrases, f, indent=2)
    gen_text = [(p["paraphrased_sentence"], p["label"]) for p in paraphrases]
    with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
        pickle.dump([{fold: {"training": training, "validation": gen_text}}], f)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--paraphrase_model", type=str, default="DipperParaphraser")
    args.add_argument("--fold", type=int, default=0)
    args.add_argument("--input_path", type=str, default="project3/data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="project3/data/paraphrases")
    args.add_argument("--lex_diversity", type=int, default=40)
    args.add_argument("--order_diversity", type=int, default=20)
    args.add_argument("--top_p", type=float, default=0.75)
    args.add_argument("--top_k", type=int, default=None)
    args.add_argument("--max_length", type=int, default=512)
    args.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    args.add_argument("--num_samples_per_class", type=int, default=100)
    args.add_argument("--seed", type=int, default=42)
    args = args.parse_args()

    output_path = os.path.join(args.output_path, args.paraphrase_model, str(args.fold))
    os.makedirs(output_path, exist_ok=True)

    if args.paraphrase_model == "DipperParaphraser":
        dp = DipperParaphraser()
    else:
        raise ValueError(f"Paraphrase model {args.paraphrase_model} not supported")

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    training = sets[0][args.fold]["training"]
    set_validation = sets[0][args.fold]["validation"]

    # Sample num_samples_per_class texts per emotion from the validation part of the fold
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    paraphrases = []
    start = time.time()
    for label in sorted(set(label for _, label in set_validation)):
        idx_class = [idx for idx, (_, l) in enumerate(set_validation) if l == label]
        for idx in random.sample(idx_class, args.num_samples_per_class):
            sentence = set_validation[idx][0]
            paraphrased_text = dp.paraphrase(
                sentence, lex_diversity=args.lex_diversity, order_diversity=args.order_diversity,
                do_sample=args.do_sample, top_p=args.top_p, top_k=args.top_k, max_length=args.max_length,
            )
            paraphrases.append({"sentence": sentence, "paraphrased_sentence": paraphrased_text,
                                "label": label, "original_order_idx": idx})
            if len(paraphrases) % 100 == 0:
                print(f"{len(paraphrases)} paraphrased ({time.time() - start:.0f}s)", flush=True)
                save(output_path, paraphrases, training, args.fold)

    save(output_path, paraphrases, training, args.fold)

    metadata = {k: v for k, v in vars(args).items() if k not in ("input_path", "output_path")}
    metadata["n_paraphrases"] = len(paraphrases)
    metadata["runtime_s"] = round(time.time() - start, 1)
    with open(f"{output_path}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
