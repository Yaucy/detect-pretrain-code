import logging
logging.basicConfig(level="ERROR")

from pathlib import Path
import zlib

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from options import Options
from eval import *


def _is_qwen(name: str) -> bool:
    return name.startswith("Qwen/") or name.lower().startswith("qwen/")


def _get_device(model: torch.nn.Module) -> torch.device:
    # Works with device_map="auto" (and avoids relying on model.device)
    return next(model.parameters()).device


def _load_one_hf(model_name: str):
    """
    Load a Hugging Face causal LM and tokenizer.
    Qwen models typically require trust_remote_code=True.
    torch_dtype=torch.float32 for exact reproducibility with original repo.
    """
    model_kwargs = {
        "return_dict": True,
        "device_map": "auto",
        "torch_dtype": "auto",   # fp32 for exact reproducibility with original repo
    }
    tok_kwargs = {}

    if _is_qwen(model_name):
        model_kwargs["trust_remote_code"] = True
        tok_kwargs["trust_remote_code"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)

    # Optional safety (doesn't change scoring in this code path since we don't pad)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def load_model(name1: str, name2: str):
    model1, tokenizer1 = _load_one_hf(name1)
    model2, tokenizer2 = _load_one_hf(name2)
    return model1, model2, tokenizer1, tokenizer2


def calculatePerplexity(sentence: str, model, tokenizer, gpu: torch.device):
    """
    Returns:
      - ppl = exp(loss)
      - all_prob = list of per-token log-probabilities for each next-token prediction
      - loss = scalar NLL loss
    """
    input_ids = torch.tensor(tokenizer.encode(sentence)).unsqueeze(0).to(gpu)
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)

    loss, logits = outputs[:2]

    # token log-probabilities
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    all_prob = []
    input_ids_processed = input_ids[0][1:]
    for i, token_id in enumerate(input_ids_processed):
        all_prob.append(log_probs[0, i, token_id].item())

    return torch.exp(loss).item(), all_prob, loss.item()


def inference(model1, model2, tokenizer1, tokenizer2, text, ex):
    pred = {}

    gpu1 = _get_device(model1)
    gpu2 = _get_device(model2)

    p1, all_prob, p1_likelihood = calculatePerplexity(text, model1, tokenizer1, gpu=gpu1)
    p_lower, _, _ = calculatePerplexity(text.lower(), model1, tokenizer1, gpu=gpu1)

    p_ref, _, p_ref_likelihood = calculatePerplexity(text, model2, tokenizer2, gpu=gpu2)

    # ppl
    pred["ppl"] = p1

    # Calibrate to reference model (difference in mean token log-likelihood)
    pred["ppl/Ref_ppl (calibrate PPL to the reference model)"] = p1_likelihood - p_ref_likelihood

    # Ratio of log ppl of lower-case and normal-case
    pred["ppl/lowercase_ppl"] = -(np.log(p_lower) / np.log(p1)).item()

    # Ratio of log ppl and zlib compressed length
    zlib_entropy = len(zlib.compress(bytes(text, "utf-8")))
    pred["ppl/zlib"] = np.log(p1) / zlib_entropy

    # Min-k% probability
    for ratio in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        k_length = int(len(all_prob) * ratio)
        topk_prob = np.sort(all_prob)[:k_length]
        pred[f"Min_{ratio*100}% Prob"] = -np.mean(topk_prob).item()

    ex["pred"] = pred
    return ex


def evaluate_data(test_data, model1, model2, tokenizer1, tokenizer2, col_name):
    print(f"all data size: {len(test_data)}")
    all_output = []
    for ex in tqdm(test_data):
        text = ex[col_name]
        all_output.append(inference(model1, model2, tokenizer1, tokenizer2, text, ex))
    return all_output


if __name__ == "__main__":
    args = Options().parser.parse_args()
    args.output_dir = f"{args.output_dir}/{args.target_model}_{args.ref_model}/{args.key_name}"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load model and data
    model1, model2, tokenizer1, tokenizer2 = load_model(args.target_model, args.ref_model)

    if "jsonl" in args.data:
        data = load_jsonl(args.data)
    else:
        # Hugging Face dataset path (e.g., WikiMIA)
        dataset = load_dataset(args.data, split=f"WikiMIA_length{args.length}")
        data = convert_huggingface_data_to_list_dic(dataset)

    all_output = evaluate_data(data, model1, model2, tokenizer1, tokenizer2, args.key_name)
    fig_fpr_tpr(all_output, args.output_dir)
