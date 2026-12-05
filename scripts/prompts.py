"""Real prompt sources. Nothing here is synthetic.

* ``arc``: ARC-Challenge test questions, wrapped in the model's chat template.
  Short prompts (~60-120 tokens) of the kind a chat server sees.
* ``pile``: openings of documents from NeelNanda/pile-10k (a Pile sample), cut
  to a few hundred tokens. Long prompts that span many KV blocks and force
  chunked prefill.
* ``sharegpt``: first human turn of real ShareGPT conversations, with the
  length of the real reply as the output length. This is the dataset and
  sampling rule vLLM's own benchmarks use.
"""
from __future__ import annotations

import json
import random

import pandas as pd
from huggingface_hub import hf_hub_download


def _hub_file(repo: str, filename: str) -> str:
    try:
        return hf_hub_download(repo, filename, repo_type="dataset", local_files_only=True)
    except Exception:
        return hf_hub_download(repo, filename, repo_type="dataset")


def _chat(tokenizer, text: str) -> list[int]:
    if tokenizer.chat_template:
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.encode(text)


def arc_prompts(tokenizer, n: int, seed: int = 0) -> list[list[int]]:
    df = pd.read_parquet(_hub_file("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"))
    rows = df.sample(n=n, random_state=seed)
    out = []
    for _, r in rows.iterrows():
        options = "\n".join(f"{label}. {text}" for label, text in zip(r["choices"]["label"], r["choices"]["text"]))
        out.append(_chat(tokenizer, f"{r['question']}\n{options}\nExplain your reasoning, then give the letter."))
    return out


def pile_prompts(tokenizer, n: int, min_tokens: int = 200, max_tokens: int = 600, seed: int = 0) -> list[list[int]]:
    df = pd.read_parquet(_hub_file("NeelNanda/pile-10k", "data/train-00000-of-00001-4746b8785c874cc7.parquet"))
    rng = random.Random(seed)
    out = []
    for idx in rng.sample(range(len(df)), len(df)):
        ids = tokenizer.encode(df.iloc[idx]["text"])
        if len(ids) < min_tokens:
            continue
        out.append(ids[: rng.randint(min_tokens, max_tokens)])
        if len(out) == n:
            break
    return out


def sharegpt_requests(
    tokenizer, n: int, seed: int = 0, max_prompt: int = 1024, max_total: int = 2048
) -> list[tuple[list[int], int]]:
    """(prompt token ids, output length) pairs, filtered the way vLLM's benchmark does."""
    path = _hub_file("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json")
    with open(path, encoding="utf-8") as f:
        convs = [c["conversations"] for c in json.load(f) if len(c.get("conversations", [])) >= 2]
    rng = random.Random(seed)
    rng.shuffle(convs)
    out = []
    for conv in convs:
        prompt = tokenizer.encode(conv[0]["value"])
        output_len = len(tokenizer.encode(conv[1]["value"]))
        if len(prompt) < 4 or output_len < 4:
            continue
        if len(prompt) > max_prompt or len(prompt) + output_len > max_total:
            continue
        out.append((prompt, output_len))
        if len(out) == n:
            break
    return out
