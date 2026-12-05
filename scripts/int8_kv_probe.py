"""Where does int8 KV error come from in Qwen2.5-0.5B? Teacher-forced next-token check on CPU, fp32.

For positions t, run token t on a cache of tokens [0, t) that was quantized then dequantized, and compare
the logits with the unquantized model. Schemes:
  per-token   : one scale per (token, KV head) for K and V (what the engine does)
  K-only      : per-token K, V exact
  V-only      : K exact, per-token V
  per-channel : K scaled per (channel, KV head) over the prefix (KIVI style), V per-token
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

torch.set_num_threads(2)  # CPU, fp32; about 10 minutes
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()

TEXTS = [
    "The history of the printing press begins in the fifteenth century, when movable type made it possible to produce books far faster than scribes could copy them. Within a few decades, presses had spread across Europe, and the price of a book fell sharply. Literacy rose, new ideas travelled quickly, and arguments that once stayed local became continental debates.",
    "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n\n# The function runs in linear time because each element is appended exactly once.",
    "To bake a simple loaf of bread, mix flour, water, salt and yeast, then knead the dough until it is smooth and elastic. Let it rise in a warm place until it doubles in size, shape it, let it rise again, and bake it in a hot oven until the crust is brown and the loaf sounds hollow when tapped.",
    "Photosynthesis converts light energy into chemical energy. In the light reactions, chlorophyll absorbs photons and water is split, releasing oxygen. The energy is stored in ATP and NADPH, which the Calvin cycle then uses to fix carbon dioxide into sugars that the plant can use for growth.",
]


def q_token(x):  # x [B, KV, T, D]: scale per (token, head) over D
    s = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-8)
    return (x / s).round().clamp(-127, 127) * s


def q_channel(x):  # scale per (channel, head) over tokens
    s = (x.abs().amax(-2, keepdim=True) / 127).clamp_min(1e-8)
    return (x / s).round().clamp(-127, 127) * s


SCHEMES = {
    "per-token": (q_token, q_token),
    "K-only": (q_token, lambda v: v),
    "V-only": (lambda k: k, q_token),
    "per-channel K": (q_channel, q_token),
}


def layer_kv(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def make_cache(kvs):
    c = DynamicCache()
    for i, (k, v) in enumerate(kvs):
        c.update(k, v, i)
    return c


stats = {s: [0, 0, 0.0] for s in SCHEMES}  # agree, n, kl sum
outlier = []
with torch.no_grad():
    for text in TEXTS:
        ids = tok(text, return_tensors="pt").input_ids
        out = model(ids, use_cache=True)
        ref_logits = out.logits[0]
        kvs = layer_kv(out.past_key_values)
        for k, _ in kvs:  # how lopsided are K channels? max channel amax / median channel amax
            ch = k.abs().amax(-2)  # [1, KV, D]
            outlier.append((ch.amax(-1) / ch.median(-1).values).mean().item())
        T = ids.shape[1]
        positions = list(range(8, T - 1, max(1, (T - 9) // 24)))
        for name_, (fk, fv) in SCHEMES.items():
            for t in positions:
                cache = make_cache([(fk(k[:, :, :t].clone()), fv(v[:, :, :t].clone())) for k, v in kvs])
                lo = model(ids[:, t:t + 1], past_key_values=cache, position_ids=torch.tensor([[t]])).logits[0, -1]
                ref = ref_logits[t]
                st = stats[name_]
                st[0] += int(lo.argmax() == ref.argmax())
                st[1] += 1
                st[2] += torch.nn.functional.kl_div(lo.log_softmax(-1), ref.log_softmax(-1), log_target=True,
                                                    reduction="sum").item()
        print(f"text done, T={T}", file=sys.stderr, flush=True)

print(f"K channel outlier ratio (max channel amax / median channel amax), mean over layers and heads: "
      f"{sum(outlier) / len(outlier):.1f}, max {max(outlier):.1f}")
for s, (a, n, kl) in stats.items():
    print(f"{s:14s} top-1 agreement {a}/{n} = {a / n:.3f}   mean KL {kl / n:.4f}")
