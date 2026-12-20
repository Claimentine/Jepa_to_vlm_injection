"""Measure how large the forward injection's update is relative to the decoder hidden
states it is added to, at each injected layer.

For a trained checkpoint, on a few val items, record per layer:
  hidden   = mean per-token L2 norm of the hidden states entering the layer
  raw      = mean per-token L2 norm of the cross-attention output (before the gate)
  ratio    = raw / hidden      -> the injected update is gate * ratio of the hidden state
and print, for a range of gate values, the relative size of the update. Used to pick
--injector_gate_init: gate 0.1 (job-232) sent the forward direction to chance.
"""
import argparse
import collections
import os
import random
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_THIS_DIR)))
sys.path.insert(0, _THIS_DIR)

from common.jepa_injection_model import DecoderLayerInjectionHook  # noqa: E402
from common.lora import apply_lora_to_all_layers, freeze_all_except_lora  # noqa: E402
import train_qa_full as fwd  # noqa: E402
from eval_forward_checkpoint import load_checkpoint_into_fresh_injector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--qa_split", required=True)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--lora_vlm_r", type=int, default=32)
    ap.add_argument("--lora_vlm_alpha", type=float, default=64.0)
    args = ap.parse_args()

    device = torch.device("cuda")
    model = AutoModelForImageTextToText.from_pretrained(fwd.MODEL_ID, dtype="auto").to(device)
    processor = AutoProcessor.from_pretrained(fwd.MODEL_ID)
    model.requires_grad_(False)
    apply_lora_to_all_layers(model, r=args.lora_vlm_r, alpha=args.lora_vlm_alpha)
    freeze_all_except_lora(model)
    model.eval()
    hidden_size = model.config.text_config.hidden_size
    injector, _ = load_checkpoint_into_fresh_injector(args.checkpoint, model, hidden_size, "middle4", 42, device)

    stats = collections.defaultdict(lambda: {"hidden": [], "raw": []})
    orig_apply = injector.apply

    def apply(layer_idx, hidden_states, condition):
        key = str(layer_idx)
        with torch.no_grad():
            c = condition.to(dtype=injector.gates[key].dtype)
            raw, _ = injector.cross_attention[key](
                injector.query_norm[key](hidden_states.to(c.dtype)), c, c, need_weights=False)
            stats[key]["hidden"].append(hidden_states.float().norm(dim=-1).mean().item())
            stats[key]["raw"].append(raw.float().norm(dim=-1).mean().item())
        return orig_apply(layer_idx, hidden_states, condition)

    injector.apply = apply
    hook = DecoderLayerInjectionHook(model, injector)
    with open(args.qa_split) as f:
        import json
        items = [it for it in json.load(f)["val"] if fwd.has_features(it)][: args.limit]
    tally = fwd.evaluate_logprob(model, processor, hook, injector, items, "cross_attn", 64,
                                 processor.tokenizer.pad_token_id, device, random.Random(42 + 7919),
                                 symmetric=True)
    print(f"[INFO] {len(items)} items, acc {tally.summary_str()}")
    for key in sorted(stats, key=int):
        h = sum(stats[key]["hidden"]) / len(stats[key]["hidden"])
        r = sum(stats[key]["raw"]) / len(stats[key]["raw"])
        g = injector.gates[key].item()
        print(f"[SCALE] layer {key}: hidden {h:.1f}  raw update {r:.1f}  ratio {r / h:.3f}  "
              f"trained gate {g:+.4f} -> update/hidden {abs(g) * r / h:.4f}  | "
              + "  ".join(f"gate {x}: {x * r / h:.3f}" for x in (0.003, 0.01, 0.02, 0.05, 0.1)))


if __name__ == "__main__":
    main()
