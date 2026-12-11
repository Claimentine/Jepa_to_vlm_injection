"""Minimal, dependency-free LoRA wrapping for nn.Linear and nn.MultiheadAttention
submodules. No peft dependency (not installed in the cluster's qwen3vl conda
env) -- this is the standard LoRA formulation (Hu et al. 2021) implemented
directly: y = base(x) + (alpha/r) * B(A(x)), with base's own weights frozen
and only the low-rank A/B factors trainable. B is zero-initialized (same
zero-init-for-exact-no-op-at-init convention used elsewhere in this project
for gates/probe heads), so wrapping a layer never changes its output until
training actually moves the LoRA weights.

Covers nn.MultiheadAttention too (not just plain nn.Linear): MHA's q/k/v
projections live in a single fused `in_proj_weight` Parameter, not a child
Linear module, so a naive "replace every nn.Linear child" pass would silently
skip them and leave those layers un-adapted -- which would make "LoRA on
every layer" false for any layer whose self-attention is nn.MultiheadAttention
(as CortexGuidedVideoPredictor's guidance_memory_readers are). LoRAMultiheadAttention
below adds a separate low-rank update to each of the fused in_proj's three
logical slices (q/k/v each get their own A/B pair, applied to their own
input) and wraps out_proj with a plain LoRALinear, so both halves of an MHA
block are covered -- and cross-attention (query/key/value with different
sequence lengths, as guidance_memory_readers actually is) works correctly,
not just self-attention.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _low_rank(x, a, b, scaling, dropout):
    """scaling * B(A(x)) with fp32 master weights cast to x's dtype for the
    matmuls: activations and memory stay in the host model's precision (bf16
    for Qwen3-VL) while the optimizer updates fp32 copies. Stored in bf16, an
    update far below bf16's resolution at the weights' magnitude is rounded away:
    job-181 (VLM LoRA lr 5e-6) changed only 4.6-8.4% of lora_A's elements per
    500 updates. Gradients flow back through .to() into the fp32 weights."""
    h = F.linear(dropout(x), a.weight.to(x.dtype))
    return F.linear(h, b.weight.to(x.dtype)) * scaling


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        # base is typically already on its final device (LoRA wrapping happens
        # after the host model's own .to(device) call) -- lora_A/B must match
        # it, or the very first forward hits a cpu/cuda mismatch (job-149:
        # "mat2 is on cpu, different from other tensors on cuda:0"). Always
        # fp32, whatever base's dtype: see _low_rank.
        self.lora_A = nn.Linear(base.in_features, r, bias=False, device=base.weight.device, dtype=torch.float32)
        self.lora_B = nn.Linear(r, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + _low_rank(x, self.lora_A, self.lora_B, self.scaling, self.dropout)

    # Passthroughs so code that introspects a plain nn.Linear's shape/weight
    # attributes (not just calls it) still works on a wrapped layer -- e.g.
    # ThinkJEPA's own thinker_predictor.py reads context_adapter.out_features
    # directly (confirmed via job-149's traceback: "'LoRALinear' object has
    # no attribute 'out_features'" once context_adapter got wrapped).
    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


class LoRAMultiheadAttention(nn.Module):
    """Wraps an existing nn.MultiheadAttention: freezes its in_proj_weight/
    in_proj_bias and out_proj, adds a low-rank update to each of the fused
    QKV in_proj's three logical slices, and wraps out_proj with LoRALinear.
    Forward signature matches nn.MultiheadAttention's (query, key, value,
    key_padding_mask=..., need_weights=..., attn_mask=...) for drop-in use.

    Q/K/V each get their OWN lora_A/lora_B pair, applied to their OWN input
    (query/key/value respectively) -- not one shared delta computed from
    query alone. That shared-delta shortcut only works for self-attention
    (query is key is value, same sequence length); guidance_memory_readers
    is real cross-attention (query = rollout tokens, key/value = a longer
    memory bank), so query and key/value have different sequence lengths
    and a query-derived delta cannot be added to a key/value projection at
    all -- confirmed by a job-149 GPU-run crash: "RuntimeError: The size of
    tensor a (1181) must match the size of tensor b (8192) at non-singleton
    dimension 1"."""

    def __init__(self, base: nn.MultiheadAttention, r=8, alpha=16, dropout=0.0):
        super().__init__()
        assert base._qkv_same_embed_dim, "LoRAMultiheadAttention assumes fused in_proj_weight"
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.embed_dim = base.embed_dim
        self.num_heads = base.num_heads
        self.r = r
        self.scaling = alpha / r
        _dev = base.in_proj_weight.device

        def _make_lora_pair():
            # fp32 master weights, as in LoRALinear (see _low_rank)
            a = nn.Linear(self.embed_dim, r, bias=False, device=_dev, dtype=torch.float32)
            b = nn.Linear(r, self.embed_dim, bias=False, device=_dev, dtype=torch.float32)
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)
            return a, b

        self.lora_A_q, self.lora_B_q = _make_lora_pair()
        self.lora_A_k, self.lora_B_k = _make_lora_pair()
        self.lora_A_v, self.lora_B_v = _make_lora_pair()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_proj_lora = LoRALinear(base.out_proj, r=r, alpha=alpha, dropout=dropout)
        self.base.out_proj = self.out_proj_lora

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, **kw):
        # Project q/k/v through the frozen fused in_proj_weight plus this
        # layer's own LoRA delta (each computed from its OWN input), then
        # run attention directly -- torch's own F.multi_head_attention_
        # forward always does its OWN in_proj, so re-entering it after
        # projecting here would double-project.
        bias = self.base.in_proj_bias
        dq = _low_rank(query, self.lora_A_q, self.lora_B_q, self.scaling, self.dropout)
        dk = _low_rank(key, self.lora_A_k, self.lora_B_k, self.scaling, self.dropout)
        dv = _low_rank(value, self.lora_A_v, self.lora_B_v, self.scaling, self.dropout)
        q = F.linear(query, self.base.in_proj_weight[: self.embed_dim], bias[: self.embed_dim] if bias is not None else None) + dq
        k = F.linear(key, self.base.in_proj_weight[self.embed_dim: 2 * self.embed_dim], bias[self.embed_dim: 2 * self.embed_dim] if bias is not None else None) + dk
        v = F.linear(value, self.base.in_proj_weight[2 * self.embed_dim:], bias[2 * self.embed_dim:] if bias is not None else None) + dv
        return self._attend(q, k, v, key_padding_mask, attn_mask)

    def _attend(self, q, k, v, key_padding_mask, attn_mask):
        # q/k/v are already fully projected (base in_proj + LoRA delta).
        # Shapes: (B, L, E) if batch_first else (L, B, E); normalize to
        # batch_first for F.scaled_dot_product_attention, then transpose
        # back for the caller's expected layout.
        bf = self.base.batch_first
        if not bf:
            q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        B, Lq, E = q.shape
        Lk = k.shape[1]
        H, Dh = self.num_heads, E // self.num_heads
        qh = q.view(B, Lq, H, Dh).transpose(1, 2)
        kh = k.view(B, Lk, H, Dh).transpose(1, 2)
        vh = v.view(B, Lk, H, Dh).transpose(1, 2)
        attn_bias = None
        if key_padding_mask is not None:
            attn_bias = torch.zeros(B, 1, 1, Lk, device=q.device, dtype=q.dtype)
            attn_bias.masked_fill_(key_padding_mask[:, None, None, :], float("-inf"))
        if attn_mask is not None:
            mask_bias = torch.zeros_like(attn_mask, dtype=q.dtype) if attn_mask.dtype == torch.bool else attn_mask.to(q.dtype)
            if attn_mask.dtype == torch.bool:
                mask_bias = mask_bias.masked_fill(attn_mask, float("-inf"))
            attn_bias = mask_bias if attn_bias is None else attn_bias + mask_bias
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=attn_bias,
            dropout_p=self.base.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, E)
        out = self.out_proj_lora(out)
        if not bf:
            out = out.transpose(0, 1)
        return out, None


def apply_lora_to_all_layers(module, r=8, alpha=16, dropout=0.0, exclude_substrings=()):
    """In-place: wraps every nn.Linear and nn.MultiheadAttention submodule of
    `module` with a LoRA adapter (frozen base weights + trainable low-rank
    A/B), skipping any whose dotted name contains one of exclude_substrings.
    Returns the list of wrapped module names, for logging/verification."""
    wrapped_names = []
    for parent_name, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if any(s in full_name for s in exclude_substrings):
                continue
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped_names.append(full_name)
            elif isinstance(child, nn.MultiheadAttention):
                setattr(parent, child_name, LoRAMultiheadAttention(child, r=r, alpha=alpha, dropout=dropout))
                wrapped_names.append(full_name)
    return wrapped_names


def freeze_all_except_lora(module):
    """Freezes every parameter in `module` except ones belonging to a
    lora_A/lora_B submodule (by name match) -- a final safety pass in case
    some parameter wasn't covered by apply_lora_to_all_layers's own
    base.requires_grad_(False) calls (e.g. LayerNorms, biases outside any
    wrapped Linear)."""
    for name, p in module.named_parameters():
        p.requires_grad_("lora_A" in name or "lora_B" in name)


def set_lora_dropout(module, active):
    """Switch only the LoRA adapters' own dropout layers on/off, whatever mode the
    host model is in. The joint trainer keeps the frozen VLM in eval() -- so its
    own dropout stays off -- and nn.Dropout does nothing in eval mode, which made
    --lora_vlm_dropout a silent no-op. Returns how many dropout layers were set."""
    n = 0
    for m in module.modules():
        if isinstance(m, (LoRALinear, LoRAMultiheadAttention)) and isinstance(m.dropout, nn.Dropout):
            m.dropout.train(active)
            n += 1
    return n


def lora_trainable_param_count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def lora_state_dict(module):
    """Only the lora_A/lora_B weights, for compact checkpointing -- saving a
    LoRA-wrapped host model's FULL state_dict would re-save every frozen
    base weight (e.g. all 2.13B of Qwen3-VL-2B) on every checkpoint, when
    only the tiny trainable delta needs to persist."""
    # Substring, not dot-anchored: LoRAMultiheadAttention's params are named
    # lora_A_q/lora_A_k/lora_A_v (and lora_B_q/k/v), not plain lora_A/lora_B,
    # so a ".lora_A." check (requiring an immediate trailing dot) would miss
    # them entirely.
    return {k: v for k, v in module.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def load_lora_state_dict(module, state_dict):
    """Inverse of lora_state_dict: loads only the lora_A/lora_B entries into
    an already-LoRA-wrapped module (apply_lora_to_all_layers must have been
    called first, so those submodules exist)."""
    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    unexpected_lora = [k for k in unexpected if ".lora_A" in k or ".lora_B" in k]
    if unexpected_lora:
        raise RuntimeError(f"unexpected LoRA keys not found in module: {unexpected_lora}")


def reset_lora_to_noop(module):
    """Zeros every lora_B weight in an already-wrapped module, restoring the
    exact no-op-at-init state (see LoRALinear/LoRAMultiheadAttention's own
    zero-init convention). For an eval script that mixes LoRA and non-LoRA
    checkpoints in one run on a single shared, already-wrapped model --
    without this, a checkpoint with no vlm_lora_state would silently
    inherit whatever LoRA deltas the PREVIOUS checkpoint in the loop left
    behind."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if ".lora_B" in name:
                p.zero_()
