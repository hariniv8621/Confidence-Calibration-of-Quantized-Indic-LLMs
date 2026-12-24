"""Layer sensitivity and mixed-precision helpers (no bitsandbytes needed for the sensitivity part).

Sensitivity of a transformer block = KL(full-precision next-token distribution || distribution
when ONLY that block's linear weights are replaced by a simulated 4-bit round-trip), averaged over
calibration prompts. Mixed precision = keep the top-k% most sensitive blocks in FP16, quantize the rest to NF4.
"""
import copy, re, torch
import torch.nn.functional as F


def fake_quant_4bit(w, group=64):
    """Symmetric group-wise INT4 round trip (a data-free stand-in for NF4 error), returns same shape/dtype."""
    shp, dt = w.shape, w.dtype
    x = w.float().reshape(-1, group) if w.numel() % group == 0 else None
    if x is None:
        return w
    s = x.abs().amax(1, keepdim=True).clamp_min(1e-8) / 7.0
    return ((x / s).round().clamp(-8, 7) * s).reshape(shp).to(dt)


def get_blocks(model):
    """Return (name_prefix, list_of_blocks) for decoder-only HF models.
    Plain causal models keep their blocks at model.model.layers (Llama, Qwen); multimodal wrappers such as Gemma 3
    keep the text blocks at model.model.language_model.layers. The vision tower's own layers are ignored."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return "model.layers", list(inner.layers)
    best = None
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList) and not any(k in name for k in ("vision", "visual", "siglip", "audio")):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is not None:
        return best[0], list(best[1])
    raise ValueError("unsupported architecture: could not find the decoder blocks")


@torch.no_grad()
def block_sensitivity(model, tok, texts, max_len=256, group=64):
    """Per-block KL sensitivity of a FP16/FP32 model. `texts` = calibration strings (use the evaluation languages)."""
    dev = next(model.parameters()).device
    texts = list(texts); chunk = 8                       # small chunks: full-vocabulary logits for many long prompts do not fit on a 15 GB GPU
    encs = [tok(texts[i:i + chunk], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev) for i in range(0, len(texts), chunk)]

    def logp():
        outs = []
        for enc in encs:
            try:
                o = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                o = model(**enc).logits[:, -1, :].float()
            outs.append(F.log_softmax(o, -1))
        return torch.cat(outs)

    ref = logp()
    _, blocks = get_blocks(model)
    sens = []
    for blk in blocks:
        saved = {n: p.data.clone() for n, p in blk.named_parameters() if p.ndim == 2}
        for n, p in blk.named_parameters():
            if n in saved:
                p.data = fake_quant_4bit(p.data, group)
        lp = logp()
        kl = F.kl_div(lp, ref, log_target=True, reduction="batchmean").item()  # KL(ref || quantized-block)
        for n, p in blk.named_parameters():
            if n in saved:
                p.data = saved[n]
        sens.append(kl)
    return sens


def keep_blocks(sens, frac):
    """Indices of the top `frac` most sensitive blocks."""
    k = int(round(frac * len(sens)))
    return sorted(sorted(range(len(sens)), key=lambda i: -sens[i])[:k])


def skip_modules(keep_idx, prefix="model.layers"):
    """Module names for BitsAndBytesConfig(llm_int8_skip_modules=...): these blocks stay in FP16."""
    return [f"{prefix}.{i}" for i in keep_idx] + ["lm_head", "vision_tower", "multi_modal_projector"]      # the last two exist only in multimodal models (Gemma 3)
