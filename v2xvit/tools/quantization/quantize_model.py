import re

import torch.nn as nn

from .fake_quant import W8A8FakeQuantWrapper


SUPPORTED_TYPES = (nn.Conv2d, nn.Linear)

SCOPE_PATTERNS = {
    "full": [r".*"],
    "backbone": [
        r"pillar_vfe",
        r"pfn_layers",
        r"scatter",
        r"backbone",
        r"blocks",
        r"deblocks",
        r"bev",
        r"shrink_conv",
    ],
    "compression": [
        r"naive_compressor",
        r"compress",
        r"compression",
    ],
    "stcm": [
        r"sttf",
        r"rte",
        r"temporal",
        r"spatial_correction",
        r"prior_feed",
    ],
    "hmsa": [
        r"hmsa",
        r"cav_attn",
        r"cavattention",
        r"hgtcavattention",
        r"k_linears",
        r"q_linears",
        r"v_linears",
        r"a_linears",
        r"agent",
    ],
    "mswin": [
        r"mswin",
        r"pwindow",
        r"pyramidwindow",
        r"basewindow",
        r"pwmsa",
        r"window",
        r"split_attn",
    ],
    "fusion_ffn": [
        r"fusion_net\.encoder\.layers\.[0-9]+\.1\.fn\.net\.[03]$",
    ],
    "head": [
        r"cls_head",
        r"reg_head",
        r"head",
        r"classification",
        r"regression",
    ],
}


def _matches_scope(module_name, scope):
    if scope not in SCOPE_PATTERNS:
        raise ValueError(f"Unknown quant_scope: {scope}")
    return any(re.search(pattern, module_name, re.IGNORECASE)
               for pattern in SCOPE_PATTERNS[scope])


def list_quantizable_modules(model, scope="full"):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, SUPPORTED_TYPES):
            rows.append({
                "name": name,
                "type": module.__class__.__name__,
                "selected": _matches_scope(name, scope),
            })
    return rows


def _set_child_module(root, module_name, new_module):
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def apply_w8a8_fake_quant(model, scope="full",
                          weight_bits=8, activation_bits=8):
    selected = []

    # Snapshot first; do not mutate while iterating named_modules().
    candidates = list(model.named_modules())
    for name, module in candidates:
        if name == "":
            continue
        if not isinstance(module, SUPPORTED_TYPES):
            continue
        if not _matches_scope(name, scope):
            continue
        _set_child_module(
            model,
            name,
            W8A8FakeQuantWrapper(
                module,
                weight_bits=weight_bits,
                activation_bits=activation_bits,
            ),
        )
        selected.append(name)

    skipped = []
    for name, module in model.named_modules():
        type_name = module.__class__.__name__.lower()
        if "conv" in type_name and not isinstance(
                module, (nn.Conv2d, W8A8FakeQuantWrapper)):
            skipped.append(f"{name}:{module.__class__.__name__}")

    return {
        "scope": scope,
        "weight_bits": weight_bits,
        "activation_bits": activation_bits,
        "num_quantized": len(selected),
        "quantized_modules": selected,
        "skipped_conv_like_modules": skipped,
    }
