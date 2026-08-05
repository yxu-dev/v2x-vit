import unittest

import torch.nn as nn

from v2xvit.tools.quantization.fake_quant import W8A8FakeQuantWrapper
from v2xvit.tools.quantization.quantize_model import (
    apply_w8a8_fake_quant,
    list_quantizable_modules,
    module_set_sha256,
    normalize_scopes,
)


class DummyV2XViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.pillar_vfe = nn.Module()
        self.pillar_vfe.pfn_layers = nn.ModuleList([nn.Linear(2, 2)])
        self.backbone = nn.Sequential(nn.Conv2d(1, 1, 1))
        self.shrink_conv = nn.Conv2d(1, 1, 1)
        self.naive_compressor = nn.Conv2d(1, 1, 1)
        self.sttf = nn.Linear(2, 2)
        self.hmsa = nn.Linear(2, 2)
        self.mswin = nn.Linear(2, 2)
        self.fusion_net = nn.Module()
        self.fusion_net.encoder = nn.Module()
        self.fusion_net.encoder.layers = nn.ModuleList([nn.ModuleList([
            nn.Identity(),
            nn.Module(),
        ])])
        self.fusion_net.encoder.layers[0][1].fn = nn.Module()
        self.fusion_net.encoder.layers[0][1].fn.net = nn.Sequential(
            nn.Linear(2, 2), nn.Identity(), nn.Identity(), nn.Linear(2, 2))
        self.cls_head = nn.Conv2d(1, 1, 1)
        self.reg_head = nn.Conv2d(1, 1, 1)


BASE_SCOPES = [
    "backbone",
    "compression",
    "stcm",
    "hmsa",
    "mswin",
    "fusion_ffn",
    "head",
]


def selected_names(model, scopes):
    return {
        row["name"]
        for row in list_quantizable_modules(model, scopes=scopes)
        if row["selected"]
    }


class QuantizationScopeTests(unittest.TestCase):
    def test_normalize_sorts_and_deduplicates(self):
        self.assertEqual(
            normalize_scopes(scopes=["head", "backbone", "head"]),
            ["backbone", "head"],
        )

    def test_full_cannot_be_mixed(self):
        with self.assertRaises(ValueError):
            normalize_scopes(scopes=["full", "head"])

    def test_base_scopes_are_disjoint_and_cover_full(self):
        model = DummyV2XViT()
        groups = [selected_names(model, [scope]) for scope in BASE_SCOPES]
        for index, group in enumerate(groups):
            for other in groups[index + 1:]:
                self.assertFalse(group & other)
        union = set().union(*groups)
        self.assertEqual(union, selected_names(model, ["full"]))

    def test_apply_reports_deterministic_union_hash(self):
        expected_names = selected_names(
            DummyV2XViT(), ["backbone", "compression", "head"])
        model = DummyV2XViT()
        report = apply_w8a8_fake_quant(
            model, scopes=["backbone", "compression", "head"])
        reverse_report = apply_w8a8_fake_quant(
            DummyV2XViT(), scopes=["head", "compression", "backbone"])

        self.assertEqual(
            report["scope_components"], ["backbone", "compression", "head"])
        self.assertEqual(report["num_quantized"], len(expected_names))
        self.assertEqual(report["module_set_sha256"],
                         module_set_sha256(expected_names))
        self.assertEqual(report["module_set_sha256"],
                         reverse_report["module_set_sha256"])
        wrapped = sum(
            isinstance(module, W8A8FakeQuantWrapper)
            for module in model.modules()
        )
        self.assertEqual(wrapped, len(expected_names))


if __name__ == "__main__":
    unittest.main()
