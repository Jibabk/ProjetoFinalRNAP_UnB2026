"""Testes do decodificador, do modelo completo e da BCE mascarada, em CPU."""
from pathlib import Path

import torch
import yaml

from terrafm_temporal.data.annual import N_FEAT
from terrafm_temporal.models.baselines import MeanTemporalHead
from terrafm_temporal.models.decoder import Decoder
from terrafm_temporal.models.model import TemporalForestModel, build_model, masked_bce
from terrafm_temporal.models.temporal_mamba import MambaTemporalHead

ROOT = Path(__file__).resolve().parents[1]


def test_decoder_output_shape():
    dec = Decoder(d=8, hidden=4).eval()
    out = dec(torch.randn(1, 2, 196, 8), torch.randn(1, 2, N_FEAT, 224, 224))
    assert out.shape == (1, 2, 224, 224)


def test_decoder_token_grid_alignment():
    dec = Decoder(d=8, hidden=4)
    maps = torch.zeros(1, 1, 196, 8)
    maps[0, 0, 2 * 14 + 9, 0] = 1.0
    up = dec.upsample(maps)  # [B*Y, d, 224, 224]
    flat = up[0, 0].flatten().argmax().item()
    r, c = divmod(flat, 224)
    assert 32 <= r < 48 and 144 <= c < 160


def test_decoder_years_independent():
    torch.manual_seed(0)
    dec = Decoder(d=8, hidden=4).eval()
    maps = torch.randn(1, 2, 196, 8)
    feat = torch.randn(1, 2, N_FEAT, 224, 224)
    a = dec(maps, feat)
    maps2 = maps.clone()
    maps2[:, 0] = torch.randn(1, 196, 8)
    b = dec(maps2, feat)
    assert torch.equal(a[:, 1], b[:, 1])
    assert not torch.equal(a[:, 0], b[:, 0])


def test_masked_bce_ignores_nodata():
    target = torch.tensor([[1, 0, -1], [0, -1, 1]], dtype=torch.int8)
    base = torch.tensor([[0.3, -0.2, 0.0], [0.1, 0.0, 1.0]])
    other = base.clone()
    other[target == -1] = 1e4
    assert torch.equal(masked_bce(base, target, 2.0), masked_bce(other, target, 2.0))
    # valor esperado nos 4 pixels válidos
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        base[target != -1], (target[target != -1]).float(),
        pos_weight=torch.tensor(2.0), reduction="mean",
    )
    assert torch.allclose(masked_bce(base, target, 2.0), expected)


def test_masked_bce_all_nodata_is_zero():
    target = torch.full((2, 2), -1, dtype=torch.int8)
    loss = masked_bce(torch.randn(2, 2, requires_grad=True), target, 2.0)
    assert loss.item() == 0.0


def test_build_model_from_configs():
    p = yaml.safe_load((ROOT / "configs/model/p_mamba.yaml").read_text(encoding="utf-8"))
    b = yaml.safe_load((ROOT / "configs/model/b3.yaml").read_text(encoding="utf-8"))
    mp, mb = build_model(p), build_model(b)
    assert isinstance(mp.head, MambaTemporalHead) and isinstance(mb.head, MeanTemporalHead)
    assert isinstance(mp, TemporalForestModel)


def test_model_forward_casts_fp16_batch():
    cfg = {"head": "mean", "d": 8, "decoder": {"hidden": 4, "n_layers": 3}}
    model = build_model(cfg).eval()
    T, Y = 4, 2
    batch = {
        "tokens": torch.randn(1, T, 196, 768).half(),
        "token_valid": torch.ones(1, T, 196, dtype=torch.bool),
        "token_doy": torch.full((1, T, 196), 100, dtype=torch.int16),
        "year_idx": torch.tensor([[0, 0, 1, 1]]),
        "annual": torch.randn(1, Y, N_FEAT, 224, 224).half(),
    }
    out = model(batch)
    assert out.shape == (1, Y, 224, 224) and out.dtype == torch.float32
