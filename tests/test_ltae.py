"""Testes da cabeça P-LTAE (ablação A2), em CPU."""
import math

import torch
from torch import nn

from terrafm_temporal.models.ltae import LTAETemporalHead
from terrafm_temporal.models.model import build_model
from terrafm_temporal.utils import load_config

D_IN, D, N, T = 16, 16, 4, 6
N_HEAD, D_K = 4, 4
N_YEARS = 2


def _inputs(seed: int = 0):
    """Dois anos com 3 datas cada; alguns passos inválidos."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(1, T, N, D_IN, generator=g)
    valid = torch.ones(1, T, N, dtype=torch.bool)
    valid[0, 1, 1] = False
    valid[0, 4, 2] = False
    valid[0, 0, 3] = False
    valid[0, 5, 3] = False
    doy = torch.tensor([10, 100, 200, 15, 120, 300], dtype=torch.int16)
    doy = doy.view(1, T, 1).expand(1, T, N).clone()
    doy[~valid] = -1
    year_idx = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64)
    return tokens, valid, doy, year_idx


def _head(seed: int = 0) -> LTAETemporalHead:
    torch.manual_seed(seed)
    head = LTAETemporalHead(d_in=D_IN, d=D, n_head=N_HEAD, d_k=D_K, max_years=9)
    return head.eval()


def test_ltae_output_shape():
    out = _head()(*_inputs(), n_years=N_YEARS)
    assert out.shape == (1, N_YEARS, N, D)
    assert torch.isfinite(out).all()


def test_ltae_ignores_invalid_and_other_years():
    head = _head()
    tokens, valid, doy, year_idx = _inputs()
    w = head.year_attention(tokens, valid, doy, year_idx, N_YEARS)
    assert w.shape == (N, N_HEAD, N_YEARS, T)
    v = valid[0].T  # [N,T]
    yr = year_idx[0]  # [T]
    for n in range(N):
        for y in range(N_YEARS):
            in_year = (yr == y) & v[n]
            wy = w[n, :, y, :]  # [H,T]
            assert torch.all(wy[:, ~in_year] == 0)
            if in_year.any():
                assert torch.allclose(wy.sum(-1), torch.ones(N_HEAD), atol=1e-6)
            else:
                assert torch.all(wy == 0)
    # mudar tokens de passos inválidos não altera a saída
    ref = head(tokens, valid, doy, year_idx, N_YEARS)
    tokens2 = tokens.clone()
    tokens2[~valid] = torch.randn_like(tokens2[~valid]) * 100
    out2 = head(tokens2, valid, doy, year_idx, N_YEARS)
    assert torch.allclose(ref, out2, atol=1e-6)


def test_ltae_empty_year_uses_parameter():
    head = _head()
    nn.init.normal_(head.empty_year)
    tokens, valid, doy, year_idx = _inputs()
    valid[0, 3:, 2] = False  # token 2: ano 1 sem passo válido
    out = head(tokens, valid, doy, year_idx, N_YEARS)
    assert torch.allclose(out[0, 1, 2], head.empty_year.detach())
    assert not torch.allclose(out[0, 0, 2], head.empty_year.detach())


def test_ltae_values_split_across_heads():
    head = _head()
    head.mlp = nn.Identity()
    head.norm = nn.Identity()
    tokens, valid, doy, year_idx = _inputs()
    x = head.embed(tokens, doy, year_idx)  # [B,T,N,d]
    w = head.year_attention(tokens, valid, doy, year_idx, N_YEARS)  # [N,H,Y,T]
    out = head(tokens, valid, doy, year_idx, N_YEARS)  # [1,Y,N,d]
    dv = D // N_HEAD
    for n in range(N):
        for y in range(N_YEARS):
            for h in range(N_HEAD):
                got = out[0, y, n, h * dv : (h + 1) * dv]
                want = (w[n, h, y][:, None] * x[0, :, n, h * dv : (h + 1) * dv]).sum(0)
                assert torch.allclose(got, want, atol=1e-5)


def test_date_encoding_matches_p_formula():
    # a data entra por Linear(2,d) sobre sen/cos de 2*pi*doy/365 e Embedding do ano
    head = _head()
    tokens, _, doy, year_idx = _inputs()
    x = head.embed(tokens, doy, year_idx)
    base = head.proj(head.in_norm(tokens))
    ang = 2 * math.pi * doy.float() / 365.0
    enc = head.doy_proj(torch.stack([torch.sin(ang), torch.cos(ang)], -1))
    enc = enc + head.year_emb(year_idx)[:, :, None, :]
    assert torch.allclose(x, base + enc, atol=1e-6)


def test_build_model_ltae_config():
    cfg = load_config("configs/model/p_ltae.yaml")
    model = build_model(cfg)
    assert isinstance(model.head, LTAETemporalHead)
    assert model.head.n_head == 16 and model.head.d_k == 8


def test_ltae_backward_runs():
    head = _head().train()
    tokens, valid, doy, year_idx = _inputs()
    valid[0, 3:, 2] = False  # inclui um ano vazio
    tokens.requires_grad_(True)
    out = head(tokens, valid, doy, year_idx, N_YEARS)
    out.sum().backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert torch.isfinite(tokens.grad).all()
