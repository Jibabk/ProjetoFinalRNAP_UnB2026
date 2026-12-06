"""Variantes de data (A1) e de máscara (A3) da cabeça P, com tensores sintéticos."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from terrafm_temporal.data.annual import N_FEAT
from terrafm_temporal.models.model import build_model, nominal_doy
from terrafm_temporal.utils import load_config

T, N, Y = 6, 4, 2


def _cfg(**extra) -> dict:
    return {**load_config("configs/model/p_mamba.yaml"), **extra}


def _day(s: str) -> int:
    return int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int))


def _batch(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    dates = [_day(d) for d in ("2019-03-01", "2020-03-01", "2020-12-31", "2021-01-01", "2021-06-10", "2021-09-01")]
    valid = torch.ones(1, T, N, dtype=torch.bool)
    valid[0, 1, 0] = False
    valid[0, 4, :] = False
    doy = torch.randint(1, 366, (1, T, N), generator=g).to(torch.int16)
    doy[~valid] = -1
    return {
        "tokens": torch.randn(1, T, N, 768, generator=g),
        "token_valid": valid,
        "token_doy": doy,
        "date": torch.tensor([dates], dtype=torch.int32),
        "year_idx": torch.tensor([[0, 1, 1, 2, 2, 2]]),
        "annual": torch.randn(1, Y, N_FEAT, 2, 2, generator=g).to(torch.float16),
    }


class _Identity(torch.nn.Module):
    def forward(self, maps, feat):
        return maps


def _model(**extra):
    torch.manual_seed(7)
    m = build_model(_cfg(**extra)).eval()
    m.decoder = _Identity()  # N = 4 não forma a grade 14x14 do decodificador
    return m


def _record_doy(model):
    seen = {}
    real = model.head.__class__._encode

    def spy(self, tokens, valid, doy, year_idx):
        seen["valid"], seen["doy"] = valid.clone(), doy.clone()
        return real(self, tokens, valid, doy, year_idx)

    model.head.__class__._encode = spy
    return seen, lambda: setattr(model.head.__class__, "_encode", real)


def test_defaults_equal_explicit_real_drop():
    b = _batch()
    with torch.no_grad():
        a = _model()(b)
        c = _model(date_mode="real", mask_mode="drop")(b)
    assert torch.equal(a, c)


def test_unknown_modes_rejected():
    with pytest.raises(ValueError):
        build_model(_cfg(date_mode="bogus"))
    with pytest.raises(ValueError):
        build_model(_cfg(mask_mode="bogus"))


def test_modes_rejected_for_other_heads():
    for head, extra in (("mean", {}), ("ltae", {"n_head": 4, "d_k": 16, "dropout": 0.1})):
        cfg = _cfg(head=head, **extra)
        build_model({**cfg, "date_mode": "real", "mask_mode": "drop"})  # padrões passam
        with pytest.raises(ValueError):
            build_model({**cfg, "date_mode": "nominal"})
        with pytest.raises(ValueError):
            build_model({**cfg, "mask_mode": "keep"})


def test_nominal_doy_from_date():
    d = torch.tensor([[_day("2020-12-31"), _day("2021-01-01"), _day("2020-03-01"), _day("2021-03-01")]])
    assert nominal_doy(d).tolist() == [[366, 1, 61, 60]]  # 2020 é bissexto


def test_nominal_mode_feeds_nominal_doy_to_all_tokens():
    m = _model(date_mode="nominal")
    seen, undo = _record_doy(m)
    b = _batch()
    try:
        with torch.no_grad():
            m(b)
    finally:
        undo()
    want = nominal_doy(b["date"])[:, :, None].expand(1, T, N)
    assert torch.equal(seen["doy"].long(), want.long())
    assert torch.equal(seen["valid"], b["token_valid"])  # máscara não muda


def test_none_mode_ignores_doy_and_year():
    m = _model(date_mode="none")
    assert m.head.date_encoding is False
    b = _batch()
    b2 = {**b, "token_doy": torch.full_like(b["token_doy"], 77), "year_idx": torch.tensor([[0, 0, 1, 1, 1, 1]])}
    b3 = {**b, "token_doy": b["token_doy"].clone()}
    b3["token_doy"][b3["token_valid"]] = 200
    # sem codificação, só o ano usado como máscara do pooling altera a saída: doy não pode
    with torch.no_grad():
        assert torch.equal(m(b), m(b3))
        assert torch.isfinite(m(b2)).all()


def test_none_mode_ignores_date_weights():
    """Controle negativo: sem data, perturbar year_emb e doy_proj não muda os logits; com `real`, muda."""
    b = _batch()
    for mode, changes in (("none", False), ("real", True)):
        m = _model(date_mode=mode)
        with torch.no_grad():
            before = m(b)
            m.head.year_emb.weight.add_(1.0)
            m.head.doy_proj.weight.add_(1.0)
            after = m(b)
        assert torch.equal(before, after) is (not changes), mode


def test_none_mode_keeps_state_dict_keys():
    k_real = set(build_model(_cfg()).state_dict())
    assert set(build_model(_cfg(date_mode="none")).state_dict()) == k_real
    assert set(build_model(_cfg(date_mode="nominal", mask_mode="keep")).state_dict()) == k_real


def test_keep_mode_uses_all_steps():
    m = _model(mask_mode="keep")
    seen, undo = _record_doy(m)
    b = _batch()
    try:
        with torch.no_grad():
            m(b)
    finally:
        undo()
    assert seen["valid"].all() and seen["valid"].shape == (1, T, N)


def test_keep_mode_fills_missing_doy():
    m = _model(mask_mode="keep")
    seen, undo = _record_doy(m)
    b = _batch()
    try:
        with torch.no_grad():
            m(b)
    finally:
        undo()
    nom = nominal_doy(b["date"])[:, :, None].expand(1, T, N).long()
    real = b["token_doy"].long()
    missing = real == -1
    assert missing.any()
    got = seen["doy"].long()
    assert torch.equal(got[missing], nom[missing])
    assert torch.equal(got[~missing], real[~missing])
    assert (got >= 1).all()
