"""Testes das cabeças temporais P (Mamba) e B3 (média anual), em CPU."""
import torch
from torch import nn

from terrafm_temporal.models.baselines import MeanTemporalHead
from terrafm_temporal.models.temporal_mamba import MambaTemporalHead

D_IN, D, N, T = 16, 8, 4, 6
N_YEARS = 2


def _inputs(seed: int = 0):
    """Dois anos com 3 datas cada; o token 0 tem todos os passos válidos."""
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


def _mamba_head(seed: int = 0) -> MambaTemporalHead:
    torch.manual_seed(seed)
    head = MambaTemporalHead(d_in=D_IN, d=D, d_state=4, n_heads=3, kernel=5, max_years=9)
    # pesos aleatórios no pooling: na inicialização (peso 0, viés 1) ele é uniforme
    nn.init.normal_(head.gate.weight)
    nn.init.normal_(head.gate.bias)
    return head.eval()


def test_mamba_head_output_shape():
    head = _mamba_head()
    out = head(*_inputs(), n_years=N_YEARS)
    assert out.shape == (1, N_YEARS, N, D)
    assert torch.isfinite(out).all()


def test_mamba_head_has_no_D_parameter():
    head = _mamba_head()
    names = [n for n, _ in head.named_parameters()]
    assert not any(n == "D" or n.endswith(".D") for n in names)
    buffers = dict(head.named_buffers())
    d_buf = [v for k, v in buffers.items() if k.endswith(".D")]
    assert len(d_buf) == 1 and torch.all(d_buf[0] == 0)


def test_mamba_gate_init_is_uniform():
    head = MambaTemporalHead(d_in=D_IN, d=D, d_state=4, n_heads=3, kernel=5)
    assert torch.all(head.gate.weight == 0) and torch.all(head.gate.bias == 1)


def test_mamba_head_ignores_invalid_steps():
    head = _mamba_head()
    tokens, valid, doy, year_idx = _inputs()
    ref = head(tokens, valid, doy, year_idx, n_years=N_YEARS)

    # (a) conteúdo dos passos inválidos não importa
    tok_a = tokens.clone()
    tok_a[~valid] = torch.randn(int((~valid).sum()), D_IN) * 100
    out_a = head(tok_a, valid, doy, year_idx, n_years=N_YEARS)
    assert torch.allclose(out_a, ref, atol=1e-6)

    # (b) inserir passos inválidos entre os válidos (um em cada ano)
    g = torch.Generator().manual_seed(1)
    pos = [1, 5]  # depois do 1º passo de 2017 e do 2º de 2018 (índices na série nova)
    order = [0, None, 1, 2, 3, None, 4, 5]
    yr_new = [0, 0, 0, 0, 1, 1, 1, 1]
    t2 = len(order)
    tok_b = torch.randn(1, t2, N, D_IN, generator=g)
    val_b = torch.zeros(1, t2, N, dtype=torch.bool)
    doy_b = torch.full((1, t2, N), -1, dtype=torch.int16)
    for new, old in enumerate(order):
        if old is not None:
            tok_b[0, new] = tokens[0, old]
            val_b[0, new] = valid[0, old]
            doy_b[0, new] = doy[0, old]
    assert all(order[p] is None for p in pos)
    yi_b = torch.tensor([yr_new], dtype=torch.int64)
    out_b = head(tok_b, val_b, doy_b, yi_b, n_years=N_YEARS)
    assert torch.allclose(out_b, ref, atol=1e-6)


def test_pooling_respects_year_windows():
    head = _mamba_head()
    tokens, valid, doy, year_idx = _inputs()
    w = head.year_weights(tokens, valid, doy, year_idx, n_years=N_YEARS)
    assert w.shape == (1 * N, T)
    v = valid[0].T  # [N, T]
    yr = year_idx[0]  # [T]
    assert torch.all(w[~v] == 0)
    for y in range(N_YEARS):
        in_year = yr == y
        s = (w * in_year).sum(dim=1)
        has = (v & in_year).any(dim=1)
        assert torch.allclose(s[has], torch.ones(int(has.sum())), atol=1e-6)
    # pesos não triviais (não uniformes) em pelo menos um ano
    assert not torch.allclose(w[0, :3], torch.full((3,), 1 / 3), atol=1e-3)


def test_mamba_head_empty_year_uses_parameter():
    head = _mamba_head()
    tokens, valid, doy, year_idx = _inputs()
    valid = valid.clone()
    valid[0, 3:, 2] = False  # token 2 sem passo válido em 2018
    doy = doy.clone()
    doy[~valid] = -1
    out = head(tokens, valid, doy, year_idx, n_years=N_YEARS)
    assert torch.equal(out[0, 1, 2], head.empty_year.detach())
    assert not torch.equal(out[0, 0, 2], head.empty_year.detach())


def test_mean_head_matches_manual_mean():
    torch.manual_seed(0)
    head = MeanTemporalHead(d_in=D_IN, d=D, max_years=9)
    tokens, valid, doy, year_idx = _inputs()
    out = head(tokens, valid, doy, year_idx, n_years=N_YEARS)
    assert out.shape == (1, N_YEARS, N, D)
    for y in range(N_YEARS):
        for n in range(N):
            steps = [t for t in range(T) if year_idx[0, t] == y and valid[0, t, n]]
            mean = tokens[0, steps, n].mean(dim=0)
            assert torch.allclose(out[0, y, n], head.proj(mean), atol=1e-6)


def test_mean_head_empty_year_uses_parameter():
    head = MeanTemporalHead(d_in=D_IN, d=D, max_years=9)
    tokens, valid, doy, year_idx = _inputs()
    valid = valid.clone()
    valid[0, :3, 1] = False
    out = head(tokens, valid, doy, year_idx, n_years=N_YEARS)
    assert torch.equal(out[0, 0, 1], head.empty_year.detach())


def test_mean_head_year_windows():
    head = MeanTemporalHead(d_in=D_IN, d=D, max_years=9)
    tokens, valid, doy, year_idx = _inputs()
    ref = head(tokens, valid, doy, year_idx, n_years=N_YEARS)
    tok = tokens.clone()
    tok[0, 4] += 50.0  # passo de 2018
    out = head(tok, valid, doy, year_idx, n_years=N_YEARS)
    assert torch.equal(out[:, 0], ref[:, 0])
    assert not torch.allclose(out[:, 1], ref[:, 1])


def test_heads_backward_runs():
    tokens, valid, doy, year_idx = _inputs()
    valid = valid.clone()
    valid[0, 3:, 2] = False  # ano vazio exercita o ramo de empty_year
    doy = doy.clone()
    doy[~valid] = -1
    tokens = tokens.half()  # os tokens reais vêm em fp16
    for head in (_mamba_head().train(), MeanTemporalHead(d_in=D_IN, d=D)):
        out = head(tokens, valid, doy, year_idx, n_years=N_YEARS)
        out.sum().backward()
        grads = [p.grad for p in head.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)


def _two_year_inputs(seed: int = 3):
    """Dois anos com 5 datas cada; o token 1 tem passos inválidos (cada ano segue com >= 4 válidos)."""
    t, n = 10, 2
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(1, t, n, D_IN, generator=g)
    valid = torch.ones(1, t, n, dtype=torch.bool)
    valid[0, 2, 1] = False  # 2017
    valid[0, 7, 1] = False  # 2018
    doy = torch.tensor([10, 60, 120, 200, 300, 15, 70, 130, 210, 310], dtype=torch.int16)
    doy = doy.view(1, t, 1).expand(1, t, n).clone()
    doy[~valid] = -1
    year_idx = torch.tensor([[0] * 5 + [1] * 5], dtype=torch.int64)
    return tokens, valid, doy, year_idx


def test_mamba_head_cross_year_reach_is_bounded():
    """Alcance entre anos da convolução de entrada (R7).

    A convolução (kernel 5, "same", não causal) é aplicada depois da compactação; por isso os
    primeiros `kernel // 2` passos válidos do ano seguinte podem alcançar o ano anterior. Este
    teste limita esse alcance: alterar os passos válidos de 2018 além dos primeiros
    `kernel // 2` não muda o embedding de 2017; alterar o primeiro passo válido de 2018 muda
    (documenta o comportamento aceito).
    """
    head = _mamba_head()
    tokens, valid, doy, year_idx = _two_year_inputs()
    ref = head(tokens, valid, doy, year_idx, n_years=2)
    half = head.kernel // 2

    in_2018 = (year_idx[0] == 1)[None, :, None] & valid  # [1,T,N]
    rank = in_2018.long().cumsum(dim=1)  # posição entre os válidos de 2018, por token
    beyond = in_2018 & (rank > half)
    first = in_2018 & (rank == 1)
    assert beyond.sum(dim=1).min() >= 2 and in_2018.sum(dim=1).min() >= 4

    tok_far = tokens.clone()
    tok_far[beyond] = torch.randn(int(beyond.sum()), D_IN) * 10
    out_far = head(tok_far, valid, doy, year_idx, n_years=2)
    assert torch.allclose(out_far[:, 0], ref[:, 0], atol=1e-6)
    assert not torch.allclose(out_far[:, 1], ref[:, 1], atol=1e-3)

    tok_near = tokens.clone()
    tok_near[first] += 10.0
    out_near = head(tok_near, valid, doy, year_idx, n_years=2)
    assert not torch.allclose(out_near[:, 0], ref[:, 0], atol=1e-6)


def test_heads_batch_independent():
    """A saída do item 0 não depende do item 1 (cobre a ordem do reshape (b, n))."""
    t0, v0, d0, y0 = _inputs(seed=0)
    t1, v1, d1, y1 = _inputs(seed=7)
    v1 = v1.clone()
    v1[0, 2, 0] = False
    d1 = d1.clone()
    d1[~v1] = -1
    tokens = torch.cat([t0, t1])
    valid = torch.cat([v0, v1])
    doy = torch.cat([d0, d1])
    year_idx = torch.cat([y0, y1])
    for head in (_mamba_head(), MeanTemporalHead(d_in=D_IN, d=D, max_years=9).eval()):
        both = head(tokens, valid, doy, year_idx, n_years=N_YEARS)
        alone = head(t0, v0, d0, y0, n_years=N_YEARS)
        assert both.shape == (2, N_YEARS, N, D)
        assert torch.allclose(both[0:1], alone, atol=1e-6)
        assert not torch.allclose(both[1:2], alone, atol=1e-3)
