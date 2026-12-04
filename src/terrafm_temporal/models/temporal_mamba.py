"""Cabeça temporal P: Mamba de camada única (adaptado do MambaSL) com pooling por ano.

Referências no MambaSL (github.com/yoom618/MambaSL, commit 3b319dce, MIT), conforme o
§9.5 do PLANO:
- projeção de entrada por `Conv1d(padding="same", padding_mode="replicate", bias=False)`,
  kernel `max(3, ceil(seq_len/50))`: `models/MambaSingleLayer.py` L11-24 e L58-60;
- remoção do termo D (`use_D=0`): `layers/MambaBlock.py` L148-155 e L253-264;
- pooling `gating` (`Linear(d, n_heads)` -> máximo sobre as cabeças -> softmax no tempo,
  peso 0 e viés 1 na inicialização): `models/MambaSingleLayer.py` L97-105 e L152-161.

Adaptações deste projeto (Interpretações aprovadas do plano da F3):
- codificação do dia real: `Linear(2, d)` sobre (sen, cos) de 2*pi*doy/365, somada a
  `Embedding(max_years, d)` do índice do ano (vindo de `date`);
- por token, os passos válidos são compactados no início da série, na ordem temporal; o fim
  é preenchido com zeros e mais `kernel // 2` zeros entram à direita antes da convolução
  (descartados depois), de modo que a borda direita vê sempre zeros, qualquer que seja T;
- o softmax do pooling é mascarado e restrito aos passos válidos de cada ano; o embedding do
  ano é a soma ponderada dos estados ocultos; ano sem passo válido recebe `empty_year`.
"""
from __future__ import annotations

import math

import torch
from mambapy.mamba import Mamba, MambaConfig
from torch import Tensor, nn
from torch.nn import functional as F


def add_date_encoding(
    x: Tensor, doy: Tensor, year_idx: Tensor, doy_proj: nn.Linear, year_emb: nn.Embedding
) -> Tensor:
    """Soma a codificação do dia real a `x` [B,T,N,d]: `doy_proj` sobre (sen, cos) de
    2*pi*doy/365 mais o embedding do ano (`year_idx` [B,T]). Compartilhada por P e P-LTAE."""
    ang = 2 * math.pi * doy.to(x.dtype) / 365.0
    x = x + doy_proj(torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1))
    return x + year_emb(year_idx)[:, :, None, :]


class MambaTemporalHead(nn.Module):
    """Mamba de camada única por token, com saída de um embedding por ano."""

    def __init__(
        self,
        d_in: int = 768,
        d: int = 128,
        d_state: int = 16,
        n_heads: int = 8,
        kernel: int = 5,
        max_years: int = 9,
        date_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.d = d
        # A1 "sem data": False pula `add_date_encoding`; doy_proj e year_emb continuam
        # existindo (sem uso) para o state_dict manter as mesmas chaves.
        self.date_encoding = date_encoding
        self.kernel = kernel
        self.proj = nn.Linear(d_in, d)
        self.doy_proj = nn.Linear(2, d)
        self.year_emb = nn.Embedding(max_years, d)
        self.conv = nn.Conv1d(
            d, d, kernel, padding="same", padding_mode="replicate", bias=False
        )
        self.mamba = Mamba(
            MambaConfig(d_model=d, n_layers=1, d_state=d_state, expand_factor=1, d_conv=4)
        )
        # use_D=0: o mambapy sempre cria D como parâmetro; troca por um buffer de zeros.
        # MambaBlock.ssm lê `self.D.float()`, então o buffer funciona sem outra mudança.
        mixer = self.mamba.layers[0].mixer
        d_inner = mixer.D.numel()
        del mixer.D
        mixer.register_buffer("D", torch.zeros(d_inner))
        self.gate = nn.Linear(d, n_heads)
        nn.init.zeros_(self.gate.weight)
        nn.init.ones_(self.gate.bias)
        self.empty_year = nn.Parameter(torch.zeros(d))

    def _encode(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Devolve estados ocultos compactados [B*N,T,d], válidos, anos e a permutação."""
        b, t, n, _ = tokens.shape
        dtype = self.proj.weight.dtype
        x = self.proj(tokens.to(dtype))  # [B,T,N,d]
        if self.date_encoding:
            x = add_date_encoding(x, doy, year_idx, self.doy_proj, self.year_emb)
        x = x.permute(0, 2, 1, 3).reshape(b * n, t, self.d)
        v = valid.permute(0, 2, 1).reshape(b * n, t)
        yr = year_idx[:, None, :].expand(b, n, t).reshape(b * n, t)

        # compactação: ordenação estável de ~valid põe os válidos no início, em ordem
        perm = torch.sort((~v).to(torch.uint8), dim=1, stable=True).indices
        x = torch.gather(x, 1, perm[..., None].expand(-1, -1, self.d))
        v_c = torch.gather(v, 1, perm)
        yr_c = torch.gather(yr, 1, perm)
        x = torch.where(v_c[..., None], x, torch.zeros_like(x))

        # R5: kernel//2 zeros extras à direita, descartados depois da convolução
        x = F.pad(x.transpose(1, 2), (0, self.kernel // 2))
        x = self.conv(x)[..., :t].transpose(1, 2)
        h = self.mamba(x)  # varredura causal: o preenchimento no fim não afeta os válidos
        return h, v_c, yr_c, perm

    def _pool_weights(self, h: Tensor, v_c: Tensor, yr_c: Tensor, n_years: int) -> Tensor:
        """Pesos do pooling [B*N,n_years,T] na ordem compactada (0 fora do ano/inválido)."""
        logit = self.gate(h).amax(dim=-1)  # [B*N,T]
        years = torch.arange(n_years, device=h.device)
        mask = v_c[:, None, :] & (yr_c[:, None, :] == years[None, :, None])
        z = logit[:, None, :].masked_fill(~mask, float("-inf"))
        m = z.amax(dim=-1, keepdim=True).detach()
        m = torch.where(torch.isinf(m), torch.zeros_like(m), m)  # ano vazio: evita -inf - -inf
        e = torch.exp(z - m)
        return e / e.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(e.dtype).tiny)

    def year_weights(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor, n_years: int
    ) -> Tensor:
        """Pesos do pooling [B*N,T] na ordem temporal original (cada passo tem um só ano)."""
        h, v_c, yr_c, perm = self._encode(tokens, valid, doy, year_idx)
        w = self._pool_weights(h, v_c, yr_c, n_years).sum(dim=1)  # [B*N,T] compactado
        return torch.zeros_like(w).scatter(1, perm, w)

    def forward(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor, n_years: int
    ) -> Tensor:
        """tokens [B,T,N,d_in], valid [B,T,N], doy [B,T,N], year_idx [B,T] -> [B,n_years,N,d]."""
        b, _, n, _ = tokens.shape
        h, v_c, yr_c, _ = self._encode(tokens, valid, doy, year_idx)
        w = self._pool_weights(h, v_c, yr_c, n_years)
        emb = torch.einsum("byt,btd->byd", w, h)
        empty = (w.sum(dim=-1) == 0)[..., None]
        emb = torch.where(empty, self.empty_year.expand_as(emb), emb)
        return emb.reshape(b, n, n_years, self.d).permute(0, 2, 1, 3)
