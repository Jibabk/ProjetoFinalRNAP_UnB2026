"""Baselines das cabeças temporais (§4.4 do PLANO).

B3: média anual dos tokens válidos (768) de cada ano -> `Linear(768, d)` -> mesmo decodificador
de P. Ano sem token válido recebe o embedding aprendido `empty_year`.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class MeanTemporalHead(nn.Module):
    """B3: média dos tokens válidos por ano, projetada para d."""

    def __init__(self, d_in: int = 768, d: int = 128, max_years: int = 9) -> None:
        super().__init__()
        self.max_years = max_years
        self.proj = nn.Linear(d_in, d)
        self.empty_year = nn.Parameter(torch.zeros(d))

    def forward(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor, n_years: int
    ) -> Tensor:
        """tokens [B,T,N,d_in], valid [B,T,N], year_idx [B,T] -> [B,n_years,N,d].

        `doy` não é usado; fica na assinatura para B3 e P serem intercambiáveis.
        """
        dtype = self.proj.weight.dtype
        x = tokens.to(dtype)
        x = torch.where(valid[..., None], x, torch.zeros_like(x))
        years = torch.arange(n_years, device=tokens.device)
        in_year = (year_idx[..., None] == years).to(dtype)  # [B,T,Y]
        wgt = in_year[:, :, :, None] * valid[:, :, None, :].to(dtype)  # [B,T,Y,N]
        total = torch.einsum("btyn,btnc->bync", wgt, x)
        count = wgt.sum(dim=1)[..., None]  # [B,Y,N,1]
        out = self.proj(total / count.clamp_min(1))
        return torch.where(count == 0, self.empty_year.expand_as(out), out)


class TempCNN(nn.Module):
    """B2: TempCNN de Pelletier et al. (2019), reimplementada a partir da descrição do artigo.

    3 x (Conv1d(hidden, kernel, padding=kernel//2) + BatchNorm1d + ReLU + Dropout) -> Flatten
    -> Linear(hidden*n_steps, fc) + BatchNorm1d + ReLU + Dropout -> Linear(fc, 1).
    """

    def __init__(self, n_ch: int = 14, n_steps: int = 23, hidden: int = 64, kernel: int = 5,
                 fc: int = 256, dropout: float = 0.5) -> None:
        super().__init__()
        blocks, c_in = [], n_ch
        for _ in range(3):
            blocks += [nn.Conv1d(c_in, hidden, kernel, padding=kernel // 2), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            c_in = hidden
        self.conv = nn.Sequential(*blocks)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(hidden * n_steps, fc), nn.BatchNorm1d(fc),
                                nn.ReLU(), nn.Dropout(dropout), nn.Linear(fc, 1))

    def forward(self, x: Tensor) -> Tensor:
        """x [M,n_steps,n_ch] -> logits [M]."""
        return self.fc(self.conv(x.transpose(1, 2))).squeeze(-1)
