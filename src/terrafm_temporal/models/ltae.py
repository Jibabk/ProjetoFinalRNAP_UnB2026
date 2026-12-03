"""Cabeça temporal L-TAE com janela anual (ablação A2, PLANO §4.6).

Baseada no L-TAE original (github.com/VSainteuf/lightweight-temporal-attention-pytorch,
`models/ltae.py`, commit d8f99bd5, licença MIT; Garnot e Landrieu, 2020): consulta mestra
`Q[n_head, d_k]`, chaves `Linear(d, n_head*d_k)`, valores = a própria entrada dividida em
`n_head` grupos de `d/n_head` canais, softmax de `q.k/sqrt(d_k)` no tempo e saída por
concatenação das cabeças -> MLP (Linear + BatchNorm1d + ReLU) -> dropout -> LayerNorm.
Código escrito do zero; nada foi copiado do PANGAEA nem de outros repositórios GPL.

Mudanças em relação ao original (Interpretações aprovadas da F4, leitura (a) de P4):
- máscara: o softmax só vê passos válidos (o original não tem máscara de padding);
- entrada: `LayerNorm(d_in)` -> `Linear(d_in, d)`, sem a `LayerNorm((d_model, len_max_seq))`
  do original, que exige comprimento fixo;
- janela anual: um softmax por ano, restrito aos passos válidos daquele ano; ano sem passo
  válido recebe `empty_year`;
- data: a mesma codificação de P (`Linear(2, d)` sobre sen/cos do dia do ano mais
  `Embedding(max_years, d)` do ano), somada à entrada projetada, de modo que a A2 isole o
  codificador temporal.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from terrafm_temporal.models.temporal_mamba import add_date_encoding


class LTAETemporalHead(nn.Module):
    """L-TAE por token, com um embedding por ano."""

    def __init__(
        self,
        d_in: int = 768,
        d: int = 128,
        n_head: int = 16,
        d_k: int = 8,
        dropout: float = 0.2,
        attn_dropout: float = 0.1,
        max_years: int = 9,
    ) -> None:
        super().__init__()
        if d % n_head != 0:
            raise ValueError(f"d={d} must be divisible by n_head={n_head}")
        self.d, self.n_head, self.d_k = d, n_head, d_k
        self.in_norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, d)
        # mesmos nomes de P, para a codificação de data ser a mesma função
        self.doy_proj = nn.Linear(2, d)
        self.year_emb = nn.Embedding(max_years, d)
        self.query = nn.Parameter(torch.zeros(n_head, d_k))
        nn.init.normal_(self.query, mean=0.0, std=math.sqrt(2.0 / d_k))
        self.key = nn.Linear(d, n_head * d_k)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)
        self.empty_year = nn.Parameter(torch.zeros(d))

    def embed(self, tokens: Tensor, doy: Tensor, year_idx: Tensor) -> Tensor:
        """tokens [B,T,N,d_in] -> entrada projetada com a data somada [B,T,N,d]."""
        x = self.proj(self.in_norm(tokens.to(self.proj.weight.dtype)))
        return add_date_encoding(x, doy, year_idx, self.doy_proj, self.year_emb)

    def _attention(
        self, x: Tensor, valid: Tensor, year_idx: Tensor, n_years: int
    ) -> tuple[Tensor, Tensor]:
        """x [B,T,N,d] -> (x por token [B*N,T,d], pesos [B*N,n_head,n_years,T]).

        Os escores são calculados uma vez; a máscara [B*N,Y,T] (válido e ano = y) entra por
        broadcast. Ano sem passo válido fica com peso 0 em todas as cabeças.
        """
        b, t, n, _ = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * n, t, self.d)
        v = valid.permute(0, 2, 1).reshape(b * n, t)
        yr = year_idx[:, None, :].expand(b, n, t).reshape(b * n, t)

        k = self.key(x).view(b * n, t, self.n_head, self.d_k)
        scores = (k * self.query).sum(-1).transpose(1, 2) / math.sqrt(self.d_k)  # [BN,H,T]
        years = torch.arange(n_years, device=x.device)
        mask = v[:, None, :] & (yr[:, None, :] == years[None, :, None])  # [BN,Y,T]
        has = mask.any(dim=-1)  # [BN,Y]
        z = scores[:, :, None, :].masked_fill(~mask[:, None, :, :], float("-inf"))
        # ano vazio: linha toda -inf daria NaN; troca por zeros e zera o peso depois
        z = torch.where(has[:, None, :, None], z, torch.zeros_like(z))
        w = torch.softmax(z, dim=-1) * has[:, None, :, None].to(z.dtype)
        return x, w

    def year_attention(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor, n_years: int
    ) -> Tensor:
        """Pesos de atenção [B*N,n_head,n_years,T] (sem dropout), na ordem temporal."""
        _, w = self._attention(self.embed(tokens, doy, year_idx), valid, year_idx, n_years)
        return w

    def forward(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor, n_years: int
    ) -> Tensor:
        """tokens [B,T,N,d_in], valid [B,T,N], doy [B,T,N], year_idx [B,T] -> [B,n_years,N,d]."""
        b, t, n, _ = tokens.shape
        x, w = self._attention(self.embed(tokens, doy, year_idx), valid, year_idx, n_years)
        w = self.attn_drop(w)
        dv = self.d // self.n_head
        v = x.view(b * n, t, self.n_head, dv)
        out = torch.einsum("nhyt,nthv->nyhv", w, v).reshape(b * n, n_years, self.d)
        # os anos vazios vêm da máscara, e não dos pesos (o dropout de atenção pode zerá-los)
        has = self._has_valid(valid, year_idx, n_years)
        flat = out.reshape(-1, self.d)
        sel = has.reshape(-1)
        res = self.empty_year.expand_as(flat).clone()
        if sel.any():
            # a BatchNorm só vê linhas de anos com passo válido, não os vetores nulos dos vazios
            res[sel] = self.norm(self.drop(self.mlp(flat[sel])))
        return res.view(b, n, n_years, self.d).permute(0, 2, 1, 3)

    @staticmethod
    def _has_valid(valid: Tensor, year_idx: Tensor, n_years: int) -> Tensor:
        """[B*N,Y]: o token tem passo válido no ano y."""
        b, t, n = valid.shape
        v = valid.permute(0, 2, 1).reshape(b * n, t)
        yr = year_idx[:, None, :].expand(b, n, t).reshape(b * n, t)
        years = torch.arange(n_years, device=valid.device)
        return (v[:, None, :] & (yr[:, None, :] == years[None, :, None])).any(dim=-1)
