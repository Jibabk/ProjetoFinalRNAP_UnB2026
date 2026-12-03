"""Decodificador a 10 m (§4.4 do PLANO).

Reamostra o mapa de embeddings 14x14 por bilinear até 224x224, concatena os 14 atributos
anuais e aplica 3 x (Conv3x3 + BatchNorm + ReLU) e uma Conv1x1 de 1 logit. O mesmo
decodificador processa todos os anos (os anos entram na dimensão de lote).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class Decoder(nn.Module):
    def __init__(
        self,
        d: int = 128,
        n_feat: int = 14,
        hidden: int = 64,
        n_layers: int = 3,
        grid: int = 14,
        size: int = 224,
    ) -> None:
        super().__init__()
        self.grid, self.size = grid, size
        layers: list[nn.Module] = []
        c_in = d + n_feat
        for _ in range(n_layers):
            layers += [nn.Conv2d(c_in, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU()]
            c_in = hidden
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(hidden, 1, 1)

    def upsample(self, maps: Tensor) -> Tensor:
        """maps [B,Y,N,d] (N = grid²; token k na linha k//grid, coluna k%grid) -> [B*Y,d,S,S]."""
        b, y, n, d = maps.shape
        x = maps.reshape(b * y, self.grid, self.grid, d).permute(0, 3, 1, 2)
        return F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)

    def forward(self, maps: Tensor, feat: Tensor) -> Tensor:
        """maps [B,Y,N,d], feat [B,Y,F,S,S] -> logits [B,Y,S,S]."""
        b, y = maps.shape[:2]
        x = torch.cat([self.upsample(maps), feat.flatten(0, 1)], dim=1)
        logits = self.out(self.body(x))
        return logits.reshape(b, y, self.size, self.size)
