"""
EMLMasterFormula — parameterised full binary EML tree (master formula).

At depth n: 5·2^n − 6 trainable parameters.
Every internal node computes eml(left_input, right_input).
Each input slot is a softmax-gated mixture:
  leaf-parent:  w₀·1 + w₁·x          (2 logits)
  other:        w₀·1 + w₁·x + w₂·f   (3 logits, f = child subtree output)
All forward computation runs in complex128.
"""
from __future__ import annotations
import torch
import torch.nn as nn

_EXP_CLAMP: float = 80.0


def _safe_eml(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """eml(x,y) in complex128 with exp-overflow guard on Re(x)."""
    x_safe = torch.complex(torch.clamp(x.real, -_EXP_CLAMP, _EXP_CLAMP), x.imag)
    return torch.exp(x_safe) - torch.log(y)


class EMLMasterFormula(nn.Module):
    """Full binary EML tree with softmax-gated input mixing.

    depth=1 →  4 params  (single EML node)
    depth=2 → 14 params
    depth=3 → 34 params  (needed for ln(x))
    """

    def __init__(self, depth: int) -> None:
        if depth < 1:
            raise ValueError(f"depth must be ≥ 1, got {depth}")
        super().__init__()
        self.depth = depth
        params: dict[str, nn.Parameter] = {}
        for level in range(depth):
            n_nodes = 2 ** level
            is_leaf_parent = (level == depth - 1)
            n_logits = 2 if is_leaf_parent else 3
            for pos in range(n_nodes):
                key = f"l{level}p{pos}"
                params[f"{key}L"] = nn.Parameter(torch.zeros(n_logits, dtype=torch.float64))
                params[f"{key}R"] = nn.Parameter(torch.zeros(n_logits, dtype=torch.float64))
        self.params = nn.ParameterDict(params)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.params.values())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._eval(0, 0, x)

    def _eval(self, level: int, pos: int, x: torch.Tensor) -> torch.Tensor:
        key = f"l{level}p{pos}"
        is_leaf_parent = (level == self.depth - 1)
        if is_leaf_parent:
            lv = self._mix2(self.params[f"{key}L"], x)
            rv = self._mix2(self.params[f"{key}R"], x)
        else:
            lc = self._eval(level + 1, 2 * pos,     x)
            rc = self._eval(level + 1, 2 * pos + 1, x)
            lv = self._mix3(self.params[f"{key}L"], x, lc)
            rv = self._mix3(self.params[f"{key}R"], x, rc)
        return _safe_eml(lv, rv)

    @staticmethod
    def _mix2(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(logits, dim=0)
        return w[0] * torch.ones_like(x) + w[1] * x

    @staticmethod
    def _mix3(logits: torch.Tensor, x: torch.Tensor,
              child: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(logits, dim=0)
        return w[0] * torch.ones_like(x) + w[1] * x + w[2] * child
