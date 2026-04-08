# EML Symbolic Regression Prototype

> "All elementary functions from a single operator"
> Odrzywołek (2026) — arXiv:2603.21852

A single binary operator **eml(x, y) = exp(x) − ln(y)**, together with the
constant 1, generates every standard elementary function via the grammar

    S → 1 | eml(S, S)

This prototype implements gradient-based symbolic regression over EML trees
(the "master formula"), reproducing the exact recovery experiments from §4.3.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install torch numpy
.venv/bin/python demo.py
```

## Structure

| Path | Purpose |
|---|---|
| `eml/core.py` | Scalar operator + closed-form constructions |
| `eml/formula.py` | `EMLMasterFormula` — parameterised binary tree |
| `eml/train.py` | Adam + entropy hardening + weight snapping |
| `demo.py` | Verification, gradient SR, manual wiring |

## Key results

- **exp(x)** recovered exactly (depth 1, 4 params) in every random restart.
- **ln(x)** recovered exactly (depth 3, 34 params) in 9/10 perturbed restarts;
  post-snap MSE ≈ 1.5 × 10⁻³² (machine epsilon squared for complex128).
- Manual wiring of `eml(1, eml(eml(1,x), 1))` confirms exact symbolic identity.
