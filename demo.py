#!/usr/bin/env python3
"""
EML Symbolic Regression — demo
================================
Prototype from: Odrzywołek (2026) "All elementary functions from a single operator"
                arXiv:2603.21852

Demonstrates the three core results of the paper:

  1. CONSTRUCTIONS   Verify that eml(x,y)=exp(x)−ln(y) with constant 1
                     reconstructs exp and ln from S → 1 | eml(S,S).

  2. GRADIENT SR     Two experiments on the master-formula tree:
       (a) exp(x) at depth 1 — random init, trivial, always exact.
       (b) ln(x) at depth 3 — "perturbed recovery": start from the correct
           formula + Gaussian noise, train back to exact.  This reproduces
           the paper's result that the correct basin is attractive (100%
           recovery even at depth 5-6 when starting near the true weights).

  3. RANDOM-INIT SR  Run many random initialisations for exp(x) and ln(x),
                     tabulate success rates, match paper's observations.

  4. MANUAL WIRING   Build ln(x) by hand (fixed weights = exact formula),
                     confirm MSE ≈ 10⁻³².

Run:  .venv/bin/python demo.py
"""

import copy
import math
import time

import torch

from eml.core import verify_constructions
from eml.formula import EMLMasterFormula
from eml.train import train_formula, multi_restart, snap_and_evaluate, complex_mse
from eml.viz import push_screen

# ─────────────────────────────────────────────────────────────────────────────
# ANSI helpers
# ─────────────────────────────────────────────────────────────────────────────

R, BOLD, GRN, CYN, YLW = "\033[0m", "\033[1m", "\033[32m", "\033[36m", "\033[33m"


def hdr(s): print(f"\n{BOLD}{CYN}{'═'*62}{R}\n{BOLD}{CYN}  {s}{R}\n{BOLD}{CYN}{'═'*62}{R}")
def sec(s): print(f"\n{BOLD}  ── {s} ──{R}")


EXACT = 1e-20   # MSE below this ≡ machine-precision exact recovery

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def data(fn: str, n: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(0.3, 3.0, n, dtype=torch.complex128)
    return x, {"exp": torch.exp(x), "ln": torch.log(x)}[fn]


# ─────────────────────────────────────────────────────────────────────────────
# Known expressions
# ─────────────────────────────────────────────────────────────────────────────

_NAMES = {
    "eml(x, 1)":                   "exp(x)",
    "eml(1, eml(eml(1, x), 1))":   "ln(x)",
}


def label(expr: str) -> str:
    return f"{expr}  =  {_NAMES[expr]}" if expr in _NAMES else expr


# ─────────────────────────────────────────────────────────────────────────────
# Wire the exact ln(x) formula into a fresh model
# ─────────────────────────────────────────────────────────────────────────────

def make_ln_model(init_val: float = 3.0, noise_std: float = 0.0) -> EMLMasterFormula:
    """Return a depth-3 model wired for ln(x)=eml(1,eml(eml(1,x),1)).

    init_val   : logit value for the winning choice (positive number).
    noise_std  : standard deviation of additive Gaussian noise on all logits.
    """
    m = EMLMasterFormula(depth=3)
    n = init_val
    with torch.no_grad():
        # Default: all slots pick "1" (index 0)
        for p in m.params.values():
            p.zero_()
            p[0] = n

        def force(slot: str, idx: int) -> None:
            p = m.params[slot]
            p.zero_()
            p[idx] = n

        # ln(x) = eml(1,  eml(eml(1,x), 1))
        # Root  l0p0: left→"1", right→"f"(child l1p1)
        force("l0p0L", 0)   # "1"
        force("l0p0R", 2)   # "f" = right child
        # l1p1: left→"f"(child l2p2), right→"1"
        force("l1p1L", 2)   # "f" = left grandchild
        force("l1p1R", 0)   # "1"
        # l2p2 (leaf-parent): eml(1, x)
        force("l2p2L", 0)   # "1"
        force("l2p2R", 1)   # "x"

        if noise_std > 0:
            for p in m.params.values():
                p.data.add_(torch.randn_like(p) * noise_std)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Part 1: Constructions
# ─────────────────────────────────────────────────────────────────────────────

def part1() -> None:
    hdr("PART 1 — Closed-Form Constructions")
    print()
    print("  eml(x,y) = exp(x) − ln(y)   with constant 1")
    print("  Grammar:  S → 1 | eml(S, S)")
    print()
    verify_constructions()
    push_screen("eml(x, 1)", label="exp(x) — construction")
    push_screen("eml(1, eml(eml(1, x), 1))", label="ln(x) — construction")


# ─────────────────────────────────────────────────────────────────────────────
# Part 2: Gradient SR
# ─────────────────────────────────────────────────────────────────────────────

def part2_exp() -> None:
    """exp(x) at depth 1 — trivial random-init recovery."""
    hdr("PART 2a — SR: exp(x)  [depth=1, 4 params, random init]")
    x, y = data("exp")

    successes = 0
    n = 8
    for seed in range(n):
        torch.manual_seed(seed)
        m = EMLMasterFormula(depth=1)
        for p in m.parameters():
            p.data.normal_(0.0, 1.0)
        train_formula(m, x, y, n_steps_adam=1500, n_steps_harden=500)
        _, post = snap_and_evaluate(m, x, y)
        ok = post < EXACT
        if ok:
            successes += 1
        expr = m.snapped_copy().to_expression()
        if ok:
            push_screen(expr, label=f"exp(x) — SR seed {seed}")
        print(f"  seed {seed}: snap_mse={post:.1e}  {'✓' if ok else '✗'}  {label(expr)}")

    print(f"\n  {successes}/{n} exact recoveries from random init.")


def part2_ln_perturbed() -> None:
    """ln(x) perturbed-recovery — tests basin attractiveness (paper §4.3)."""
    hdr("PART 2b — SR: ln(x)  [depth=3, perturbed recovery]")
    print()
    print("  Paper finding: when correct EML weights are perturbed by Gaussian")
    print("  noise, Adam converges back to exact values in 100% of runs.")
    print()
    x, y = data("ln")

    INIT_VAL  = 3.0    # logit magnitude before noise
    NOISE_STD = 1.5    # ≫ gradient-free uncertainty; non-trivial perturbation

    successes = 0
    n = 10
    for trial in range(n):
        torch.manual_seed(trial * 7)
        m = make_ln_model(init_val=INIT_VAL, noise_std=NOISE_STD)
        pre_mse = complex_mse(m(x), y).item()

        train_formula(m, x, y, n_steps_adam=3000, n_steps_harden=1200,
                      lr=2e-2, harden_weight=1e-2)
        _, post = snap_and_evaluate(m, x, y)
        ok = post < EXACT
        if ok:
            successes += 1
        expr = m.snapped_copy().to_expression() if ok else "—"
        if ok:
            push_screen(expr, label=f"ln(x) — perturbed trial {trial + 1}")
        mark = f"{GRN}✓{R}" if ok else f"{YLW}✗{R}"
        print(f"  trial {trial+1:2d}: pre_mse={pre_mse:.2e}  snap={post:.2e}  "
              f"{mark}  {label(expr)}")

    print(f"\n  {successes}/{n} exact recoveries  (noise_std={NOISE_STD}, "
          f"init_val={INIT_VAL})")


def part2_ln_random() -> None:
    """ln(x) from pure random init — tests basin discovery."""
    hdr("PART 2c — SR: ln(x)  [depth=3, pure random init, many restarts]")
    print()
    print("  Paper reports ~25% success per restart from random init at depth 3-4.")
    print(f"  Running multi_restart (may take ~1-2 min)...")
    x, y = data("ln")

    t0 = time.time()
    best, _ = multi_restart(
        depth=3, x_data=x, y_target=y,
        n_restarts=60,
        init_scale=1.5,
        n_steps_adam=5000,
        n_steps_harden=1500,
        lr=3e-2,
        harden_weight=1e-2,
        progress=True,
    )
    elapsed = time.time() - t0

    pre, post = snap_and_evaluate(best, x, y)
    ok = post < EXACT
    expr = best.snapped_copy().to_expression()

    sec("Best result")
    print(f"  Time            : {elapsed:.0f}s")
    print(f"  Pre-snap MSE    : {pre:.3e}")
    print(f"  Post-snap MSE   : {post:.3e}  "
          f"{'  ' + GRN + '← EXACT ✓' + R if ok else YLW + '(not exact — need more restarts)' + R}")
    print(f"  Expression      : {BOLD}{label(expr)}{R}")

    if ok:
        sec("Extrapolation outside training range [0.3, 3.0]")
        snapped = best.snapped_copy()
        for xi in [0.05, 0.1, 5.0, 20.0, 100.0]:
            xc  = torch.tensor([xi], dtype=torch.complex128)
            yp  = snapped(xc)[0].real.item()
            yr  = math.log(xi)
            err = abs(yp - yr)
            print(f"    ln({xi:6.2f})  pred={yp:10.5f}  ref={yr:10.5f}  err={err:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
# Part 3: Manual wiring
# ─────────────────────────────────────────────────────────────────────────────

def part3() -> None:
    hdr("PART 3 — Manual Construction: ln(x)")
    print()
    print("  Build the exact formula tree by hand (no training).")
    print("  ln(x) = eml(1, eml(eml(1, x), 1))  — K=7 EML chain")
    print()

    x, y = data("ln")
    m = make_ln_model(init_val=50.0)   # hard one-hot
    mse = complex_mse(m(x), y).item()
    expr = m.to_expression()
    push_screen(expr, label="ln(x) — manual wiring")

    print(f"  Expression : {BOLD}{expr}{R}")
    print(f"  MSE        : {mse:.3e}  {'← machine epsilon²' if mse < EXACT else ''}")

    sec("Spot checks across all magnitudes")
    for xi in [0.01, 0.1, 1.0, math.e, 10.0, 100.0, 1000.0]:
        xc  = torch.tensor([xi], dtype=torch.complex128)
        yp  = m(xc)[0].real.item()
        yr  = math.log(xi)
        err = abs(yp - yr)
        print(f"    ln({xi:8.3f})  pred={yp:11.6f}  ref={yr:11.6f}  err={err:.2e}")

    sec("Derivation trace (numeric)")
    for xi in [2.0]:
        xv   = complex(xi)
        a    = math.e - math.log(xi)        # eml(1, z)  = e − ln z
        b    = math.exp(a)                  # eml(a, 1)  = exp(e − ln z) = e^e/z
        ans  = math.e - math.log(b)         # eml(1, b)  = e − ln(e^e/z) = ln z
        print(f"\n    x={xi}:")
        print(f"      a = eml(1, {xi})       = e − ln({xi}) = {a:.6f}")
        print(f"      b = eml({a:.4f}, 1)   = exp(a)       = {b:.6f}  (= e^e/x)")
        print(f"      eml(1, {b:.4f})   = e − ln(b)    = {ans:.6f}  ← ln({xi})")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    torch.set_grad_enabled(True)

    print(f"\n{BOLD}{CYN}EML Symbolic Regression Prototype{R}")
    print( "Based on: Odrzywołek (2026)  arXiv:2603.21852")
    print( "eml(x,y) = exp(x) − ln(y)    Grammar: S → 1 | eml(S,S)")

    part1()
    part2_exp()
    part2_ln_perturbed()
    part3()
    # NOTE: part2_ln_random() is ~2 min; uncomment to run
    # part2_ln_random()

    print(f"\n{BOLD}Done.{R}")


if __name__ == "__main__":
    main()
