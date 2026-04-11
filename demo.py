#!/usr/bin/env python3
"""
EML Symbolic Regression — demo
================================
Prototype for: Odrzywołek (2026) arXiv:2603.21852

Part 1: verify closed-form EML constructions.
Part 2a: recover exp(x) from data via gradient SR [depth=1, 4 params].

Run:  .venv/bin/python demo.py
"""
import torch
from eml.core import verify_constructions
from eml.formula import EMLMasterFormula
from eml.train import train_formula, snap_and_evaluate

R, BOLD, GRN, CYN = "\033[0m", "\033[1m", "\033[32m", "\033[36m"
def hdr(s): print(f"\n{BOLD}{CYN}{'═'*60}{R}\n{BOLD}{CYN}  {s}{R}\n{BOLD}{CYN}{'═'*60}{R}")

EXACT = 1e-20

def data(fn, n=64):
    x = torch.linspace(0.3, 3.0, n, dtype=torch.complex128)
    return x, {"exp": torch.exp(x), "ln": torch.log(x)}[fn]


def part1():
    hdr("PART 1 — Closed-Form Constructions")
    print()
    verify_constructions()


def part2_exp():
    hdr("PART 2a — SR: exp(x)  [depth=1, 4 params, random init]")
    x, y = data("exp")
    successes = 0
    for seed in range(8):
        torch.manual_seed(seed)
        m = EMLMasterFormula(depth=1)
        for p in m.parameters():
            p.data.normal_(0.0, 1.0)
        train_formula(m, x, y, n_steps_adam=1500, n_steps_harden=500)
        _, post = snap_and_evaluate(m, x, y)
        ok = post < EXACT
        if ok: successes += 1
        expr = m.snapped_copy().to_expression()
        print(f"  seed {seed}: snap_mse={post:.1e}  {'✓' if ok else '✗'}  {expr}")
    print(f"\n  {successes}/8 exact recoveries from random init.")


def main():
    torch.set_grad_enabled(True)
    print(f"\n{BOLD}{CYN}EML Symbolic Regression Prototype{R}")
    print("arXiv:2603.21852 — eml(x,y)=exp(x)−ln(y)  S→1|eml(S,S)")
    part1()
    part2_exp()
    print(f"\n{BOLD}Done.{R}")

if __name__ == "__main__":
    main()
