"""
EML core: scalar operator and closed-form constructions.

eml(x, y) = exp(x) − ln(y)

Key constructions:
  e      = eml(1, 1)
  exp(x) = eml(x, 1)                          K=3
  ln(z)  = eml(1, eml(eml(1, z), 1))          K=7  depth-3 chain
  id(x)  = eml(ln(x), 1) = exp(ln(x))
"""
import cmath, math
from typing import Union

Number = Union[complex, float, int]


def eml(x: Number, y: Number) -> complex:
    """eml(x, y) = exp(x) − ln(y).  Operates in ℂ via principal branch ln."""
    return cmath.exp(complex(x)) - cmath.log(complex(y))


def construct_e() -> complex:
    """e = eml(1, 1).  K=3."""
    return eml(1, 1)


def construct_exp(x: Number) -> complex:
    """exp(x) = eml(x, 1).  K=3."""
    return eml(x, 1)


def construct_ln(z: Number) -> complex:
    """ln(z) = eml(1, eml(eml(1, z), 1)).  K=7.

    Derivation:
        a = eml(1, z)  = e − ln z
        b = eml(a, 1)  = exp(e − ln z) = e^e · z⁻¹
        eml(1, b)      = e − ln(e^e / z) = e − e + ln z = ln z  ✓
    """
    a = eml(1, z)
    b = eml(a, 1)
    return eml(1, b)


def construct_identity(x: Number) -> complex:
    """x = eml(ln(x), 1) = exp(ln x)."""
    return eml(construct_ln(x), 1)


def verify_constructions(tol: float = 1e-10) -> None:
    """Numerically verify all closed-form EML constructions."""
    RESET, GREEN, RED, BOLD = "\033[0m", "\033[32m", "\033[31m", "\033[1m"
    ok = lambda c: f"{GREEN}✓{RESET}" if c else f"{RED}✗{RESET}"

    print(f"{BOLD}{'─'*58}{RESET}")
    print(f"{BOLD}  EML Closed-Form Constructions — Verification{RESET}")
    print(f"{BOLD}{'─'*58}{RESET}")

    got = construct_e()
    print(f"  eml(1,1) = e            got {got.real:.8f}  {ok(abs(got-math.e)<tol)}")
    print()
    for x in [0.0, 0.5, 1.0, 2.0, -1.0, 1.0+0.5j]:
        got = construct_exp(x); ref = cmath.exp(x)
        print(f"  exp({str(x):>10})    = eml(x,1)       {ok(abs(got-ref)<tol)}  err={abs(got-ref):.2e}")
    print()
    for z in [0.5, 1.0, 2.0, math.e, 10.0]:
        got = construct_ln(z); ref = cmath.log(z)
        print(f"  ln({str(z):>8})  = eml(1,eml(eml(1,z),1))  {ok(abs(got-ref)<tol)}  err={abs(got-ref):.2e}")
    print()
    for x in [0.5, 1.0, 2.5]:
        got = construct_identity(x)
        print(f"  id({x})  = exp(ln(x))  got {got.real:.8f}  {ok(abs(got-x)<tol)}")
    print(f"{BOLD}{'─'*58}{RESET}")
