"""
EML visualization — expression parser, SVG tree renderer, and push_screen helper.

Parses flat EML strings like "eml(1, eml(eml(1, x), 1))" into a tree, lays
them out spatially (leaf-slot midpoint algorithm), and emits SVG / HTML pages.

push_screen() writes HTML to .viz/screens/ so the companion server can pick it up.
"""
from __future__ import annotations

import cmath
import itertools
from pathlib import Path

SLOT_W  = 90    # horizontal pixels per leaf slot
LAYER_H = 80    # vertical pixels per depth level
PAD     = 50    # padding around all four sides

# ─── Canonical-form registry ──────────────────────────────────────────────────
# Maps whitespace-stripped expression strings to their conventional names.
_CANONICAL: dict[str, str] = {
    'eml(x,1)':                              'exp(x)',
    'eml(1,eml(eml(1,x),1))':               'ln(x)',
    'eml(eml(1,eml(eml(1,x),1)),1)':        'identity',
    'eml(1,eml(eml(1,1),1))':               'constant e',
    '1':                                     '1',
    'x':                                     'x',
}


# ─── Parser ───────────────────────────────────────────────────────────────────

def _parse(s: str) -> tuple[tuple, str]:
    """Parse the first EML node from s.  Returns (node, remainder).

    Grammar: S → '1' | 'x' | 'eml(' S ',' S ')'
    Nodes:   ('leaf', '1'|'x')  or  ('eml', left, right)
    Whitespace in s is ignored.
    """
    s = s.lstrip()
    if s.startswith('eml('):
        left,  rest = _parse(s[4:])
        rest = rest.lstrip()
        if not rest.startswith(','):
            raise ValueError(f"expected ',' near: {rest!r}")
        right, rest = _parse(rest[1:])
        rest = rest.lstrip()
        if not rest.startswith(')'):
            raise ValueError(f"expected ')' near: {rest!r}")
        return ('eml', left, right), rest[1:]
    elif s.startswith('1'):
        return ('leaf', '1'), s[1:]
    elif s.startswith('x'):
        return ('leaf', 'x'), s[1:]
    else:
        raise ValueError(f"unexpected token: {s!r}")


# ─── Tree metrics ─────────────────────────────────────────────────────────────

def _count_leaves(node: tuple) -> int:
    if node[0] == 'leaf':
        return 1
    return _count_leaves(node[1]) + _count_leaves(node[2])


def _count_nodes(node: tuple) -> int:
    if node[0] == 'leaf':
        return 1
    return 1 + _count_nodes(node[1]) + _count_nodes(node[2])


def _count_eml(node: tuple) -> int:
    """Count the number of eml operator nodes (K in the paper's notation)."""
    if node[0] == 'leaf':
        return 0
    return 1 + _count_eml(node[1]) + _count_eml(node[2])


def _depth(node: tuple) -> int:
    if node[0] == 'leaf':
        return 1
    return 1 + max(_depth(node[1]), _depth(node[2]))


# ─── Evaluator ────────────────────────────────────────────────────────────────

def _eval_node(node: tuple, x: float) -> complex:
    """Evaluate the EML tree at x using complex arithmetic."""
    if node[0] == 'leaf':
        return 1.0 + 0j if node[1] == '1' else complex(x)
    l = _eval_node(node[1], x)
    r = _eval_node(node[2], x)
    return cmath.exp(l) - cmath.log(r)


def _fmt_val(v: complex) -> str:
    """Format a node value compactly for SVG annotation."""
    r, i = v.real, v.imag
    if abs(i) > 1e-9 * max(1, abs(r)):
        return f"{r:.3g}+{i:.3g}j"
    if abs(r) < 1e-12:
        return "0"
    if abs(r) >= 1e4 or (abs(r) < 1e-3 and abs(r) > 0):
        return f"{r:.2e}"
    return f"{r:.4g}"


# ─── Layout ───────────────────────────────────────────────────────────────────

def _layout(
    node: tuple,
    depth: int,
    x_start: float,
    x_val: float | None = None,
    path: str = 'root',
) -> tuple[float, list[tuple], list[tuple]]:
    """Recursively assign (x, y) coordinates, optionally annotating with values.

    Each leaf occupies one slot of width SLOT_W; its center is at the slot
    midpoint.  Internal nodes are centered over their two children.

    Returns:
      cx     — x-center of this node
      nodes  — list of (x, y, kind, label, val_str | None, path, node_depth)
      edges  — list of (x1, y1, x2, y2)
    """
    y = PAD + depth * LAYER_H
    if x_val is not None:
        try:
            val = _fmt_val(_eval_node(node, x_val))
        except (ValueError, OverflowError, ZeroDivisionError):
            val = "err"
    else:
        val = None

    if node[0] == 'leaf':
        cx = x_start + SLOT_W / 2
        return cx, [(cx, y, 'leaf', node[1], val, path, depth)], []

    n_left = _count_leaves(node[1])
    lcx, lnodes, ledges = _layout(node[1], depth + 1, x_start,                   x_val, path + '.L')
    rcx, rnodes, redges = _layout(node[2], depth + 1, x_start + n_left * SLOT_W, x_val, path + '.R')

    cx      = (lcx + rcx) / 2
    child_y = PAD + (depth + 1) * LAYER_H

    nodes = [(cx, y, 'eml', 'eml', val, path, depth)] + lnodes + rnodes
    edges = [(cx, y, lcx, child_y), (cx, y, rcx, child_y)] + ledges + redges
    return cx, nodes, edges


# ─── SVG rendering ────────────────────────────────────────────────────────────

def render_tree_svg(expr: str, x_val: float | None = None) -> str:
    """Render an EML expression as an SVG element string (no wrapping HTML).

    If x_val is provided, each node is annotated with its computed value at x.
    """
    expr = expr.replace(' ', '')
    node, _ = _parse(expr)

    n_leaves = _count_leaves(node)
    n_levels = _depth(node)
    W = n_leaves * SLOT_W + 2 * PAD
    H = n_levels * LAYER_H + 2 * PAD

    _, nodes, edges = _layout(node, 0, PAD, x_val)

    parts: list[str] = [
        # overflow="visible" so tooltips on root/edge nodes aren't clipped
        f'<svg xmlns="http://www.w3.org/2000/svg" overflow="visible" '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        # Glow filter for hovered eml nodes
        '<defs>'
        '<filter id="glow-c" x="-80%" y="-80%" width="260%" height="260%">'
        '<feGaussianBlur in="SourceGraphic" stdDeviation="5" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        '</filter>'
        '</defs>',
        # Hover & tooltip CSS (scoped inside the SVG)
        '<style>'
        '.ng { cursor: default; }'
        '.ng-eml > .nc  { transition: stroke 0.12s, stroke-width 0.12s; }'
        '.ng-eml:hover > .nc { stroke: #67e8f9; stroke-width: 3; filter: url(#glow-c); }'
        '.ng-leaf > .nc { transition: stroke 0.12s; }'
        '.ng-leaf:hover > .nc { stroke: #94a3b8; stroke-width: 2.5; }'
        '.tip { visibility: hidden; pointer-events: none; }'
        '.ng:hover > .tip { visibility: visible; }'
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#0d1117" rx="6"/>',
    ]

    # Edges — slightly lighter, rounded caps
    for x1, y1, x2, y2 in edges:
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#21262d" stroke-width="1.5" stroke-linecap="round"/>'
        )

    # Nodes — each wrapped in a <g> with hover + custom tooltip
    for nx, ny, kind, lbl, val, npath, ndepth in nodes:
        r = 22 if kind == 'eml' else 18

        # Tooltip content lines
        tip_lines = [f"depth {ndepth}  ·  {npath}"]
        if val is not None:
            tip_lines.append(f"val = {val}")

        tw   = max(len(line) for line in tip_lines) * 6.5 + 20
        th   = len(tip_lines) * 15 + 12
        ty0  = -(r + 10 + th)   # top edge of tooltip rect, relative to node center

        g_class = "ng ng-eml" if kind == 'eml' else "ng ng-leaf"
        parts.append(f'<g class="{g_class}" transform="translate({nx:.1f},{ny:.1f})">')

        # ── circle ──
        if kind == 'eml':
            parts.append(
                f'<circle class="nc" cx="0" cy="0" r="{r}" '
                f'fill="#0d1117" stroke="#22d3ee" stroke-width="2"/>'
            )
            if val is not None:
                vc = "#f87171" if val == "err" else "#7dd3fc"
                parts.append(
                    f'<text x="0" y="-3" text-anchor="middle" '
                    f'fill="#22d3ee" font-family="monospace" font-size="11">eml</text>'
                )
                parts.append(
                    f'<text x="0" y="9" text-anchor="middle" '
                    f'fill="{vc}" font-family="monospace" font-size="10">{val}</text>'
                )
            else:
                parts.append(
                    f'<text x="0" y="5" text-anchor="middle" '
                    f'fill="#22d3ee" font-family="monospace" font-size="13">eml</text>'
                )
        else:
            parts.append(
                f'<circle class="nc" cx="0" cy="0" r="{r}" '
                f'fill="#161b22" stroke="#6e7681" stroke-width="1.5"/>'
            )
            if val is not None:
                vc = "#f87171" if val == "err" else "#8b949e"
                parts.append(
                    f'<text x="0" y="-2" text-anchor="middle" '
                    f'fill="#c9d1d9" font-family="monospace" font-size="13">{lbl}</text>'
                )
                parts.append(
                    f'<text x="0" y="10" text-anchor="middle" '
                    f'fill="{vc}" font-family="monospace" font-size="10">{val}</text>'
                )
            else:
                parts.append(
                    f'<text x="0" y="5" text-anchor="middle" '
                    f'fill="#c9d1d9" font-family="monospace" font-size="16">{lbl}</text>'
                )

        # ── custom CSS tooltip ──
        parts.append(f'<g class="tip" transform="translate(0,{ty0:.1f})">')
        parts.append(
            f'<rect x="{-tw/2:.1f}" y="0" width="{tw:.1f}" height="{th:.1f}" '
            f'rx="4" fill="#161b22" stroke="#30363d" stroke-width="1"/>'
        )
        for i, line in enumerate(tip_lines):
            color = "#6e7681" if i == 0 else "#7dd3fc"
            parts.append(
                f'<text x="0" y="{10 + i*15:.1f}" text-anchor="middle" '
                f'font-family="monospace" font-size="10" fill="{color}">{line}</text>'
            )
        parts.append('</g>')   # .tip
        parts.append('</g>')   # .ng

    parts.append('</svg>')
    return '\n'.join(parts)


def render_html(
    expr:  str,
    label: str | None   = None,
    x_val: float | None = None,
) -> str:
    """Wrap an SVG tree in a complete, dark-themed HTML page.

    x_val: if given, evaluates the tree at x and annotates each node + shows result.
    """
    expr_clean = expr.replace(' ', '')
    node, _    = _parse(expr_clean)

    n_leaves = _count_leaves(node)
    n_nodes  = _count_nodes(node)
    n_depth  = _depth(node)
    K        = _count_eml(node)
    # In any EML tree, leaves >= depth always.
    # depth == leaves → linear chain (all composition, no branching).
    # leaves >> depth → wide branching tree.
    if n_leaves == n_depth:
        shape_tag = "chain"
    elif n_leaves >= n_depth * 2:
        shape_tag = "wide"
    else:
        shape_tag = "branching"

    svg   = render_tree_svg(expr_clean, x_val)
    title = label or expr_clean

    # Canonical-form detection
    canon      = _CANONICAL.get(expr_clean)
    canon_html = (
        f'<span class="canon">&#8801; {canon}</span>' if canon else ''
    )

    # Stats as badge pills
    badges_html = (
        '<div class="badges">'
        f'<span class="badge badge-dim">depth {n_depth}</span>'
        f'<span class="badge badge-dim">{n_leaves} leaves</span>'
        f'<span class="badge badge-dim">{n_nodes} nodes</span>'
        f'<span class="badge badge-k">K = {K}</span>'
        f'<span class="badge badge-shape">{shape_tag}</span>'
        '</div>'
    )

    # Evaluation result block
    result_html = ""
    if x_val is not None:
        rv_class = "rv"
        try:
            v   = _eval_node(node, x_val)
            res = _fmt_val(v)
        except OverflowError:
            res = "\u00b1\u221e"   # ±∞
            rv_class = "rv-err"
        except (ValueError, ZeroDivisionError):
            res = "undefined"
            rv_class = "rv-err"
        except Exception as exc:
            res = str(exc)
            rv_class = "rv-err"
        result_html = (
            f'<div class="result">'
            f'  <span class="rx">f(x={x_val})</span>'
            f'  <span class="eq"> = </span>'
            f'  <span class="{rv_class}">{res}</span>'
            f'</div>'
        )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{
    margin: 0; background: #0d1117; color: #c9d1d9; font-family: monospace;
    display: flex; flex-direction: column; align-items: center;
    padding: 40px 32px 48px; min-height: 100vh;
  }}
  h2 {{
    color: #e2e8f0; font-size: 16px; font-weight: 600;
    letter-spacing: .03em; margin-bottom: 10px;
    display: flex; align-items: center; gap: 8px;
  }}
  .canon {{
    color: #a3e635; font-size: 10px; font-weight: 400;
    background: #a3e63514; border: 1px solid #a3e63540;
    padding: 2px 7px; border-radius: 4px; letter-spacing: .05em; text-transform: uppercase;
  }}
  .badges {{
    display: flex; gap: 5px; flex-wrap: wrap;
    justify-content: center; margin-bottom: 10px;
  }}
  .badge {{
    font-size: 10px; letter-spacing: .05em; text-transform: uppercase;
    padding: 2px 8px; border-radius: 4px; border: 1px solid;
  }}
  .badge-dim   {{ color: #484f58; border-color: #21262d; background: #161b22; }}
  .badge-k     {{ color: #7dd3fc; border-color: #7dd3fc30; background: #7dd3fc0d; }}
  .badge-shape {{ color: #a78bfa; border-color: #a78bfa30; background: #a78bfa0d; }}
  .expr {{
    color: #484f58; font-size: 11px; margin-bottom: 24px;
    padding: 4px 12px; background: #161b22;
    border: 1px solid #21262d; border-radius: 4px;
    max-width: 90%; overflow: auto; white-space: nowrap;
  }}
  .result {{
    margin-bottom: 28px; display: flex; align-items: baseline; gap: 8px;
  }}
  .rx     {{ color: #484f58; font-size: 13px; }}
  .eq     {{ color: #30363d; font-size: 13px; }}
  .rv     {{ color: #a3e635; font-size: 28px; letter-spacing: .02em; font-weight: 600; }}
  .rv-err {{ color: #f87171; font-size: 24px; letter-spacing: .02em; }}
  svg     {{ max-width: 100%; }}
</style>
</head>
<body>
  <h2>{title} {canon_html}</h2>
  {badges_html}
  <div class="expr">{expr_clean}</div>
  {result_html}
  {svg}
</body>
</html>"""


# ─── push_screen ──────────────────────────────────────────────────────────────

_counter = itertools.count(1)
_SCREENS = Path('.viz/screens')


def push_screen(
    expr_or_model,
    label: str | None = None,
    slug:  str | None = None,
) -> Path:
    """Write a new composition-tree screen to .viz/screens/.

    expr_or_model: EML expression string  or  EMLMasterFormula instance
                   (model is snapped then converted to expression automatically).
    label:         human-readable title shown at the top of the page.
    slug:          optional filename hint (auto-derived from label if omitted).

    Returns the Path of the written file.
    The companion server (eml/viz_server.py) picks it up automatically.
    Running without the server is fine — the file is just written to disk.
    """
    from .formula import EMLMasterFormula
    if isinstance(expr_or_model, EMLMasterFormula):
        expr = expr_or_model.snapped_copy().to_expression()
    else:
        expr = str(expr_or_model)

    if slug is None:
        raw  = (label or expr)[:40]
        slug = ''.join(c if c.isalnum() else '_' for c in raw.lower()).strip('_')
        slug = slug[:30]

    _SCREENS.mkdir(parents=True, exist_ok=True)
    path = _SCREENS / f'{next(_counter):03d}_{slug}.html'
    path.write_text(render_html(expr, label), encoding='utf-8')
    return path
