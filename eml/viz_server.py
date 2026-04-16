"""
EML visualization companion server.

Watches .viz/screens/ for new HTML files and pushes them to connected browsers
via Server-Sent Events.  Also exposes /render?expr=... for a live calculator.
Stdlib only — no framework required.

Usage:
    python -m eml.viz_server              # default port 8765
    python -m eml.viz_server --port 9000
"""
from __future__ import annotations

import argparse
import html
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse


# ─── SSE broadcast state ──────────────────────────────────────────────────────

_clients:    list[list[bytes]] = []
_clients_lock                  = threading.Lock()
_latest_url: str | None        = None   # most recent screen URL, for new connections


def _broadcast(url: str) -> None:
    """Push a new screen URL to every connected SSE client."""
    global _latest_url
    _latest_url = url
    msg = f"data: {url}\n\n".encode()
    with _clients_lock:
        dead = []
        for q in _clients:
            try:
                q.append(msg)
            except Exception:
                dead.append(q)
        for q in dead:
            _clients.remove(q)


# ─── File watcher ─────────────────────────────────────────────────────────────

def _watch(screens_dir: Path) -> None:
    """Background thread: poll screens_dir every 250ms; broadcast new/updated files.

    Tracks (name, mtime) pairs so that overwritten files from a new demo run
    are re-broadcast even though the filename already existed.
    """
    global _latest_url

    seen: dict[str, float] = {}  # name → mtime
    try:
        existing = sorted(screens_dir.iterdir(), key=lambda p: p.stat().st_mtime)
        for f in existing:
            seen[f.name] = f.stat().st_mtime
        if existing:
            _latest_url = f"/screens/{existing[-1].name}"
    except FileNotFoundError:
        pass

    while True:
        try:
            for f in sorted(screens_dir.iterdir(), key=lambda p: p.stat().st_mtime):
                try:
                    mtime = f.stat().st_mtime
                except FileNotFoundError:
                    continue
                if f.name not in seen or mtime > seen[f.name] + 0.01:
                    seen[f.name] = mtime
                    _broadcast(f"/screens/{f.name}")
        except FileNotFoundError:
            pass
        time.sleep(0.25)


# ─── Shell page ───────────────────────────────────────────────────────────────

_SHELL = """\
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>EML viz companion</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #0d1117; color: #6e7681; font-family: monospace;
         display: flex; flex-direction: column; height: 100vh; }
  #bar {
    display: flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-bottom: 1px solid #21262d; flex-shrink: 0;
    font-size: 12px;
  }
  #bar label { color: #6e7681; white-space: nowrap; }
  #expr {
    flex: 1; background: #161b22; border: 1px solid #30363d; border-radius: 4px;
    color: #c9d1d9; font-family: monospace; font-size: 12px; padding: 3px 8px;
    outline: none; min-width: 0;
  }
  #expr:focus { border-color: #22d3ee; }
  #xval {
    width: 70px; background: #161b22; border: 1px solid #30363d; border-radius: 4px;
    color: #a3e635; font-family: monospace; font-size: 12px; padding: 3px 8px;
    outline: none; text-align: right;
  }
  #xval:focus { border-color: #a3e635; }
  .topbtn {
    background: #22d3ee22; border: 1px solid #22d3ee55; border-radius: 4px;
    color: #22d3ee; font-family: monospace; font-size: 12px;
    padding: 3px 10px; cursor: pointer; white-space: nowrap;
  }
  .topbtn:hover { background: #22d3ee44; }
  .auxbtn {
    background: #161b22; border: 1px solid #30363d; border-radius: 4px;
    color: #6e7681; font-family: monospace; font-size: 11px;
    padding: 2px 8px; cursor: pointer; white-space: nowrap;
  }
  .auxbtn:hover { border-color: #6e7681; color: #c9d1d9; }
  #err    { color: #f87171; font-size: 11px; padding: 0 4px; }
  #copied { color: #a3e635; font-size: 11px; padding: 0 4px; }
  #lbl    { color: #22d3ee; white-space: nowrap; overflow: hidden;
            text-overflow: ellipsis; max-width: 220px; }
  .sep { color: #30363d; }
  /* ── preset bar ── */
  #presets {
    display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px;
    padding: 4px 14px; border-bottom: 1px solid #21262d; flex-shrink: 0;
    font-size: 11px; overflow-x: auto;
  }
  .pg { color: #6e7681; margin-right: 2px; white-space: nowrap; }
  .chip {
    background: #161b22; border: 1px solid #30363d; border-radius: 3px;
    color: #7dd3fc; font-family: monospace; font-size: 11px;
    padding: 2px 7px; cursor: pointer; white-space: nowrap;
  }
  .chip:hover { border-color: #22d3ee; color: #e2e8f0; }
  .gdiv { color: #21262d; margin: 0 6px; }
  iframe { flex: 1; border: none; background: #0d1117; }
</style>
</head>
<body>

<div id="bar">
  <label>eml</label>
  <input id="expr" type="text" placeholder="eml(x, 1)" spellcheck="false">
  <label class="sep">x =</label>
  <input id="xval" type="text" placeholder="2.718" spellcheck="false">
  <button class="topbtn" onclick="go()">render ↵</button>
  <button class="auxbtn" onclick="copyLink()" title="Copy permalink for current view">&#128203; link</button>
  <button class="auxbtn" onclick="downloadSVG()" title="Download tree as SVG">&#8595; svg</button>
  <span id="err"></span>
  <span id="copied"></span>
  <span style="flex:1"></span>
  <span id="lbl">waiting for screen…</span>
</div>

<div id="presets"></div>

<iframe id="screen" src="about:blank"></iframe>

<script>
const iframe = document.getElementById('screen');
const lbl    = document.getElementById('lbl');
const err    = document.getElementById('err');

// ── preset data ──────────────────────────────────────────────────────────────
const PRESETS = {
  fun: [
    { label: 'exp(0)=1', expr: 'eml(x, 1)',                        x: '0'     },
    { label: 'exp(1)=e', expr: 'eml(x, 1)',                        x: '1'     },
    { label: 'ln(1)=0',  expr: 'eml(1, eml(eml(1, x), 1))',        x: '1'     },
    { label: 'ln(e)=1',  expr: 'eml(1, eml(eml(1, x), 1))',        x: '2.718' },
    { label: 'ln(e\u00b2)=2', expr: 'eml(1, eml(eml(1, x), 1))',   x: '7.389' },
    { label: 'id @5',    expr: 'eml(eml(1, eml(eml(1,x),1)), 1)',   x: '5'     },
    { label: 'id @42',   expr: 'eml(eml(1, eml(eml(1,x),1)), 1)',   x: '42'    },
  ],
  build: [
    { label: 'exp(x)',   expr: 'eml(x, 1)',                        x: '1'     },
    { label: 'ln(x)',    expr: 'eml(1, eml(eml(1, x), 1))',        x: '2.718' },
    { label: 'identity', expr: 'eml(eml(1, eml(eml(1,x),1)), 1)',  x: '3'     },
    { label: 'const e',  expr: 'eml(1, eml(eml(1,1),1))',          x: '0'     },
  ],
  depth: [
    { label: 'd=1',      expr: 'eml(1, x)',                        x: '1'     },
    { label: 'd=2',      expr: 'eml(eml(1,x), 1)',                 x: '1'     },
    { label: 'd=3',      expr: 'eml(1, eml(eml(1,x), 1))',         x: '1'     },
    { label: 'd=4',      expr: 'eml(eml(1, eml(eml(1,x),1)), 1)',  x: '1'     },
    { label: 'wide',     expr: 'eml(eml(1,x), eml(1,x))',          x: '1'     },
  ],
  edge: [
    { label: 'leaf 1',   expr: '1',                                x: ''      },
    { label: 'leaf x',   expr: 'x',                                x: '1'     },
    { label: 'chain-5',  expr: 'eml(eml(eml(eml(eml(1,x),1),1),1),1)', x: '1'},
    { label: 'ln(0)',    expr: 'eml(1, eml(eml(1, x), 1))',        x: '0'     },
  ],
};

// Render preset chips into #presets bar
(function buildPresets() {
  const bar = document.getElementById('presets');
  const groups = [['fun', 'fun:'], ['build', 'build:'], ['depth', 'depth:'], ['edge', 'edge:']];
  groups.forEach(([key, glabel], gi) => {
    if (gi > 0) {
      const div = document.createElement('span');
      div.className = 'gdiv';
      div.textContent = '|';
      bar.appendChild(div);
    }
    const lspan = document.createElement('span');
    lspan.className = 'pg';
    lspan.textContent = glabel;
    bar.appendChild(lspan);
    PRESETS[key].forEach(p => {
      const btn = document.createElement('button');
      btn.className = 'chip';
      btn.textContent = p.label;
      btn.title = p.expr + (p.x ? '  @  x=' + p.x : '');
      btn.onclick = () => loadPreset(p.expr, p.x);
      bar.appendChild(btn);
    });
  });
})();

function loadPreset(expr, x) {
  document.getElementById('expr').value = expr;
  document.getElementById('xval').value = x;
  go();
}

// ── main render ──────────────────────────────────────────────────────────────
function go() {
  const expr = document.getElementById('expr').value.trim();
  const xraw = document.getElementById('xval').value.trim();
  if (!expr) return;
  err.textContent = '';
  let url = '/render?expr=' + encodeURIComponent(expr);
  if (xraw !== '') url += '&x=' + encodeURIComponent(xraw);
  iframe.src = url;
  lbl.textContent = xraw ? expr + '  @  x=' + xraw : expr;
}

['expr', 'xval'].forEach(id =>
  document.getElementById(id).addEventListener('keydown', e => {
    if (e.key === 'Enter') go();
  })
);

// ── permalink copy ────────────────────────────────────────────────────────────
function copyLink() {
  const src = iframe.src;
  if (!src || src === 'about:blank') { flash('nothing loaded'); return; }
  const url = new URL(src, location.origin).href;
  navigator.clipboard.writeText(url).then(
    () => flash('copied'),
    () => flash('blocked')
  );
}
function flash(msg) {
  const el = document.getElementById('copied');
  el.textContent = msg;
  setTimeout(() => { el.textContent = ''; }, 1200);
}

// ── download SVG ─────────────────────────────────────────────────────────────
function downloadSVG() {
  const doc = iframe.contentDocument;
  const svg = doc && doc.querySelector('svg');
  if (!svg) { flash('no svg'); return; }
  const blob = new Blob(
    [new XMLSerializer().serializeToString(svg)],
    { type: 'image/svg+xml' }
  );
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = 'eml_tree.svg';
  a.click();
  URL.revokeObjectURL(a.href);
}

// ── SSE: auto-advance when demo.py pushes a new screen ───────────────────────
const es = new EventSource('/events');
es.onmessage = e => {
  iframe.src = e.data;
  lbl.textContent = decodeURIComponent(e.data.split('/').pop())
                      .replace('.html', '').replace(/_/g, ' ');
  document.getElementById('expr').value = '';
  document.getElementById('xval').value = '';
  err.textContent = '';
};
es.onerror = () => { lbl.textContent = 'connection lost \u2014 reload'; };
</script>
</body>
</html>
"""


# ─── HTTP handler ─────────────────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    screens_dir: Path = Path('.viz/screens')

    def log_message(self, fmt, *args):  # silence default access log
        pass

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == '/':
            self._send_bytes(_SHELL.encode(), 'text/html; charset=utf-8')

        elif parsed.path == '/events':
            self._handle_sse()

        elif parsed.path == '/render':
            self._handle_render(parse_qs(parsed.query))

        elif parsed.path.startswith('/screens/'):
            self._serve_screen(parsed.path[len('/screens/'):])

        else:
            self.send_error(404)

    def _send_bytes(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_render(self, qs: dict) -> None:
        """Render an EML expression on the fly and return the HTML page.

        Query params:
          expr  — EML expression string (required)
          label — optional page title
          x     — optional float; if given, evaluates the tree and annotates nodes
        """
        from .viz import render_html
        expr  = (qs.get('expr',  [''])[0]).strip()
        label = (qs.get('label', [''])[0]).strip() or None
        xraw  = (qs.get('x',    [''])[0]).strip()
        if not expr:
            self._send_bytes(b'<pre>missing ?expr=</pre>', 'text/html')
            return
        x_val: float | None = None
        if xraw:
            try:
                x_val = float(xraw)
            except ValueError:
                safe = html.escape(xraw)
                self._send_bytes(
                    f'<pre style="color:#f87171">invalid x value: {safe}</pre>'.encode(),
                    'text/html'
                )
                return
        try:
            body = render_html(expr, label, x_val=x_val).encode()
            self._send_bytes(body, 'text/html; charset=utf-8')
        except Exception as exc:
            safe = html.escape(str(exc))
            page = (
                f'<html><body style="background:#0d1117;color:#f87171;'
                f'font-family:monospace;padding:32px">'
                f'<b>Parse error</b><br><br>{safe}'
                f'<br><br><span style="color:#6e7681">Grammar: eml(S,S) | 1 | x</span>'
                f'</body></html>'
            )
            self._send_bytes(page.encode(), 'text/html; charset=utf-8')

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header('Content-Type',  'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()

        q: list[bytes] = []
        with _clients_lock:
            _clients.append(q)
            if _latest_url:
                q.append(f"data: {_latest_url}\n\n".encode())

        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                while q:
                    self.wfile.write(q.pop(0))
                    self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with _clients_lock:
                try:
                    _clients.remove(q)
                except ValueError:
                    pass

    def _serve_screen(self, fname: str) -> None:
        if '/' in fname or '..' in fname:
            self.send_error(400)
            return
        fpath = self.screens_dir / fname
        if not fpath.exists():
            self.send_error(404)
            return
        body = fpath.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type',  'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


class _ThreadedServer(ThreadingMixIn, HTTPServer):
    """HTTPServer that handles each request in its own thread."""
    daemon_threads = True


# ─── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="EML visualization companion server")
    parser.add_argument('--port',        type=int, default=8765)
    parser.add_argument('--screens-dir', default='.viz/screens')
    args = parser.parse_args()

    screens_dir = Path(args.screens_dir)
    screens_dir.mkdir(parents=True, exist_ok=True)
    _Handler.screens_dir = screens_dir

    threading.Thread(target=_watch, args=(screens_dir,), daemon=True).start()

    server = _ThreadedServer(('', args.port), _Handler)
    print(f"EML viz companion  →  http://localhost:{args.port}/")
    print(f"Watching           :  {screens_dir.resolve()}")
    print("Ctrl-C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == '__main__':
    main()
