"""Live training dashboard: a small local web page over the run folders' JSON logs.

Standard library only (no extra install). Start it next to a running training job:

    python scripts/dashboard.py checkpoints/            # every run below checkpoints/
    python scripts/dashboard.py checkpoints/local_x     # a single run folder

then open http://127.0.0.1:8050. The page re-reads metrics.jsonl, steps.jsonl and
probe.jsonl every few seconds, so it can stay open for the whole run. For a run on
a remote machine, start the dashboard there and forward the port:
ssh -L 8050:127.0.0.1:8050 user@host.
"""

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import webbrowser

LOG_FILES = ("metrics.jsonl", "steps.jsonl", "probe.jsonl", "timing.jsonl")
MAX_STEP_ROWS = 3000
_cache = {}


def read_jsonl(path):
    """Rows of a JSON-lines file; tolerates a partially written last line."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return []
    key = (stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(path)
    if cached and cached[0] == key:
        return cached[1]
    rows = []
    with path.open() as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    _cache[path] = (key, rows)
    return rows


def downsample(rows, limit):
    if len(rows) <= limit:
        return rows
    stride = len(rows) / limit
    picked = [rows[int(i * stride)] for i in range(limit - 1)]
    return picked + [rows[-1]]


def find_runs(roots, depth=4):
    runs = {}
    for root in roots:
        root = root.resolve()
        candidates = [root]
        if root.is_dir():
            for current, dirs, files in os.walk(root):
                level = len(Path(current).relative_to(root).parts)
                dirs[:] = sorted(d for d in dirs if not d.startswith(".")) if level < depth else []
                candidates.append(Path(current))
        for folder in candidates:
            if any((folder / name).exists() for name in ("run.json",) + LOG_FILES):
                base = root.parent if folder == root else root
                runs[str(folder)] = dict(id=str(folder), name=str(folder.relative_to(base)), path=folder)
    return runs


def run_summary(run):
    folder = run["path"]
    mtimes = [(folder / name).stat().st_mtime for name in ("run.json",) + LOG_FILES if (folder / name).exists()]
    return dict(id=run["id"], name=run["name"], updated=max(mtimes, default=0))


def run_payload(run):
    folder = run["path"]
    info = {}
    if (folder / "run.json").exists():
        try:
            info = json.loads((folder / "run.json").read_text())
        except json.JSONDecodeError:
            info = {}
    return dict(**run_summary(run), run=info,
                metrics=read_jsonl(folder / "metrics.jsonl"),
                steps=downsample(read_jsonl(folder / "steps.jsonl"), MAX_STEP_ROWS),
                probe=read_jsonl(folder / "probe.jsonl"),
                timing=read_jsonl(folder / "timing.jsonl"))


class Handler(BaseHTTPRequestHandler):
    roots = ()

    def log_message(self, *args):
        pass

    def _send(self, body, content_type, status=HTTPStatus.OK):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(PAGE, "text/html; charset=utf-8")
        runs = find_runs(self.roots)
        if url.path == "/api/runs":
            listing = sorted((run_summary(run) for run in runs.values()), key=lambda r: -r["updated"])
            return self._send(json.dumps(listing), "application/json")
        if url.path == "/api/run":
            run = runs.get(parse_qs(url.query).get("id", [""])[0])
            if run is None:
                return self._send('{"error": "unknown run"}', "application/json", HTTPStatus.NOT_FOUND)
            return self._send(json.dumps(run_payload(run), default=str), "application/json")
        self._send("not found", "text/plain", HTTPStatus.NOT_FOUND)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", type=Path, default=[Path("checkpoints")],
                        help="run folders or folders containing runs (default: checkpoints)")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other machines on the network")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args()
    missing = [str(root) for root in args.roots if not root.exists()]
    if missing:
        print(f"note: {', '.join(missing)} does not exist yet; runs appear once training writes them")
    Handler.roots = tuple(args.roots)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"dashboard: {url}  (watching {', '.join(map(str, args.roots))}; Ctrl+C stops)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPRM training monitor</title>
<style>
:root {
  color-scheme: light;
  --surface: #f6f6f4; --card: #fcfcfb; --border: #e3e2dd;
  --text: #0b0b0b; --text-2: #52514e; --muted: #8a8984; --grid: #ebeae6; --axis: #c9c8c2;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
  --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --good: #1a7f37; --warn: #b26b00;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #121211; --card: #1a1a19; --border: #2e2e2c;
    --text: #f0efec; --text-2: #c3c2b7; --muted: #8d8c85; --grid: #262624; --axis: #45443f;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
    --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
    --good: #3fb950; --warn: #d29922;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #121211; --card: #1a1a19; --border: #2e2e2c;
  --text: #f0efec; --text-2: #c3c2b7; --muted: #8d8c85; --grid: #262624; --axis: #45443f;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
  --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
  --good: #3fb950; --warn: #d29922;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: center;
  padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--card); position: sticky; top: 0; z-index: 5; }
h1 { font-size: 16px; margin: 0; font-weight: 600; }
h2 { font-size: 13px; font-weight: 600; margin: 0 0 2px; }
.sub { color: var(--text-2); font-size: 12px; }
main { padding: 16px 20px 40px; max-width: 1500px; margin: 0 auto; }
.controls { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-left: auto; font-size: 13px; color: var(--text-2); }
select, button, input[type=range] { font: inherit; color: var(--text); background: var(--card);
  border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }
button { cursor: pointer; }
.runs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
.run-chip { display: inline-flex; gap: 6px; align-items: center; padding: 4px 10px; border: 1px solid var(--border);
  border-radius: 999px; background: var(--card); cursor: pointer; font-size: 13px; user-select: none; }
.run-chip input { margin: 0; }
.swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; margin-bottom: 16px; }
.tile { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.tile .label { color: var(--text-2); font-size: 12px; }
.tile .value { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .note { color: var(--muted); font-size: 12px; }
.bar { height: 4px; background: var(--grid); border-radius: 2px; margin-top: 6px; overflow: hidden; }
.bar > div { height: 100%; background: var(--s1); border-radius: 2px; }
.section { margin: 22px 0 8px; font-size: 13px; font-weight: 600; color: var(--text-2); text-transform: uppercase; letter-spacing: .04em; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 12px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px 8px; min-width: 0; position: relative; }
.card .head { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 12px; color: var(--text-2); margin: 6px 0 2px; }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.legend .dash { width: 14px; height: 0; border-top: 2px dashed var(--text-2); }
svg { display: block; width: 100%; overflow: visible; }
svg text { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.empty { color: var(--muted); font-size: 13px; padding: 40px 0; text-align: center; }
.tip { position: absolute; pointer-events: none; background: var(--card); border: 1px solid var(--border);
  border-radius: 8px; padding: 6px 9px; font-size: 12px; box-shadow: 0 4px 14px rgba(0,0,0,.12); white-space: nowrap; z-index: 3; display: none; }
.tip b { font-weight: 600; }
.tip .row { display: flex; gap: 6px; align-items: center; color: var(--text-2); }
.tip .row .v { margin-left: auto; padding-left: 12px; color: var(--text); font-variant-numeric: tabular-nums; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--border); }
th { color: var(--text-2); font-weight: 500; }
td.num, th.num { text-align: right; }
.live { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; background: var(--muted); }
.live.on { background: var(--good); }
.toggle { font-size: 12px; color: var(--text-2); display: inline-flex; gap: 4px; align-items: center; }
.slider { display: flex; gap: 8px; align-items: center; font-size: 12px; color: var(--text-2); }
.slider input { flex: 1; padding: 0; }
@media (max-width: 520px) {
  header, main { padding-left: 16px; padding-right: 16px; }
  .grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header>
  <div>
    <h1>FPRM training monitor</h1>
    <div class="sub" id="subtitle">Loading runs…</div>
  </div>
  <div class="controls">
    <label>Refresh <select id="refresh">
      <option value="2000">2 s</option><option value="5000" selected>5 s</option>
      <option value="15000">15 s</option><option value="0">paused</option></select></label>
    <label class="toggle"><input type="checkbox" id="smooth" checked> smooth loss</label>
    <label class="toggle"><input type="checkbox" id="logloss" checked> log loss axis</label>
    <button id="theme" title="Toggle light/dark">Theme</button>
  </div>
</header>
<main>
  <div class="runs" id="runs"></div>
  <div class="tiles" id="tiles"></div>

  <div class="section">Optimisation</div>
  <div class="grid">
    <div class="card" id="c-loss"></div>
    <div class="card" id="c-lr"></div>
    <div class="card" id="c-grad"></div>
    <div class="card" id="c-chunk"></div>
  </div>

  <div class="section">Validation (per epoch)</div>
  <div class="grid">
    <div class="card" id="c-gacc"></div>
    <div class="card" id="c-pacc"></div>
    <div class="card" id="c-path"></div>
    <div class="card" id="c-vres"></div>
  </div>

  <div class="section">Size generalisation and loop iterations <span class="sub" id="probe-note"></span></div>
  <div class="grid">
    <div class="card" id="c-ood"></div>
    <div class="card" id="c-ood-extra"></div>
    <div class="card" id="c-iter"></div>
    <div class="card" id="c-change"></div>
    <div class="card" id="c-res"></div>
    <div class="card" id="c-conv"></div>
  </div>

  <div class="section">Run details</div>
  <div class="grid">
    <div class="card" id="c-final"></div>
    <div class="card" id="c-config"></div>
  </div>
</main>
<script>
"use strict";
const SLOTS = ["--s1","--s2","--s3","--s4","--s5","--s6","--s7","--s8"];
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const color = i => `var(${SLOTS[i % SLOTS.length]})`;
const state = { runs: [], selected: [], data: {}, probeEpoch: null, timer: null };
const $ = id => document.getElementById(id);
const store = { get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
                set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };

function fmt(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
}
const pct = v => v === null || v === undefined ? "–" : (100 * v).toFixed(1) + "%";
function dur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), sec = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
}

// ---------- tiny SVG line chart with hover ----------
function niceTicks(lo, hi, count = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const span = hi - lo, step0 = span / count, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count) || mag * 10;
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(+t.toFixed(12));
  return ticks;
}
function logTicks(lo, hi) {
  const ticks = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of [1, 2, 5]) { const t = m * 10 ** e; if (t >= lo * 0.999 && t <= hi * 1.001) ticks.push(t); }
  }
  return ticks.length >= 2 ? ticks : [lo, hi];
}
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function chart(card, o) {
  // o: {title, note, series:[{name, color, dash, points:[[x,y]]}], xLabel, log, yMin, yMax, refX, refY, fmtY, fmtX, legend}
  card.innerHTML = "";
  const head = document.createElement("div"); head.className = "head";
  head.innerHTML = `<div><h2>${o.title}</h2>${o.note ? `<div class="sub">${o.note}</div>` : ""}</div>`;
  if (o.extra) head.appendChild(o.extra);
  card.appendChild(head);
  const series = (o.series || []).filter(s => s.points.some(p => p[1] !== null && isFinite(p[1]) && (!o.log || p[1] > 0)));
  if (o.legend !== false && series.length > 1 || (o.legendItems && o.legendItems.length)) {
    const lg = document.createElement("div"); lg.className = "legend";
    const shown = series.filter(s => !s.hideLegend);
    lg.innerHTML = shown.map(s => `<span><i class="swatch" style="background:${s.color}"></i>${s.name}</span>`).join("")
      + (o.legendItems || []).join("");
    card.appendChild(lg);
  }
  if (!series.length) { const e = document.createElement("div"); e.className = "empty"; e.textContent = o.empty || "No data yet"; card.appendChild(e); return; }
  const W = Math.max(280, card.clientWidth - 28), H = o.height || 210, m = { l: 48, r: 14, t: 10, b: 30 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": o.title });
  card.appendChild(svg);
  const pts = series.flatMap(s => s.points.filter(p => p[1] !== null && isFinite(p[1]) && (!o.log || p[1] > 0)));
  let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
  if (o.xMin !== undefined) x0 = Math.min(x0, o.xMin);
  if (x0 === x1) { x0 -= 0.5; x1 += 0.5; }
  let y0 = o.yMin ?? Math.min(...pts.map(p => p[1])), y1 = o.yMax ?? Math.max(...pts.map(p => p[1]));
  if (o.refY !== undefined && !o.log) { y0 = Math.min(y0, o.refY); y1 = Math.max(y1, o.refY); }
  let yt, ys;
  if (o.log) {
    y0 = Math.max(y0, 1e-12); if (y1 <= y0) y1 = y0 * 10;
    const l0 = Math.log10(y0) - 0.02 * (Math.log10(y1) - Math.log10(y0)), l1 = Math.log10(y1) + 0.04 * (Math.log10(y1) - Math.log10(y0) || 1);
    ys = v => m.t + (H - m.t - m.b) * (1 - (Math.log10(v) - l0) / (l1 - l0));
    yt = logTicks(10 ** l0, 10 ** l1);
    if (yt.length > 7) yt = yt.filter(t => Math.abs(Math.log10(t) % 1) < 1e-9);
  } else {
    if (o.yMin === undefined && o.yMax === undefined) { const pad = (y1 - y0) * 0.06 || 0.5; y0 -= pad; y1 += pad; }
    yt = niceTicks(y0, y1); y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]);
    ys = v => m.t + (H - m.t - m.b) * (1 - (v - y0) / (y1 - y0));
  }
  const xs = v => m.l + (W - m.l - m.r) * (v - x0) / (x1 - x0);
  const fy = o.fmtY || fmt, fx = o.fmtX || (v => fmt(v, 3));
  for (const t of yt) {
    el("line", { x1: m.l, x2: W - m.r, y1: ys(t), y2: ys(t), stroke: "var(--grid)" }, svg);
    el("text", { x: m.l - 6, y: ys(t) + 4, "text-anchor": "end" }, svg).textContent = fy(t);
  }
  let xt = o.xTicks || niceTicks(x0, x1, Math.max(3, Math.floor((W - m.l) / 70)));
  if (o.xInt) { xt = xt.filter(Number.isInteger); if (xt.length < 2) xt = [Math.ceil(x0), Math.floor(x1)]; }
  xt = xt.filter(t => t >= x0 - 1e-9 && t <= x1 + 1e-9);
  for (const t of xt) el("text", { x: xs(t), y: H - m.b + 16, "text-anchor": "middle" }, svg).textContent = fx(t);
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--axis)" }, svg);
  if (o.xLabel) el("text", { x: W - m.r, y: H - 2, "text-anchor": "end" }, svg).textContent = o.xLabel;
  if (o.refX !== undefined && o.refX >= x0 && o.refX <= x1) {
    el("line", { x1: xs(o.refX), x2: xs(o.refX), y1: m.t, y2: H - m.b, stroke: "var(--muted)", "stroke-dasharray": "3 3" }, svg);
    if (o.refXLabel) el("text", { x: xs(o.refX) + 4, y: m.t + 10 }, svg).textContent = o.refXLabel;
  }
  if (o.refY !== undefined) {
    el("line", { x1: m.l, x2: W - m.r, y1: ys(o.refY), y2: ys(o.refY), stroke: "var(--muted)", "stroke-dasharray": "3 3" }, svg);
    if (o.refYLabel) el("text", { x: W - m.r, y: ys(o.refY) - 4, "text-anchor": "end" }, svg).textContent = o.refYLabel;
  }
  for (const s of series) {
    const good = s.points.filter(p => p[1] !== null && isFinite(p[1]) && (!o.log || p[1] > 0));
    const d = good.map((p, i) => `${i ? "L" : "M"}${xs(p[0]).toFixed(1)},${ys(p[1]).toFixed(1)}`).join("");
    el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
                 "stroke-dasharray": s.dash ? "5 4" : "none", opacity: s.faint ? 0.35 : 1 }, svg);
    if (good.length <= 20 && !s.faint) for (const p of good)
      el("circle", { cx: xs(p[0]), cy: ys(p[1]), r: 4, fill: s.color, stroke: "var(--card)", "stroke-width": 2 }, svg);
    for (const p of good.filter(p => p[2] && p[2].mark))
      el("circle", { cx: xs(p[0]), cy: ys(p[1]), r: 6, fill: "none", stroke: s.color, "stroke-width": 2 }, svg);
  }
  // hover: crosshair + tooltip with every series' nearest value
  const tip = document.createElement("div"); tip.className = "tip"; card.appendChild(tip);
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", visibility: "hidden" }, svg);
  const dots = el("g", {}, svg);
  const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  const hoverable = series.filter(s => !s.faint);
  hit.addEventListener("mousemove", ev => {
    const box = svg.getBoundingClientRect(), scale = W / box.width;
    const xv = x0 + ((ev.clientX - box.left) * scale - m.l) / (W - m.l - m.r) * (x1 - x0);
    let best = null;
    for (const s of hoverable) for (const p of s.points) if (p[1] !== null && isFinite(p[1]))
      if (best === null || Math.abs(p[0] - xv) < Math.abs(best - xv)) best = p[0];
    if (best === null) return;
    const rows = [];
    dots.innerHTML = "";
    for (const s of hoverable) {
      let near = null;
      for (const p of s.points) if (p[1] !== null && isFinite(p[1]) && (!o.log || p[1] > 0) && (near === null || Math.abs(p[0] - best) < Math.abs(near[0] - best))) near = p;
      if (!near || Math.abs(near[0] - best) > (x1 - x0) * 0.03 + 1e-9) continue;
      el("circle", { cx: xs(near[0]), cy: ys(near[1]), r: 4, fill: s.color, stroke: "var(--card)", "stroke-width": 2 }, dots);
      rows.push(`<div class="row"><i class="swatch" style="background:${s.color}"></i>${s.name}<span class="v">${(o.fmtTip || fy)(near[1])}</span></div>`);
    }
    cross.setAttribute("x1", xs(best)); cross.setAttribute("x2", xs(best)); cross.setAttribute("visibility", "visible");
    tip.innerHTML = `<b>${o.xName || o.xLabel || "x"} ${fx(best)}</b>` + rows.join("");
    tip.style.display = "block";
    const cardBox = card.getBoundingClientRect(), left = ev.clientX - cardBox.left;
    tip.style.top = (svg.getBoundingClientRect().top - cardBox.top + 8) + "px";
    tip.style.left = (left > cardBox.width / 2 ? left - tip.offsetWidth - 14 : left + 14) + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); dots.innerHTML = ""; });
}

// ---------- data ----------
async function getJSON(url) { const r = await fetch(url, { cache: "no-store" }); if (!r.ok) throw new Error(r.status); return r.json(); }

async function refreshRuns() {
  const runs = await getJSON("/api/runs");
  const known = new Set(state.runs.map(r => r.id));
  state.runs = runs;
  // Stable colour per run: order of first appearance, oldest first.
  const order = store.get("runOrder", []);
  for (const r of [...runs].reverse()) if (!order.includes(r.id)) order.push(r.id);
  store.set("runOrder", order);
  state.colorOf = id => color(Math.max(0, order.indexOf(id)));
  if (!state.selected.length) {
    const saved = store.get("selected", []).filter(id => runs.some(r => r.id === id));
    state.selected = saved.length ? saved : runs.slice(0, 1).map(r => r.id);
  }
  state.selected = state.selected.filter(id => runs.some(r => r.id === id));
  if (runs.some(r => !known.has(r.id)) || !$("runs").children.length) renderRunChips();
}

function renderRunChips() {
  const box = $("runs"); box.innerHTML = "";
  if (!state.runs.length) { box.innerHTML = `<span class="sub">No run folders found yet. Start training with --out inside the watched folder.</span>`; return; }
  for (const r of state.runs) {
    const label = document.createElement("label"); label.className = "run-chip";
    const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = state.selected.includes(r.id);
    cb.addEventListener("change", () => {
      state.selected = cb.checked ? [...state.selected, r.id] : state.selected.filter(id => id !== r.id);
      store.set("selected", state.selected); state.probeEpoch = null; tick();
    });
    label.append(cb);
    label.insertAdjacentHTML("beforeend", `<i class="swatch" style="background:${state.colorOf(r.id)}"></i>${r.name}`);
    box.appendChild(label);
  }
}

async function tick() {
  try {
    await refreshRuns();
    await Promise.all(state.selected.map(async id => { state.data[id] = await getJSON("/api/run?id=" + encodeURIComponent(id)); }));
    render();
  } catch (err) { $("subtitle").textContent = "Dashboard server unreachable (" + err.message + ")"; }
}

function schedule() {
  clearInterval(state.timer);
  const ms = +$("refresh").value;
  if (ms) state.timer = setInterval(tick, ms);
}

// ---------- rendering ----------
function ema(values, alpha) {
  let acc = null;
  return values.map(v => (v === null ? acc : (acc = acc === null ? v : alpha * acc + (1 - alpha) * v)));
}
const epochRows = d => d.metrics.filter(r => r.val_metrics);
const runsSel = () => state.selected.map(id => state.data[id]).filter(Boolean);

function render() {
  const runs = runsSel();
  const primary = runs[0];
  $("subtitle").textContent = primary
    ? `${runs.length > 1 ? runs.length + " runs overlaid · " : ""}probe panels show ${primary.name}`
    : "Select a run";
  renderTiles(primary);
  const multi = runs.length > 1;
  const smooth = $("smooth").checked;
  const byRun = (pick, opts = {}) => runs.flatMap(d => {
    const pts = pick(d);
    const c = state.colorOf(d.id);
    if (!opts.raw) return [{ name: d.name, color: c, points: pts }];
    const smoothed = ema(pts.map(p => p[1]), 0.85);
    return [{ name: d.name + " (raw)", color: c, points: pts, faint: true, hideLegend: true },
            { name: d.name, color: c, points: pts.map((p, i) => [p[0], smoothed[i]]) }];
  });

  chart($("c-loss"), { title: "Training loss", note: "mean over each logging window" + (smooth ? ", smoothed (raw faint)" : ""),
    series: byRun(d => d.steps.map(r => [r.epoch_progress, r.loss]), { raw: smooth }), xLabel: "epoch", xName: "epoch", xInt: true,
    log: $("logloss").checked, legend: multi, empty: "No steps.jsonl yet (logged every --log-every updates)" });
  chart($("c-lr"), { title: "Learning rate", series: byRun(d => d.steps.length ? d.steps.map(r => [r.epoch_progress, r.lr])
      : epochRows(d).map(r => [r.epoch, r.lr])), xLabel: "epoch", xName: "epoch", xInt: true, log: true, legend: multi, fmtTip: v => v.toExponential(2) });
  chart($("c-grad"), { title: "Gradient norm (before clipping)", note: "window mean; dashed line = clip threshold 1.0",
    series: byRun(d => d.steps.map(r => [r.epoch_progress, r.grad_norm])), xLabel: "epoch", xName: "epoch", xInt: true, refY: 1, legend: multi, yMin: 0 });

  // Loss per truncated chunk for the primary run: does the loss fall over loop depth?
  const chunkSeries = [];
  if (primary && primary.steps.length) {
    const nb = (primary.run.config || {}).n_backwards || 1;
    const epochs = [...new Set(primary.steps.map(r => r.epoch))];
    const pick = epochs.length <= 4 ? epochs : [epochs[0], epochs[Math.round((epochs.length - 1) / 3)], epochs[Math.round(2 * (epochs.length - 1) / 3)], epochs[epochs.length - 1]];
    [...new Set(pick)].forEach((ep, i) => {
      const rows = primary.steps.filter(r => r.epoch === ep && r.chunk_loss);
      const len = Math.max(0, ...rows.map(r => r.chunk_loss.length));
      const pts = [];
      for (let k = 0; k < len; k++) {
        const vals = rows.map(r => r.chunk_loss[k]).filter(v => v !== undefined && v !== null);
        if (vals.length) pts.push([(k + 1) * nb, vals.reduce((a, b) => a + b, 0) / vals.length]);
      }
      chunkSeries.push({ name: "epoch " + ep, color: color(i), points: pts });
    });
  }
  chart($("c-chunk"), { title: "Loss vs. loop iteration (training)", note: `${primary ? primary.name + ": " : ""}mean loss of each truncated-backprop chunk`,
    series: chunkSeries, xLabel: "iteration", xName: "iteration", log: $("logloss").checked });

  const valSeries = key => byRun(d => epochRows(d).map(r => [r.epoch, r.val_metrics[key], { mark: r.is_best }]));
  chart($("c-gacc"), { title: "Validation graph accuracy", note: "every predecessor correct; ring = best.pt", series: valSeries("graph_acc"),
    xLabel: "epoch", xName: "epoch", xInt: true, fmtY: pct, fmtTip: pct, legend: multi });
  chart($("c-pacc"), { title: "Validation predecessor accuracy", series: valSeries("pred_acc"), xLabel: "epoch", xName: "epoch", xInt: true, fmtY: pct, fmtTip: pct, legend: multi });
  chart($("c-path"), { title: "Validation optimal-path rate", note: "valid and optimal reconstructed paths", series: valSeries("optimal_path_rate"),
    xLabel: "epoch", xName: "epoch", xInt: true, fmtY: pct, fmtTip: pct, legend: multi });
  chart($("c-vres"), { title: "Validation mean residual", note: "latent fixed-point residual at the end of the loop", series: valSeries("mean_residual"),
    xLabel: "epoch", xName: "epoch", xInt: true, log: true, legend: multi });

  renderProbe(primary);
  renderDetails(primary);
}

function renderTiles(d) {
  const box = $("tiles");
  if (!d) { box.innerHTML = ""; return; }
  const args = (d.run.args || {}), rows = epochRows(d), last = d.steps[d.steps.length - 1];
  const target = args.epochs || "?";
  const done = rows.length ? rows[rows.length - 1].epoch : 0;
  const finished = d.timing.length && d.timing[d.timing.length - 1].end_epoch === args.epochs;
  const progress = finished ? +target : last ? last.epoch_progress : done;
  const best = rows.filter(r => r.is_best).pop();
  const age = Date.now() / 1000 - d.updated;
  const live = age < 120 && !finished;
  let eta = null;
  if (!finished && last && last.elapsed > 0 && progress > 0) {
    // Rows of the current process only: elapsed restarts after a resume.
    let i = d.steps.length - 1;
    while (i > 0 && d.steps[i - 1].elapsed < d.steps[i].elapsed) i--;
    const s0 = d.steps[i];
    const rate = (last.epoch_progress - s0.epoch_progress) / Math.max(1e-9, last.elapsed - s0.elapsed);
    if (rate > 0) eta = (target - progress) / rate;
  }
  const tile = (label, value, note = "", extra = "") => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div><div class="note">${note}</div>${extra}</div>`;
  const ood = d.probe.length ? d.probe[d.probe.length - 1] : null;
  const oodName = ood ? Object.keys(ood.sets)[1] : null;
  const atTrain = (set, row) => set.graph_acc[Math.min(set.graph_acc.length, row.train_iters || set.graph_acc.length) - 1];
  box.innerHTML = [
    tile(`<span class="live ${live ? "on" : ""}"></span>Status`, finished ? "Finished" : live ? "Training" : "Idle",
         `updated ${dur(age)} ago`),
    tile("Epoch", `${finished ? target : last ? last.epoch : done + 1} / ${target}`,
         last && !finished ? `batch ${last.batch} / ${last.batches_per_epoch}` : "",
         `<div class="bar"><div style="width:${Math.min(100, 100 * progress / (+target || 1)).toFixed(1)}%"></div></div>`),
    tile("ETA", finished ? "–" : dur(eta), last ? `${dur(last.elapsed)} elapsed this session` : ""),
    tile("Best val graph acc", best ? pct(best.val_metrics.graph_acc) : "–", best ? `epoch ${best.epoch}` : ""),
    tile(oodName ? `Probe ${oodName} graph acc` : "Probe", ood && oodName ? pct(atTrain(ood.sets[oodName], ood)) : "–",
         ood ? `epoch ${ood.epoch}, ${ood.train_iters} iterations` : "enable with --probe-every"),
    tile("Loss", last ? fmt(last.loss, 4) : rows.length ? fmt(rows[rows.length - 1].loss, 4) : "–", last ? `lr ${last.lr.toExponential(2)}` : ""),
    tile("Throughput", last && last.graphs_per_second ? fmt(last.graphs_per_second, 3) : "–", "graphs / s (training)"),
    tile("GPU memory", last && last.gpu_peak_mem_gb !== undefined ? last.gpu_peak_mem_gb.toFixed(2) + " GB" : "–",
         last && last.gpu_mem_gb !== undefined ? `peak; ${last.gpu_mem_gb.toFixed(2)} GB now` : "CPU or not logged"),
  ].join("");
}

function renderProbe(d) {
  const ids = ["c-ood", "c-ood-extra", "c-iter", "c-change", "c-res", "c-conv"];
  if (!d || !d.probe.length) {
    for (const id of ids) chart($(id), { title: { "c-ood": "Graph accuracy by graph size", "c-iter": "Accuracy vs. loop iteration" }[id] || "Probe",
      series: [], empty: "No probe.jsonl yet (written after each epoch with --probe-every)" });
    $("probe-note").textContent = ""; return;
  }
  const rows = d.probe, names = Object.keys(rows[0].sets);
  const trainIters = rows[rows.length - 1].train_iters, maxIter = rows[rows.length - 1].max_iter;
  $("probe-note").textContent = `· ${d.name} · fresh fixed graphs (${rows[0].sets[names[0]].graphs} per size), never used for selection`;
  const at = (set, t) => set.graph_acc[Math.min(t, set.graph_acc.length) - 1];
  chart($("c-ood"), { title: `Graph accuracy by graph size at ${trainIters} iterations`, note: "training loop length",
    series: names.map((n, i) => ({ name: n.replace("n", "n = "), color: color(i), points: rows.map(r => [r.epoch, r.sets[n] ? at(r.sets[n], r.train_iters) : null]) })),
    xLabel: "epoch", xName: "epoch", xInt: true, fmtY: pct, fmtTip: pct, yMin: 0, yMax: 1 });
  chart($("c-ood-extra"), { title: `Graph accuracy by graph size at ${maxIter} iterations`, note: "extra test-time iterations; compare with the chart to the left",
    series: names.map((n, i) => ({ name: n.replace("n", "n = "), color: color(i), points: rows.map(r => [r.epoch, r.sets[n] ? at(r.sets[n], r.max_iter) : null]) })),
    xLabel: "epoch", xName: "epoch", xInt: true, fmtY: pct, fmtTip: pct, yMin: 0, yMax: 1 });

  const epochs = rows.map(r => r.epoch);
  if (state.probeEpoch === null || !epochs.includes(state.probeEpoch) || state.followLatest) state.probeEpoch = epochs[epochs.length - 1];
  const row = rows.find(r => r.epoch === state.probeEpoch);
  const slider = document.createElement("div"); slider.className = "slider";
  slider.innerHTML = `<span>epoch ${row.epoch}</span>`;
  const input = document.createElement("input"); input.type = "range"; input.min = 0; input.max = epochs.length - 1; input.value = epochs.indexOf(row.epoch);
  input.setAttribute("aria-label", "Probe epoch");
  input.addEventListener("input", () => { state.probeEpoch = epochs[+input.value]; state.followLatest = +input.value === epochs.length - 1; renderProbe(d); });
  slider.prepend(input);
  const perIter = (key, opts) => names.map((n, i) => ({ name: n.replace("n", "n = "), color: color(i),
    points: (row.sets[n] ? row.sets[n][key] : []).map((v, t) => [t + 1, v]).filter(p => !(opts && opts.skipFirst && p[0] === 1)) }));
  const common = { xLabel: "iteration", xName: "iteration", xInt: true, refX: row.train_iters, refXLabel: "train length" };
  chart($("c-iter"), { title: "Graph accuracy vs. loop iteration", note: `how predictions converge across iterations · epoch ${row.epoch}`,
    series: perIter("graph_acc"), ...common, fmtY: pct, fmtTip: pct, yMin: 0, yMax: 1, extra: slider });
  chart($("c-change"), { title: "Predecessors changed per iteration", note: "share of argmax predictions that differ from the previous iteration",
    series: perIter("changed", { skipFirst: true }), ...common, fmtY: pct, fmtTip: pct, yMin: 0 });
  chart($("c-res"), { title: "Fixed-point residual vs. iteration", note: "mean relative latent residual; halting threshold dashed",
    series: perIter("mean_residual"), ...common, log: true, refY: (d.run.config || {}).fp_thresh, refYLabel: "fp_thresh" });
  chart($("c-conv"), { title: "Converged graphs vs. iteration", note: "residual below the halting threshold",
    series: perIter("converged"), ...common, fmtY: pct, fmtTip: pct, yMin: 0, yMax: 1 });
}

function renderDetails(d) {
  const final = $("c-final"), cfg = $("c-config");
  if (!d) { final.innerHTML = cfg.innerHTML = ""; return; }
  const splits = d.metrics.filter(r => r.split);
  const keys = [["pred_acc", "pred acc", pct], ["graph_acc", "graph acc", pct], ["optimal_path_rate", "optimal paths", pct],
                ["mean_relative_path_excess", "rel. path excess", v => fmt(v)], ["mean_steps", "mean steps", v => fmt(v)]];
  const best = epochRows(d).filter(r => r.is_best).pop();
  const table = [];
  if (best) table.push(["val (best epoch " + best.epoch + ")", best.val_metrics]);
  for (const r of splits) table.push([r.split + " (best.pt)", r.eval_metrics]);
  final.innerHTML = `<div class="head"><h2>Held-out results</h2></div>` + (table.length
    ? `<table><tr><th>split</th>${keys.map(k => `<th class="num">${k[1]}</th>`).join("")}</tr>` +
      table.map(([name, m]) => `<tr><td>${name}</td>${keys.map(k => `<td class="num">${m && m[k[0]] !== undefined ? k[2](m[k[0]]) : "–"}</td>`).join("")}</tr>`).join("") + `</table>`
      + (splits.length ? "" : `<div class="sub" style="margin-top:6px">test and test_ood are evaluated once, after the last epoch.</div>`)
    : `<div class="empty">Appears after the first epoch</div>`);
  const a = d.run.args || {}, c = d.run.config || {};
  const items = [["data", a.data], ["device", a.device], ["epochs", a.epochs], ["batch size", a.batch_size],
    ["dim / pair dim", `${c.dim} / ${c.pair_dim}`], ["heads × layers", `${c.num_heads} × ${c.num_layers}`],
    ["loop iterations (train)", c.max_iter], ["iterations per update", c.n_backwards], ["eval iterations", a.eval_max_iter || c.max_iter],
    ["lr / scheduler", `${a.lr} / ${a.lr_scheduler}`], ["EMA", a.ema || "off"], ["fresh graphs", a.fresh_train ? `yes, n ${a.train_n_min}–${a.train_n_max}` : "no"],
    ["iteration jitter", a.iter_jitter || 0], ["loss", a.loss], ["seed", a.seed], ["torch", d.run.torch_version]];
  cfg.innerHTML = `<div class="head"><h2>Configuration</h2><span class="sub">${d.name}</span></div><table>` +
    items.filter(([, v]) => v !== undefined).map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("") + `</table>`;
}

// ---------- wiring ----------
$("refresh").addEventListener("change", () => { store.set("refresh", $("refresh").value); schedule(); });
for (const id of ["smooth", "logloss"]) $(id).addEventListener("change", () => { store.set(id, $(id).checked); render(); });
$("theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark"; store.set("theme", document.documentElement.dataset.theme); render();
});
(() => {
  const theme = store.get("theme", null); if (theme) document.documentElement.dataset.theme = theme;
  $("refresh").value = store.get("refresh", "5000");
  for (const id of ["smooth", "logloss"]) $(id).checked = store.get(id, true);
  state.followLatest = true;
  let resize; addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(render, 150); });
  tick(); schedule();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
