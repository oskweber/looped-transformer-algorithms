"""Generate the Slides-type deck files (project/...) with inline SVG charts from the probe results."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "root")
EX = json.load(open(os.path.join(HERE, "example.json")))

INK = "#14213D"; SOFT = "#4A5568"; MUTED = "#6B7385"; BG = "#FBFBF8"; BG2 = "#EEF1F5"
BLUE = "#2F6FDB"; ORANGE = "#C8701E"; GRAY = "#8D99AE"; GRID = "#D9DEE7"
FONT = "Inter, Arial, sans-serif"
HEAD = "'Space Grotesk', Arial, sans-serif"


def sset(d, name):
    return next(s for s in d["sets"] if s["set"].startswith(name))


# ---------------------------------------------------------------- svg helpers
def svg(w, h, body, label):
    return (f'<svg aria-label="{label}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="{FONT}">{body}</svg>')


def text(x, y, s, size=24, fill=SOFT, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{s}</text>')


def line_chart(w, h, series, xs, xlabel, ylabel, ymin, ymax, yticks, xticks=None, refs=(), fmt="{:g}",
               label="chart", legend_right=True, R=210):
    L, T, B = 110, 30, 100
    pw, ph = w - L - R, h - T - B
    X = lambda x: L + (x - xs[0]) / (xs[-1] - xs[0]) * pw
    Y = lambda y: T + (1 - (y - ymin) / (ymax - ymin)) * ph
    out = []
    for t in yticks:
        out.append(f'<line x1="{L}" x2="{L+pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(L - 14, Y(t) + 8, fmt.format(t), anchor="end", fill=MUTED))
    for x in (xticks or xs):
        out.append(text(X(x), T + ph + 36, f"{x}", anchor="middle", fill=MUTED))
    out.append(f'<line x1="{L}" x2="{L+pw}" y1="{T+ph}" y2="{T+ph}" stroke="{MUTED}" stroke-width="1.5"/>')
    out.append(text(L + pw / 2, h - 16, xlabel, anchor="middle", fill=SOFT))
    out.append(text(24, T + ph / 2, ylabel, anchor="middle", fill=SOFT,
                    extra=f'transform="rotate(-90 24 {T+ph/2:.1f})"'))
    for (pts, color, dash, name) in refs:
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(b):.1f}" for i, (a, b) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}"/>')
        a, b = pts[len(pts) // 2]
        out.append(text(X(a) + 30, Y(b) + 40, name, size=24, fill=SOFT))
    for ser in series:
        pts, color, name = ser[:3]
        li, ldx, ldy = ser[3] if len(ser) > 3 else (-1, 16, 8)
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(b):.1f}" for i, (a, b) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>')
        for a, b in pts:
            out.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="7" fill="{color}" stroke="{BG}" stroke-width="2"/>')
        a, b = pts[li]
        out.append(text(X(a) + ldx, Y(b) + ldy, name, size=24, fill=INK, weight=600))
    return svg(w, h, "".join(out), label)


# ---------------------------------------------------------------- example graph
LET = {3: "S", 2: "A", 5: "B", 0: "C", 4: "T", 8: "D"}
POS = {3: (110, 230), 2: (370, 100), 5: (370, 370), 0: (620, 100), 4: (860, 230), 8: (860, 400)}
EDGES = [(i, j, w) for i, j, w in EX["edges"] if i in LET and j in LET and j != 3]


def graph_svg(highlight=(), cost=None, title=None, w=960, h=480, mini=False, label="example graph"):
    """highlight: list of (u, v) edges drawn bold; edges into T not highlighted are faint."""
    import math
    out = [f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{GRAY}"/></marker>'
           f'<marker id="ahb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>']
    hl = set(highlight)
    R = 34
    for i, j, wt in EDGES:
        (x1, y1), (x2, y2) = POS[i], POS[j]
        dx, dy = x2 - x1, y2 - y1; d = math.hypot(dx, dy)
        sx, sy = x1 + dx / d * R, y1 + dy / d * R
        ex, ey = x2 - dx / d * (R + 4), y2 - dy / d * (R + 4)
        # bend slightly so opposite edges don't overlap
        mx, my = (sx + ex) / 2 - dy / d * 18, (sy + ey) / 2 + dx / d * 18
        on = (i, j) in hl
        col = BLUE if on else "#B9C1CF"
        sw = 7 if on else 2.5
        mk = "ahb" if on else "ah"
        out.append(f'<path d="M{sx:.0f},{sy:.0f} Q{mx:.0f},{my:.0f} {ex:.0f},{ey:.0f}" fill="none" stroke="{col}" '
                   f'stroke-width="{sw}" marker-end="url(#{mk})"/>')
        lx, ly = (sx + 2 * mx + ex) / 4 - dy / d * 22, (sy + 2 * my + ey) / 4 + dx / d * 22
        if mini and not on:
            continue
        fs = 44 if mini else 24
        out.append(f'<rect x="{lx-fs*1.3:.0f}" y="{ly-fs*0.75:.0f}" width="{fs*2.6:.0f}" height="{fs*1.4:.0f}" rx="6" fill="{BG}" opacity="0.92"/>')
        out.append(text(lx, ly + fs/3, f"{wt:.2f}", size=fs, anchor="middle", fill=INK if on else MUTED, weight=600 if on else 400))
    for v, (x, y) in POS.items():
        fill = INK if v == 3 else (ORANGE if v == 4 else "#FFFFFF")
        tc = BG if v in (3, 4) else INK
        out.append(f'<circle cx="{x}" cy="{y}" r="{R}" fill="{fill}" stroke="{INK}" stroke-width="2.5"/>')
        out.append(text(x, y + (14 if mini else 10), LET[v], size=44 if mini else 30, anchor="middle", fill=tc, weight=700))
    if cost is not None:
        out.append(text(w / 2, h - 18, cost, size=30, anchor="middle", fill=INK, weight=600))
    return svg(w, h, "".join(out), label)


PATHS = {  # paths to T found by Bellman-Ford after k rounds
    1: ([(3, 4)], "S→T  cost 0.95"),
    2: ([(3, 2), (2, 4)], "S→A→T  cost 0.56"),
    3: ([(3, 2), (2, 0), (0, 4)], "S→A→C→T  cost 0.35"),
}
TREE = [(3, 2), (3, 5), (2, 0), (0, 4), (0, 8)]


def mini_graph(edges, cap, w=520, h=300, label="graph"):
    """Scaled-down copy of the example graph, for three-across panels."""
    inner = graph_svg(edges, None, w=960, h=480, mini=True, label=label)
    inner = inner.replace('<svg ', f'<svg ', 1)
    body = inner[inner.index('>') + 1: inner.rindex('</svg>')]
    s = 0.54
    return svg(w, h, f'<g transform="translate(0,-30) scale({s})">{body}</g>' +
               text(w / 2, h - 12, cap, size=26, anchor="middle", fill=INK, weight=600), label)


# ---------------------------------------------------------------- charts
VD = os.path.join(HERE, "..", "variants")
SEEDS = [0, 1, 2]
V = {k: [json.load(open(os.path.join(VD, f"{k}_seed{i}.json"))) for i in SEEDS] for k in ("base", "deep")}
PV = {k: [json.load(open(os.path.join(VD, f"pairs_{k}_seed{i}.json"))) for i in SEEDS] for k in ("base", "deep")}
P2 = {k: [json.load(open(os.path.join(VD, f"probe2_{k}_seed{i}.json"))) for i in SEEDS] for k in ("base", "deep")}
VCOL = {"base": BLUE, "deep": ORANGE}
VNAME = {"base": "Base (1 layer)", "deep": "Deep (2 layers)"}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def heat_vals(var):
    ips = [sset(d, "sparse")["intermediate_pred"] for d in V[var]]
    return {k: [mean(ip["match_bf_k_by_iter"][k][c] for ip in ips) for c in range(7)] for k in ["2", "3", "4", "5", "6", "7"]}


def heatmap(var):
    hv = heat_vals(var)
    ks = ["2", "3", "4", "5", "6", "7"]
    w, h = 816, 520
    L, T, cw, ch = 150, 56, 92, 64
    out = [text(L + 3.5 * cw, 32, VNAME[var], size=28, anchor="middle", fill=INK, weight=700)]
    for r, k in enumerate(ks):
        vals = hv[k]
        y = T + r * ch
        out.append(text(L - 16, y + ch / 2 + 9, f"round {k}", anchor="end", fill=INK, weight=600))
        for c, v in enumerate(vals):
            x = L + c * cw
            t = min(v / 0.7, 1)
            c0, c1 = (0xEE, 0xF3, 0xFC), (0x1C, 0x46, 0x9E)
            col = "#%02X%02X%02X" % tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))
            out.append(f'<rect x="{x+2}" y="{y+2}" width="{cw-4}" height="{ch-4}" rx="6" fill="{col}"/>')
            peak = v == max(vals)
            out.append(text(x + cw / 2, y + ch / 2 + 9, f"{round(v*100)}%", size=24,
                            anchor="middle", fill=BG if t > 0.5 else INK, weight=700 if peak else 400))
    for c in range(7):
        out.append(text(L + c * cw + cw / 2, T + 6 * ch + 36, f"{c+1}", anchor="middle", fill=MUTED))
    out.append(text(L + 3.5 * cw, T + 6 * ch + 76, "Model loop iteration", anchor="middle", fill=SOFT))
    return svg(w, h, "".join(out), f"Heatmap for the {VNAME[var]} model: share of cases where it holds Bellman-Ford's round-k detour, by iteration")


def depth_chart():
    rows = []
    for var in ("base", "deep"):
        gs = [sset(d, "sparse")["graph_settle_by_depth"] for d in V[var]]
        ks = sorted(set.intersection(*[set(g) for g in gs]), key=int)
        rows.append(([(int(k), mean(g[k][0] for g in gs)) for k in ks], VCOL[var], VNAME[var]))
    refs = [([(1, 0), (5.5, 4.5), (10, 9)], GRAY, "6 3", ""),
            ([(1, 0.5), (5.5, 2.75), (10, 5)], GRAY, "6 3", "")]
    return line_chart(1664, 500, rows, list(range(1, 11)), "Hop depth of the graph (edges on its longest shortest route)",
                      "Iteration the whole tree is right", 0, 10, [0, 2, 4, 6, 8, 10], refs=refs, R=260,
                      label="Iteration at which the whole graph is solved, by hop depth, base and deep")


def probe_chart(var):
    f = 1 if var == "base" else 2
    rows = [[r for r in P2[var][i] if r["iter"] <= 6] for i in range(3)]
    its = [r["iter"] for r in rows[0]]
    bf = [(it, mean(rows[i][j][f"R2_bf_k{f}"] for i in range(3))) for j, it in enumerate(its)]
    tr = [(it, mean(rows[i][j][f"R2_true_k{f}set"] for i in range(3))) for j, it in enumerate(its)]
    kl = "k = iteration" if f == 1 else "k = 2 × iteration"
    return line_chart(816, 450, [(bf, ORANGE, "Bellman-Ford, k rounds", (0, -10, -26)), (tr, BLUE, "True distance", (1, 10, 40))],
                      its, f"Loop iteration ({kl})", "Probe fit (R²)", 0.92, 1.0, [0.92, 0.94, 0.96, 0.98, 1.0],
                      fmt="{:.2f}", R=40, label=f"Probe R squared for the {VNAME[var]} model")


def acc_chart():
    rows = []
    for var, lab in (("base", (1, 24, 44)), ("deep", (1, 24, -16))):
        accs = [sset(d, "sparse")["pred_acc_by_iter"][:12] for d in V[var]]
        rows.append(([(i + 1, 100 * mean(a[i] for a in accs)) for i in range(12)], VCOL[var], VNAME[var], lab))
    return line_chart(820, 520, rows, list(range(1, 13)), "Loop iteration", "Correct predecessors (%)",
                      75, 100, [75, 80, 85, 90, 95, 100], xticks=[1, 4, 8, 12],
                      label="Predecessor accuracy by loop iteration, base and deep")


def pooled(var, setname):
    ds = [p[setname] for p in PV[var]]
    n = sum(d["worked_pairs"] for d in ds)
    out = {"worked_pairs": n}
    for k in ("worked_bf_first", "worked_same", "worked_dijkstra_first"):
        out[k] = sum(d[k] * d["worked_pairs"] for d in ds) / n
    return out


def pair_chart():
    rows = [(VNAME["base"], "20–32 vertices", pooled("base", "sparse")), (VNAME["deep"], "20–32 vertices", pooled("deep", "sparse")),
            (VNAME["base"], "8–16 vertices", pooled("base", "in-dist")), (VNAME["deep"], "8–16 vertices", pooled("deep", "in-dist"))]
    segs = [("worked_bf_first", "Bellman-Ford’s order", ORANGE, BG), ("worked_same", "Same iteration", GRID, INK),
            ("worked_dijkstra_first", "Dijkstra’s order", "#5B6B86", BG)]
    w, h = 1664, 486
    L, T, bw, bh, gap = 360, 70, 1120, 68, 24
    out = []
    lx = L
    for _, nm, col, _ in segs:
        out.append(f'<rect x="{lx}" y="10" width="26" height="26" rx="4" fill="{col}"/>')
        out.append(text(lx + 38, 32, nm, fill=SOFT))
        lx += 38 + len(nm) * 14 + 60
    for i, (m, g, d) in enumerate(rows):
        y = T + i * (bh + gap) + (24 if i >= 2 else 0)
        out.append(text(L - 24, y + 32, m, anchor="end", fill=INK, weight=600))
        out.append(text(L - 24, y + 62, g, anchor="end", fill=MUTED))
        x = L
        for key, _, col, tc in segs:
            v = d[key]; ww = v * bw
            out.append(f'<rect x="{x+1:.1f}" y="{y}" width="{max(ww-2,0):.1f}" height="{bh}" rx="4" fill="{col}"/>')
            if v > 0.07:
                out.append(text(x + ww / 2, y + bh / 2 + 9, f"{round(v*100)}%", anchor="middle", fill=tc, weight=600))
            x += ww
        out.append(text(L + bw + 20, y + bh / 2 + 9, f"{d['worked_pairs']:,} pairs", fill=MUTED))
    return svg(w, h, "".join(out), "Stacked bars: share of disagreeing vertex pairs settled in Bellman-Ford order, same iteration, or Dijkstra order, base and deep")


def measure(id_, n, short, question, why, what, expect, notes="", ex_edges=(), ex_cap="", ex_text=""):
    return sec(id_, head(f"Result {n} · how we test it", question) + f"""
<div class="cards three measure">
<div class="card"><p class="tag">Why we measure it</p><p>{why}</p></div>
<div class="card"><p class="tag">What we measure</p><p>{what}</p></div>
<div class="card bfx"><p class="tag">If it is Bellman-Ford, we expect</p><p>{expect}</p></div>
</div>
<div class="example">
{mini_graph(list(ex_edges), ex_cap, w=520, h=250, label="Example graph: " + ex_cap)}
<div class="extext"><p class="tag">On the example graph</p><p>{ex_text}</p></div>
</div>
""", "alt", notes)


# ---------------------------------------------------------------- slides
def sec(id_, body, cls="", notes="", trans="fade"):
    n = f"<aside>{notes}</aside>" if notes else ""
    return f'<section id="{id_}" class="{cls}" data-transition="{trans}">\n{body}\n{n}\n</section>\n'


def head(eyebrow, title):
    return f'<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>'


SL = {}
SL["cover"] = sec("cover", f"""
<p class="eyebrow">ETH Deep Learning project · Looped transformers for shortest paths</p>
<h1>Does our looped transformer learn Bellman-Ford?</h1>
<p class="lead">We read the model’s answer after every loop iteration and compared it with two textbook algorithms.</p>
<p class="meta">Experiment of 10 December 2026 · base and deep versions, 3 training seeds each · no new training</p>
""", "dark", "Short version: yes, mostly. The model moves through the graph like Bellman-Ford, about one round per transformer layer, and it even repeats Bellman-Ford's temporary mistakes. Base (1 layer) does one round per iteration, deep (2 layers) about two.")

SL["task"] = sec("task", head("The task", "Find the cheapest route from one source to every vertex") + f"""
<div class="split">
<div class="col">
<p>The input is a directed graph with a cost on every edge, plus one <b>source</b> vertex.</p>
<p>For every other vertex the model names its <b>predecessor</b>: the vertex just before it on the cheapest route. Following predecessors back always leads to the source.</p>
<p>Together the predecessors form a <b>shortest-path tree</b> (blue).</p>
</div>
<div class="fig">{graph_svg(TREE, "Shortest-path tree from S", label="Example graph with its shortest-path tree")}</div>
</div>
""", "", "Example graph used throughout the talk: 6 reachable vertices, edges back into S left out for clarity. Costs are random between 0 and 1.")

SL["model"] = sec("model", head("The model", "One small transformer block, applied again and again") + f"""
<div class="split">
<div class="col">
<div class="flow">
<div class="box">Graph + source</div>
<p class="arrow">↓</p>
<div class="box">Encode vertices and vertex pairs</div>
<p class="arrow">↓</p>
<div class="box loop">Shared transformer block<br><span class="small">1 layer (base) or 2 layers (deep), repeated 16 times</span></div>
<p class="arrow">↓</p>
<div class="box">Decode a predecessor for each vertex</div>
</div>
<p class="note">Base: 13,537 parameters (the published model is base, seed 2). Deep: 24,529. The decoder works on any intermediate state, so we can ask for an answer after every iteration.</p>
</div>
<div class="fig">{acc_chart()}
<p class="caption">Answers improve with every loop; deep needs fewer loops (mean of 3 seeds, 20–32 vertices)</p></div>
</div>
""", "alt", "Looped transformer = FPRM-style fixed-point loop over relational transformer layers. Same training recipe for both versions (20 epochs, fresh 8-24 vertex graphs); only the number of layers in the block differs. Three seeds each.")

SL["versions"] = sec("versions", head("Two versions", "Does a second layer in the block mean a second Bellman-Ford round?") + """
<div class="cards three">
<div class="card"><h3>Base</h3><p><b>1 transformer layer</b> in the shared block, 13,537 parameters. The published model is base, seed 2.</p><p>98.1–98.9% of validation graphs fully solved.</p></div>
<div class="card"><h3>Deep</h3><p><b>2 transformer layers</b> in the shared block, 24,529 parameters. Same training recipe otherwise.</p><p>99.0–99.4% of validation graphs fully solved.</p></div>
<div class="card bfx"><h3>What we look for</h3><p>If each layer learns one Bellman-Ford step, deep should do <b>two rounds per iteration</b>: everything we measure should happen at about half the iteration number.</p></div>
</div>
<p class="source">Both versions trained 20 epochs on fresh graphs with 8–24 vertices, 3 seeds each (0, 1, 2). Every result shows both, averaged over seeds.</p>
""", "", "Validation = 1,000 graphs with 8-16 vertices. Deep also generalises better to large graphs (OOD mean 50-68% vs 33-52% for base).")

SL["candidates"] = sec("candidates", head("Two candidate algorithms", "Two textbook algorithms leave different footprints over time") + """
<div class="cards two">
<div class="card bf">
<h3>Bellman-Ford</h3>
<p>Every vertex repeatedly asks its in-neighbours: “Is there a cheaper route through you?”</p>
<p>After <b>k rounds</b> it knows the best route that uses <b>at most k edges</b>.</p>
<p class="pred">Footprint: answers settle in order of <b>edge count</b>. Along the way it holds cheap-looking detours that a later round replaces.</p>
</div>
<div class="card dj">
<h3>Dijkstra</h3>
<p>Always finalise the closest unfinished vertex next, then update its neighbours.</p>
<p>Vertices are settled in order of <b>distance from the source</b>, one at a time.</p>
<p class="pred">Footprint: answers settle in order of <b>distance rank</b>, whatever the edge count.</p>
</div>
</div>
""", "", "Both reach the same final tree, so the final answer can't tell them apart. Only the intermediate answers can.")

SL["bf-example"] = sec("bf-example", head("Bellman-Ford, step by step", "Each round finds routes with one more edge, so T’s answer changes twice") + f"""
<div class="panels">
<div class="panel"><p class="ptitle">After round 1</p>{mini_graph(PATHS[1][0], PATHS[1][1], label="Round 1: direct edge S to T, cost 0.95")}</div>
<div class="panel"><p class="ptitle">After round 2</p>{mini_graph(PATHS[2][0], PATHS[2][1], label="Round 2: S A T, cost 0.56")}</div>
<div class="panel"><p class="ptitle">After round 3</p>{mini_graph(PATHS[3][0], PATHS[3][1], label="Round 3: S A C T, cost 0.35, final")}</div>
</div>
<p class="lead">The route via A is a <b>temporary detour</b>: the cheapest with at most two edges, but not the cheapest overall.</p>
""", "alt", "Dijkstra can also hold A as a tentative predecessor for T, but the timing differs: it updates in order of distance (S, A, C, B, T), not in rounds of edges. The next results test the timing.")

SL["method"] = sec("method", head("What we did", "We read the model’s answer after every iteration") + """
<div class="cards three">
<div class="card"><p class="num">1</p><h3>Run the loop longer</h3><p>Normally the loop stops a graph once its state stops changing. We turned that off and ran every graph for exactly 24 iterations, so “iteration k” means the same for all of them.</p></div>
<div class="card"><p class="num">2</p><h3>Decode every step</h3><p>After each iteration every vertex has a hidden state (32 numbers). We feed it to the model’s own output head, as if the loop stopped there. The vertex it scores highest is the model’s current predecessor. Formal version: next slide.</p></div>
<div class="card"><p class="num">3</p><h3>Compare</h3><p>Match against Bellman-Ford after k rounds, against Dijkstra order, and against hop depth.</p></div>
</div>
<table>
<tr><th>Models</th><th>Test graphs (fresh, directed, random)</th></tr>
<tr><td>Base (1 layer per iteration, includes the published model) and deep (2 layers per iteration), 3 training seeds each</td><td>1,500 graphs like training (8–16 vertices) and 800 larger, sparser ones (20–32 vertices, up to 10 edges deep)</td></tr>
</table>
""", "", "No model was trained for this. Script: bf_probe/bf_probe.py; it runs on any checkpoint in a few minutes on CPU.")

# model vs BF example: two rows
rowbf = "".join(f'<div class="panel"><p class="ptitle">Bellman-Ford, round {k}</p>{mini_graph(PATHS[k][0], PATHS[k][1], w=520, h=280, label=f"Bellman-Ford round {k}")}</div>' for k in (1, 2, 3))
mp = [EX["model_pred"][t][4] for t in range(3)]  # model pred of T (vertex 4) at iterations 1..3
mpaths = {2: PATHS[2][0], 0: PATHS[3][0]}
rowm = ('<div class="panel empty"><p class="ptitle">Model</p><p class="small">no matching step: iteration 1 already does about two rounds</p></div>' +
        f'<div class="panel"><p class="ptitle">Model, iteration 1</p>{mini_graph(mpaths[mp[0]], "picks A as T’s predecessor", w=520, h=280, label="Model iteration 1 picks A")}</div>' +
        f'<div class="panel"><p class="ptitle">Model, iteration 2 onwards</p>{mini_graph(mpaths[mp[1]], "switches to C: correct", w=520, h=280, label="Model iteration 2 picks C")}</div>')

mpT = [LET[EX["model_pred"][t][4]] for t in range(8)]
SL["model-example"] = sec("model-example", head("The published (base) model on the same graph", "The model takes the same detour, one step earlier") + f"""
<div class="panels">{rowbf}</div>
<div class="panels">{rowm}</div>
""", "alt", f"Model's predecessor for T at iterations 1 to 8: {', '.join(mpT)}. It holds the two-edge detour through A at iteration 1, then switches to the true route through C. A model that simply knew the answer would have no reason to pick A.")

SL["fingerprint"] = sec("fingerprint", head("Result 1 · the fingerprint", "Both versions repeat Bellman-Ford’s detours on schedule; deep runs twice as fast") + f"""
<div class="panels">{heatmap("base")}{heatmap("deep")}</div>
<p class="source">Each cell: share of cases (vertex, round k) where Bellman-Ford holds a temporary detour and the model picks that same predecessor at that iteration. Mean of 3 seeds, 800 graphs with 20–32 vertices (about 3,000 cases). Bold: each row’s peak.</p>
""", "", "Read along a row. Base: the detour of round k peaks at iteration k-1, a diagonal with slope 1. Deep: it peaks at about iteration k/2, so the diagonal is twice as steep: two Bellman-Ford rounds per iteration, one per layer. Away from the peak, matches are low. Deep seed 2 shows the weakest pattern of the six models.")

SL["settle"] = sec("settle", head("Result 2 · which vertex is right first", "When the two orders disagree, base clearly follows Bellman-Ford’s; deep mostly ties") + f"""
<div class="fig wide">{pair_chart()}</div>
<p class="source">Pairs of vertices in one graph where one has fewer edges on its route but is farther away. Counted: vertices the model still had wrong after iteration 1. Pooled over 3 seeds. Deep often gets both right in the same iteration, since it does about two rounds per iteration; where it doesn’t, it leans to Bellman-Ford on the larger graphs (29% vs 12%) and is even on the small ones.</p>
""", "", "Read a bar: of all disagreeing pairs, how often the model got the fewer-edges vertex right first (orange, Bellman-Ford), both in the same iteration (grey), or the closer vertex first (slate, Dijkstra). On the 20-32 vertex graphs, base gets the Bellman-Ford-first vertex first in most pairs and the Dijkstra-first vertex first in few; deep puts many pairs in the same iteration but still favours Bellman-Ford order. Over all vertices (not only those wrong at iteration 1) the split is closer to even, because most vertices are already right at iteration 1. Why restrict to vertices wrong at iteration 1: a vertex whose first guess is already right is right from iteration 1 whatever the algorithm, so it carries no timing information.")

SL["depth"] = sec("depth", head("Result 3 · timing per graph", "Deeper graphs need more iterations: base one per edge, deep one per two edges") + f"""
<div class="fig wide">{depth_chart()}</div>
<p class="source">Mean iteration at which every predecessor in the graph is right and stays right. Dashed grey lines: one iteration per edge of depth (upper) and per two edges (lower). Mean of 3 seeds per version; 800 graphs with 20–32 vertices; depths with at least 10 graphs.</p>
""", "", "Base follows the one-iteration-per-edge line (slightly under it: its first iteration does about two rounds). Deep follows the one-iteration-per-two-edges line. Spearman correlation of solve iteration with depth is 0.50-0.60 for all six models.")

SL["probe"] = sec("probe", head("Result 4 · inside the model", "Base hidden states track Bellman-Ford’s running distances; in deep the signal is weak") + f"""
<div class="panels"><div class="panel"><p class="ptitle">{VNAME["base"]}</p>{probe_chart("base")}</div><div class="panel"><p class="ptitle">{VNAME["deep"]}</p>{probe_chart("deep")}</div></div>
<p class="source">Linear probe from each vertex’s 32-number hidden state, 5-fold cross-validated, mean of 3 seeds, 20–32-vertex graphs. Bellman-Ford’s distance is taken after k rounds: k = iteration for base, k = 2 × iteration for deep. Deep: Bellman-Ford fits better only at iteration 2 (0.975 vs 0.967), then the lines meet.</p>
""", "alt", "Iteration 1 is left out: only direct neighbours of the source have a finite 1-round distance. Base: at iterations 2-4 the Bellman-Ford distance is predicted clearly better (about 0.98 vs 0.93-0.97), the same for all three seeds. Deep: after two rounds per iteration, the two targets differ for fewer vertices and the gap is small, so this test is inconclusive for deep.")

SL["formal"] = sec("formal", head("Formal setup", "What decoding and Bellman-Ford mean precisely") + """
<div class="formal">
<div class="frow"><p class="tag">The loop</p><p class="math">z⁽ᵗ⁾ = F<span class="sub">θ</span>(z⁽ᵗ⁻¹⁾; G, s),   z = (h, e),   h<span class="sub">v</span> ∈ ℝ³² per vertex, e<span class="sub">vu</span> ∈ ℝ⁸ per ordered pair,   t = 1, …, 24</p></div>
<div class="frow"><p class="tag">Decoding</p><p class="math">π̂<span class="sub">t</span>(v) = argmax<span class="sub">u ∈ V</span> g<span class="sub">θ</span>(h<span class="sub">v</span>⁽ᵗ⁾, h<span class="sub">u</span>⁽ᵗ⁾, e<span class="sub">vu</span>⁽ᵗ⁾)</p><p>g<span class="sub">θ</span> is the model’s own output head, a 2-layer ReLU network that scores every candidate predecessor u. It normally runs once, after the last iteration; we apply it after every t.</p></div>
<div class="frow"><p class="tag">Bellman-Ford</p><p class="math">d<span class="sub">0</span>(s) = 0, d<span class="sub">0</span>(v) = ∞;   d<span class="sub">k</span>(v) = min( d<span class="sub">k−1</span>(v), min<span class="sub">u</span> d<span class="sub">k−1</span>(u) + w(u, v) )</p><p>π<span class="sub">k</span>(v) is the minimising u (unchanged if nothing improves). d<span class="sub">k</span>(v) is the cheapest route with at most k edges.</p></div>
<div class="frow"><p class="tag">What we compare</p><p>π̂<span class="sub">t</span> against π<span class="sub">k</span> for each pair (t, k), and against the final tree π* = π<span class="sub">n−1</span>. A <b>detour</b> is a case π<span class="sub">k</span>(v) ≠ π*(v) with d<span class="sub">k</span>(v) &lt; ∞.</p></div>
</div>
""", "alt", "Synchronous (Jacobi) Bellman-Ford: all vertices update from round k-1 values at once, matching sssp_data.labels.bellman_ford_trace. F_theta is the shared block (1 or 2 relational transformer layers) plus the damped fixed-point update.")

SL["m1"] = measure("m1", 1, "detours", "Does the model make Bellman-Ford’s mistakes, on time?",
    "Every correct algorithm ends with the same tree, so the final answer can’t tell them apart. The mistakes along the way can: Bellman-Ford’s temporary detours are its fingerprint.",
    "For every vertex and every round k where Bellman-Ford holds a detour, we check whether the model picks that same predecessor after each of its iterations. About 3,000 such cases.",
    "Each detour shows up in the model at one specific iteration and is gone soon after: a diagonal in the table. Without Bellman-Ford, matches stay low everywhere.",
    "Next slide shows this case for the model, then the table over all cases.",
    PATHS[2][0], "S→A→T  cost 0.56", "After 2 rounds, Bellman-Ford’s best route to T goes through A (cost 0.56). That is a detour: the true route goes through C (0.35). We ask: does the model ever pick A for T, and at which iteration?")
SL["m2"] = measure("m2", 2, "order", "Which vertices does the model get right first?",
    "The two algorithms get vertices right in a different order. Bellman-Ford gets routes with few edges right first; Dijkstra gets the closest vertices right first.",
    "For each vertex: the first iteration from which the model’s predecessor is correct and never changes again. We compare pairs of vertices where the two algorithms’ orders disagree.",
    "The vertex with fewer edges is right earlier, even when it is farther away (B before C). Dijkstra would get C right first.",
    "On the example graph both B and C are already right at iteration 1, which is why we only count vertices the model still had wrong after iteration 1.",
    [(3, 5), (3, 2), (2, 0)], "B: 1 edge · C: 2 edges", "C is closer (0.08) but its route has 2 edges; B is farther (0.15) but has 1 edge. Bellman-Ford gets B right first, Dijkstra gets C right first.")
SL["m3"] = measure("m3", 3, "depth", "Do graphs with longer routes need more iterations?",
    "Bellman-Ford needs one round per edge on the graph’s longest shortest route (its hop depth), whatever the number of vertices.",
    "For each graph: the iteration from which every answer is right and stays right. We plot it against the graph’s hop depth.",
    "A steadily rising line: one extra iteration per extra edge if an iteration does one round; one per two edges if it does two.",
    "The model has every answer on the example graph right from iteration 2.",
    TREE, "Hop depth 3", "The longest shortest route, S→A→C→T, has 3 edges, so the hop depth is 3 and Bellman-Ford needs 3 rounds. Graph size doesn’t matter, only depth.")
SL["m4"] = measure("m4", 4, "probe", "Do the hidden states hold Bellman-Ford’s running distances?",
    "Predecessors are only the output. Bellman-Ford also keeps a distance estimate for every vertex that drops round by round, so we look inside the model.",
    "A linear read-out (a probe) from each vertex’s hidden state, fitted to (a) Bellman-Ford’s distance after as many rounds as the model has done and (b) the true distance. R² = 1 is a perfect fit.",
    "Early on, (a) fits better than (b). Once Bellman-Ford has converged the two targets are the same, so the scores meet.",
    "R squared is cross-validated over 5 folds, so it measures what the probe predicts on vertices it wasn't fitted to.",
    PATHS[2][0], "T after 2 rounds: 0.56", "After 2 rounds Bellman-Ford’s distance estimate for T is 0.56; the true distance is 0.35. The probe tries to read each number out of T’s hidden state after iteration 2.")

SL["verdict"] = sec("verdict", """
<p class="eyebrow">Verdict</p>
<h1>Yes, mostly: the loop runs Bellman-Ford, about one round per transformer layer.</h1>
<p class="lead">Base (1 layer) does one round per iteration, deep (2 layers) about two. Both repeat Bellman-Ford’s detours at the matching step, mostly get vertices right in Bellman-Ford’s order rather than Dijkstra’s, and need more iterations when routes have more edges.</p>
""", "accent", "All six models (two versions, three seeds each) show it. Adding a layer to the shared block adds about one Bellman-Ford round per iteration.")

SL["caveats"] = sec("caveats", head("Fine print", "Where it differs from textbook Bellman-Ford") + """
<div class="cards three">
<div class="card"><h3>It guesses early</h3><p>Textbook Bellman-Ford leaves unreached vertices empty. The model already picks a predecessor, and 74–90% of those guesses are right; the Bellman-Ford wave then overrides them briefly.</p></div>
<div class="card"><h3>Rounds don’t line up exactly</h3><p>Base iteration t matches Bellman-Ford round t + 1, so its first iteration does about two rounds. Deep matches about round 2t.</p></div>
<div class="card"><h3>Limited evidence</h3><p>Three training seeds per version; deep seed 2 shows a weaker pattern. Directed random graphs only, 800–1,500 graphs per test set.</p></div>
</div>
<p class="source">Reproduce: bf_probe/bf_probe.py &lt;repo&gt; &lt;weights.pt&gt; &lt;label&gt; · results in bf_probe/variants/</p>
""", "", "Natural next step: test on graph families where hops and distance disagree more strongly (e.g. long chains with cheap edges plus expensive shortcuts), and on more seeds.")

ORDER = ["cover", "task", "model", "versions", "candidates", "bf-example", "method", "formal", "m1", "model-example", "fingerprint",
         "m2", "settle", "m3", "depth", "m4", "probe", "verdict", "caveats"]

CSS = f"""
section {{ padding:128px; background:{BG}; color:{INK}; font-family:Inter, Arial, sans-serif; display:flex; flex-direction:column; gap:28px; }}
section.alt {{ background:{BG2}; }}
section.dark {{ background:{INK}; color:{BG}; justify-content:center; }}
section.accent {{ background:{BLUE}; color:{BG}; justify-content:center; }}
h1 {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:96px; line-height:1.05; font-weight:700; margin:0; }}
h2 {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:56px; line-height:1.1; font-weight:700; margin:0; color:{INK}; }}
h3 {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:36px; line-height:1.15; font-weight:700; margin:0; color:{INK}; }}
p {{ font-size:28px; line-height:1.4; margin:0; color:{SOFT}; }}
.eyebrow {{ font-size:24px; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; color:{BLUE}; }}
section.dark .eyebrow {{ color:#8FB3F2; }}
section.accent .eyebrow {{ color:#DCE7FB; }}
.lead {{ font-size:36px; line-height:1.35; color:{SOFT}; }}
section.dark .lead, section.accent .lead {{ color:#E3E8F2; max-width:1400px; }}
.meta {{ font-size:24px; color:#AEB8CC; }}
.split {{ display:flex; gap:64px; align-items:center; flex:1; }}
.split .col {{ flex:0 0 620px; display:flex; flex-direction:column; gap:24px; }}
.split .fig {{ flex:1; display:flex; flex-direction:column; align-items:center; gap:12px; }}
.split.even .fig {{ flex:1; }}
.fig.wide {{ display:flex; justify-content:center; }}
.caption {{ font-size:24px; color:{MUTED}; text-align:center; }}
.source {{ font-size:24px; color:{MUTED}; }}
.note {{ font-size:24px; color:{MUTED}; }}
.small {{ font-size:24px; color:{MUTED}; }}
.flow {{ display:flex; flex-direction:column; align-items:stretch; gap:4px; }}
.flow .box {{ font-size:28px; color:{INK}; background:{BG}; border:2px solid {GRAY}; border-radius:12px; padding:14px 24px; text-align:center; }}
.flow .box.loop {{ border:3px solid {BLUE}; background:#E3ECFB; font-weight:600; }}
.flow .arrow {{ font-size:28px; text-align:center; color:{MUTED}; line-height:1; }}
.cards {{ display:flex; gap:32px; }}
.card {{ flex:1; background:#FFFFFF; border:2px solid {GRID}; border-radius:16px; padding:40px; display:flex; flex-direction:column; gap:20px; }}
.card.bf {{ border-top:10px solid {ORANGE}; }}
.card.dj {{ border-top:10px solid {GRAY}; }}
.card .pred {{ color:{INK}; }}
.card .num {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:56px; font-weight:700; color:{BLUE}; line-height:1; }}
.panels {{ display:flex; gap:32px; justify-content:space-between; }}
.panel {{ flex:1; display:flex; flex-direction:column; align-items:center; gap:4px; }}
.panel.empty {{ justify-content:center; text-align:center; padding:0 40px; }}
.ptitle {{ font-size:28px; font-weight:600; color:{INK}; }}
table {{ border-collapse:collapse; width:100%; }}
th {{ font-size:24px; text-align:left; color:{MUTED}; font-weight:600; padding:12px 20px 12px 0; border-bottom:2px solid {GRID}; }}
.measure .card {{ gap:12px; padding:32px; }}
.formal {{ display:flex; flex-direction:column; gap:16px; }}
.frow {{ display:flex; flex-direction:column; gap:6px; background:#FFFFFF; border:2px solid {GRID}; border-radius:16px; padding:14px 32px; }}
.math {{ font-family:'STIX Two Text', 'Cambria Math', Georgia, serif; font-size:32px; color:{INK}; font-style:italic; }}
.sub {{ font-size:24px; }}
.example {{ display:flex; gap:48px; align-items:center; background:#FFFFFF; border:2px solid {GRID}; border-radius:16px; padding:8px 40px; }}
.extext {{ flex:1; display:flex; flex-direction:column; gap:12px; }}
.extext p {{ color:{INK}; }}
.card.bfx {{ border-top:10px solid {ORANGE}; }}
.tag {{ font-size:24px; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; color:{BLUE}; }}
.card.bfx .tag {{ color:#9A520F; }}
.measure p {{ color:{INK}; }}
.measure .tag {{ color:{BLUE}; }}
td {{ font-size:28px; color:{INK}; padding:16px 20px 0 0; vertical-align:top; }}
"""

DECK = {
    "v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-10T11:30:00Z"}, "lists": "css",
    "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "Does the looped transformer learn Bellman-Ford?",
    "order": ORDER, "cover": "cover",
    "sections": {
        "s1": {"description": "The task, the model, and the two algorithms we compare it with.", "start": "cover"},
        "s2": {"description": "How the experiment reads the model's answer after every iteration.", "start": "method"},
        "s3": {"description": "Four results: detours, per-vertex timing, per-graph timing, hidden distances.", "start": "m1"},
        "s4": {"description": "Verdict and caveats.", "start": "verdict"},
    },
    "faces": {
        "space-grotesk": {"family": "Space Grotesk", "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&display=swap"},
        "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"},
    },
    "designSystems": [],
}

os.makedirs(os.path.join(ROOT, "project", "slides"), exist_ok=True)
json.dump(DECK, open(os.path.join(ROOT, "project", "deck.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open(os.path.join(ROOT, "project", "deck.css"), "w", encoding="utf-8").write(CSS)
for k in ORDER:
    open(os.path.join(ROOT, "project", "slides", f"{k}.html"), "w", encoding="utf-8").write(SL[k])
    print(k, len(SL[k].encode()))
# preview page
html = ["<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap'>",
        f"<style>body{{margin:0;background:#888}} section{{width:1920px;height:1080px;box-sizing:border-box;margin:0 0 20px 0;overflow:hidden;position:relative}} aside{{display:none}} {CSS}</style></head><body>"]
html += [SL[k] for k in ORDER]
open(os.path.join(HERE, "preview.html"), "w", encoding="utf-8").write("".join(html) + "</body></html>")
