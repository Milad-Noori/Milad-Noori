"""Generate animated dark and light SVG banners for an AI & Backend Engineer profile.

Runs two deterministic NumPy simulations and exports pure SMIL-animated SVGs (no JS):
1. Left panel  - 2D ill-conditioned curved-valley optimization: Adam vs. SGD.
2. Right panel - Discrete-event ML inference backend: single-request vs. dynamic
                 micro-batching under Poisson request arrivals.

Usage:
    python banner.py
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np


THEMES = {
    "dark": {
        "bg": "#0D1117",
        "panel": "#111827",
        "subpanel": "#0F1623",
        "border": "#1F2937",
        "border_soft": "#1E293B",
        "contour": "#263449",
        "contour_hi": "#334155",
        "text_main": "#F1F5F9",
        "text_sub": "#CBD5E1",
        "text_muted": "#94A3B8",
        "adam": "#38BDF8",
        "adam_soft": "rgba(56, 189, 248, 0.22)",
        "sgd": "#F59E0B",
        "sgd_soft": "rgba(245, 158, 11, 0.22)",
        "ok": "#34D399",
        "ok_soft": "rgba(52, 211, 153, 0.16)",
        "accent": "#A78BFA",
        "pill_bg": "#161B22",
        "node_bg": "#162032",
        "wire": "#334155",
        "bar_bg": "#1E293B",
    },
    "light": {
        "bg": "#F8F5EF",
        "panel": "#FDFBF7",
        "subpanel": "#F5F0E6",
        "border": "#E2DDD5",
        "border_soft": "#EAE4DA",
        "contour": "#E2D9CC",
        "contour_hi": "#CFC3B2",
        "text_main": "#0F172A",
        "text_sub": "#334155",
        "text_muted": "#64748B",
        "adam": "#2563EB",
        "adam_soft": "rgba(37, 99, 235, 0.16)",
        "sgd": "#D97706",
        "sgd_soft": "rgba(217, 119, 6, 0.16)",
        "ok": "#059669",
        "ok_soft": "rgba(5, 150, 105, 0.12)",
        "accent": "#7C3AED",
        "pill_bg": "#EFEAE1",
        "node_bg": "#FFFFFF",
        "wire": "#CBD5E1",
        "bar_bg": "#E7E1D6",
    },
}


# ---------------------------------------------------------------------------
# Simulation 1: Ill-conditioned curved-valley optimization (Adam vs. SGD)
# ---------------------------------------------------------------------------

TARGET_X = 1.55
TARGET_Y = 0.34 * math.sin(1.25 * TARGET_X)


def loss_fn(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    ridge = y - 0.34 * np.sin(1.25 * x)
    return 0.06 * (x - TARGET_X) ** 2 + 5.20 * ridge ** 2


def grad_fn(x: float, y: float) -> tuple[float, float]:
    ridge = y - 0.34 * np.sin(1.25 * x)
    dridge_dx = -0.34 * 1.25 * math.cos(1.25 * x)
    gx = 0.12 * (x - TARGET_X) + 10.40 * ridge * dridge_dx
    gy = 10.40 * ridge
    return gx, gy


def simulate_optimization(n_steps: int = 90) -> dict:
    # Start cleanly inside the canvas with full margin on all sides
    start = np.array([-1.85, 0.56], dtype=float)

    # Plain SGD near its high-curvature stability ceiling
    sgd_lr = 0.155
    p_sgd = start.copy()
    sgd_path = [p_sgd.copy()]
    sgd_loss = [float(loss_fn(p_sgd[0], p_sgd[1]))]
    for _ in range(n_steps):
        gx, gy = grad_fn(p_sgd[0], p_sgd[1])
        p_sgd = p_sgd - sgd_lr * np.array([gx, gy])
        sgd_path.append(p_sgd.copy())
        sgd_loss.append(float(loss_fn(p_sgd[0], p_sgd[1])))

    # Adam: per-parameter second-moment scaling handles the ~85:1 curvature ratio
    adam_lr = 0.22
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    p_adam = start.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    adam_path = [p_adam.copy()]
    adam_loss = [float(loss_fn(p_adam[0], p_adam[1]))]
    for t in range(1, n_steps + 1):
        g = np.array(grad_fn(p_adam[0], p_adam[1]))
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g ** 2)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        p_adam = p_adam - adam_lr * m_hat / (np.sqrt(v_hat) + eps)
        adam_path.append(p_adam.copy())
        adam_loss.append(float(loss_fn(p_adam[0], p_adam[1])))

    tol = 0.02
    adam_conv = next((i for i, l in enumerate(adam_loss) if l < tol), None)
    sgd_conv = next((i for i, l in enumerate(sgd_loss) if l < tol), None)

    return {
        "n_steps": n_steps,
        "sgd_path": np.array(sgd_path),
        "adam_path": np.array(adam_path),
        "sgd_loss": np.array(sgd_loss),
        "adam_loss": np.array(adam_loss),
        "adam_conv": adam_conv,
        "sgd_conv": sgd_conv,
        "target": (TARGET_X, TARGET_Y),
    }


def extract_contour_segments(
    xs: np.ndarray, ys: np.ndarray, Z: np.ndarray, level: float
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Minimal marching-squares contour segment extractor (NumPy only)."""
    segments = []
    ny, nx = Z.shape
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = Z[j, i]
            v1 = Z[j, i + 1]
            v2 = Z[j + 1, i + 1]
            v3 = Z[j + 1, i]
            idx = (
                (1 if v0 >= level else 0)
                | (2 if v1 >= level else 0)
                | (4 if v2 >= level else 0)
                | (8 if v3 >= level else 0)
            )
            if idx == 0 or idx == 15:
                continue

            x0, x1 = float(xs[i]), float(xs[i + 1])
            y0, y1 = float(ys[j]), float(ys[j + 1])

            def interp(pa, pb, va, vb):
                denom = vb - va
                t = 0.5 if abs(denom) < 1e-12 else (level - va) / denom
                t = max(0.0, min(1.0, float(t)))
                return (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]))

            edges = {}
            if (idx & 1) != ((idx >> 1) & 1):
                edges[0] = interp((x0, y0), (x1, y0), v0, v1)
            if ((idx >> 1) & 1) != ((idx >> 2) & 1):
                edges[1] = interp((x1, y0), (x1, y1), v1, v2)
            if ((idx >> 2) & 1) != ((idx >> 3) & 1):
                edges[2] = interp((x1, y1), (x0, y1), v2, v3)
            if ((idx >> 3) & 1) != (idx & 1):
                edges[3] = interp((x0, y1), (x0, y0), v3, v0)

            pts = list(edges.values())
            if len(pts) == 2:
                segments.append((pts[0], pts[1]))
            elif len(pts) == 4:
                segments.append((pts[0], pts[1]))
                segments.append((pts[2], pts[3]))
    return segments


# ---------------------------------------------------------------------------
# Simulation 2: ML Inference Backend (Single-request vs. Dynamic Batching)
# ---------------------------------------------------------------------------

def simulate_inference_backend(
    n_requests: int = 800,
    arrival_rate_rps: float = 40.0,
    base_ms: float = 18.0,
    per_item_ms: float = 4.2,
    max_batch: int = 4,
    max_wait_ms: float = 10.0,
    seed: int = 42,
) -> dict:
    """Discrete-event simulation of single-item vs. dynamic-batch ML inference."""
    rng = np.random.default_rng(seed)
    inter_arrivals_ms = rng.exponential(1000.0 / arrival_rate_rps, size=n_requests)
    arrivals = np.cumsum(inter_arrivals_ms)

    # 1) Single-request worker (B = 1)
    single_lat = np.zeros(n_requests)
    worker_free = 0.0
    service_single = base_ms + per_item_ms
    for i, arr in enumerate(arrivals):
        start = max(arr, worker_free)
        finish = start + service_single
        single_lat[i] = finish - arr
        worker_free = finish

    # 2) Dynamic micro-batching worker (B <= max_batch, wait <= max_wait_ms)
    batch_lat = np.zeros(n_requests)
    worker_free = 0.0
    i = 0
    batch_sizes = []
    while i < n_requests:
        first_arr = arrivals[i]
        ready_time = max(first_arr, worker_free)
        deadline = first_arr + max_wait_ms if ready_time <= first_arr else ready_time
        j = i + 1
        while j < n_requests and (j - i) < max_batch and arrivals[j] <= deadline:
            j += 1
        bsz = j - i
        batch_sizes.append(bsz)
        batch_start = max(ready_time, arrivals[j - 1])
        service_time = base_ms + per_item_ms * bsz
        finish = batch_start + service_time
        for k in range(i, j):
            batch_lat[k] = finish - arrivals[k]
        worker_free = finish
        i = j

    s_steady = single_lat[100:]
    b_steady = batch_lat[100:]

    s_p50, s_p95 = float(np.percentile(s_steady, 50)), float(np.percentile(s_steady, 95))
    b_p50, b_p95 = float(np.percentile(b_steady, 50)), float(np.percentile(b_steady, 95))
    p95_drop_pct = (1.0 - b_p95 / s_p95) * 100.0
    avg_batch = float(np.mean(batch_sizes))

    return {
        "rps": arrival_rate_rps,
        "base_ms": base_ms,
        "per_item_ms": per_item_ms,
        "max_batch": max_batch,
        "max_wait_ms": max_wait_ms,
        "single_p50": s_p50,
        "single_p95": s_p95,
        "batch_p50": b_p50,
        "batch_p95": b_p95,
        "p95_drop_pct": p95_drop_pct,
        "avg_batch": avg_batch,
    }


# ---------------------------------------------------------------------------
# SVG Builder
# ---------------------------------------------------------------------------

def build_svg(opt: dict, srv: dict, theme_name: str = "dark") -> str:
    c = THEMES[theme_name]
    W, H = 960, 292
    font_mono = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

    # Left panel (Optimization)
    lx, ly, lw, lh = 26, 52, 442, 200
    plot_x, plot_y, plot_w, plot_h = lx + 14, ly + 32, lw - 28, lh - 46

    x_min, x_max = -2.85, 2.20
    y_min, y_max = -1.25, 1.25

    def mx(x: float) -> float:
        return plot_x + (x - x_min) / (x_max - x_min) * plot_w

    def my(y: float) -> float:
        return plot_y + (y_max - y) / (y_max - y_min) * plot_h

    xs = np.linspace(x_min, x_max, 64)
    ys = np.linspace(y_min, y_max, 42)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = loss_fn(XX, YY)

    contour_levels = [0.05, 0.22, 0.60, 1.35, 2.60, 4.50, 7.20]
    contour_svg = []
    for lv_idx, lv in enumerate(contour_levels):
        segs = extract_contour_segments(xs, ys, ZZ, lv)
        if not segs:
            continue
        stroke = c["contour_hi"] if lv_idx <= 1 else c["contour"]
        sw = "1.1" if lv_idx <= 1 else "0.85"
        d_parts = []
        for (ax0, ay0), (bx0, by0) in segs:
            d_parts.append(f"M{mx(ax0):.1f} {my(ay0):.1f}L{mx(bx0):.1f} {my(by0):.1f}")
        contour_svg.append(
            f'<path d="{"".join(d_parts)}" fill="none" stroke="{stroke}" stroke-width="{sw}" />'
        )

    adam_p = opt["adam_path"]
    sgd_p = opt["sgd_path"]
    n_steps = opt["n_steps"]

    adam_pts = " ".join(f"{mx(p[0]):.1f},{my(p[1]):.1f}" for p in adam_p)
    sgd_pts = " ".join(f"{mx(p[0]):.1f},{my(p[1]):.1f}" for p in sgd_p)

    hold = 16
    idxs = list(range(n_steps + 1)) + [n_steps] * hold
    total_f = len(idxs) - 1
    kt_opt = ";".join(f"{i / total_f:.4f}" for i in range(total_f + 1))
    adam_cx = ";".join(f"{mx(adam_p[i][0]):.1f}" for i in idxs)
    adam_cy = ";".join(f"{my(adam_p[i][1]):.1f}" for i in idxs)
    sgd_cx = ";".join(f"{mx(sgd_p[i][0]):.1f}" for i in idxs)
    sgd_cy = ";".join(f"{my(sgd_p[i][1]):.1f}" for i in idxs)

    tx_px, ty_px = mx(opt["target"][0]), my(opt["target"][1])
    sx_px, sy_px = mx(adam_p[0][0]), my(adam_p[0][1])
    dur_opt = "9.5s"

    adam_conv_str = f"{opt['adam_conv']} steps" if opt["adam_conv"] is not None else f"&gt;{n_steps}"
    sgd_conv_str = f"{opt['sgd_conv']} steps" if opt["sgd_conv"] is not None else f"&gt;{n_steps}"

    # Right panel (Backend Inference Serving)
    rx, ry, rw, rh = 492, 52, 442, 200

    node_y = ry + 40
    node_h = 36
    nodes = [
        (rx + 16,  72, "API",     f"{srv['rps']:.0f} req/s", c["sgd"]),
        (rx + 110, 74, "QUEUE",   "async",                   c["accent"]),
        (rx + 206, 86, "BATCHER", f"B&lt;={srv['max_batch']} / {srv['max_wait_ms']:.0f}ms", c["adam"]),
        (rx + 314, 78, "MODEL",   "PyTorch",                 c["ok"]),
    ]
    out_x = rx + 414
    ym = node_y + node_h / 2

    wires_svg = []
    for k in range(len(nodes) - 1):
        x1 = nodes[k][0] + nodes[k][1]
        x2 = nodes[k + 1][0]
        wires_svg.append(
            f'<line x1="{x1}" y1="{ym:.1f}" x2="{x2}" y2="{ym:.1f}" stroke="{c["wire"]}" stroke-width="1.6" />'
        )
    last_end = nodes[-1][0] + nodes[-1][1]
    wires_svg.append(
        f'<line x1="{last_end}" y1="{ym:.1f}" x2="{out_x}" y2="{ym:.1f}" stroke="{c["wire"]}" stroke-width="1.6" />'
    )

    x_api_out = nodes[0][0] + nodes[0][1]
    x_q_in = nodes[1][0]
    x_q_out = nodes[1][0] + nodes[1][1]
    x_b_in = nodes[2][0]
    x_b_out = nodes[2][0] + nodes[2][1]
    x_m_in = nodes[3][0]
    x_m_out = nodes[3][0] + nodes[3][1]

    packets_svg = []
    for begin_s in ("0.0s", "0.7s", "1.4s"):
        b_val = float(begin_s[:-1])
        packets_svg.append(
            f'<circle cx="{x_api_out}" cy="{ym:.1f}" r="2.8" fill="{c["sgd"]}">'
            f'<animate attributeName="cx" values="{x_api_out};{x_q_in}" dur="2.1s" begin="{begin_s}" repeatCount="indefinite" />'
            f'<animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.15;0.85;1" dur="2.1s" begin="{begin_s}" repeatCount="indefinite" />'
            f"</circle>"
        )
        packets_svg.append(
            f'<circle cx="{x_q_out}" cy="{ym:.1f}" r="2.8" fill="{c["accent"]}">'
            f'<animate attributeName="cx" values="{x_q_out};{x_b_in}" dur="2.1s" begin="{b_val + 0.35:.2f}s" repeatCount="indefinite" />'
            f'<animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.15;0.85;1" dur="2.1s" begin="{b_val + 0.35:.2f}s" repeatCount="indefinite" />'
            f"</circle>"
        )

    packets_svg.append(
        f'<rect x="{x_b_out}" y="{ym - 3.5:.1f}" width="10" height="7" rx="3.5" fill="{c["adam"]}">'
        f'<animate attributeName="x" values="{x_b_out};{x_m_in - 10}" dur="2.1s" repeatCount="indefinite" />'
        f'<animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.15;0.85;1" dur="2.1s" repeatCount="indefinite" />'
        f"</rect>"
    )
    packets_svg.append(
        f'<circle cx="{x_m_out}" cy="{ym:.1f}" r="3.2" fill="{c["ok"]}">'
        f'<animate attributeName="cx" values="{x_m_out};{out_x}" dur="2.1s" begin="0.8s" repeatCount="indefinite" />'
        f'<animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.15;0.85;1" dur="2.1s" begin="0.8s" repeatCount="indefinite" />'
        f"</circle>"
    )

    nodes_svg = []
    for nx_pos, nw, title, sub, accent_col in nodes:
        nodes_svg.append(
            f'<rect x="{nx_pos}" y="{node_y}" width="{nw}" height="{node_h}" rx="6" fill="{c["node_bg"]}" stroke="{c["border"]}" stroke-width="1.1" />'
            f'<rect x="{nx_pos}" y="{node_y}" width="{nw}" height="3" rx="1.5" fill="{accent_col}" />'
            f'<text x="{nx_pos + nw / 2:.1f}" y="{node_y + 17}" text-anchor="middle" font-family="{font_mono}" font-size="9.0" font-weight="700" fill="{c["text_main"]}">{title}</text>'
            f'<text x="{nx_pos + nw / 2:.1f}" y="{node_y + 29}" text-anchor="middle" font-family="{font_mono}" font-size="7.8" fill="{c["text_muted"]}">{sub}</text>'
        )
    nodes_svg.append(
        f'<circle cx="{out_x + 4}" cy="{ym:.1f}" r="5.5" fill="{c["ok_soft"]}" stroke="{c["ok"]}" stroke-width="1.2" />'
        f'<circle cx="{out_x + 4}" cy="{ym:.1f}" r="2.2" fill="{c["ok"]}" />'
    )

    # Latency benchmark box
    chart_x = rx + 16
    chart_y = ry + 92
    chart_w = rw - 32
    chart_h = 94

    max_ms = max(srv["single_p95"], srv["batch_p95"]) * 1.12
    bar_x = chart_x + 98
    bar_max_w = chart_w - 236

    def bw(ms_val: float) -> float:
        return max(8.0, (ms_val / max_ms) * bar_max_w)

    s_p95_w = bw(srv["single_p95"])
    s_p50_w = bw(srv["single_p50"])
    b_p95_w = bw(srv["batch_p95"])
    b_p50_w = bw(srv["batch_p50"])

    header_metrics = (
        f"Adam: {adam_conv_str} vs SGD: {sgd_conv_str} | "
        f"Batch p95: {srv['batch_p95']:.0f} ms (-{srv['p95_drop_pct']:.0f}%)"
    )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="AI Optimization and ML Backend Serving Simulation">',
        '  <defs>',
        '    <clipPath id="opt-clip">',
        f'      <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" rx="5" />',
        '    </clipPath>',
        '  </defs>',
        f'  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="12" fill="{c["bg"]}" stroke="{c["border"]}" stroke-width="1" />',
        f'  <text x="26" y="31" font-family="{font_mono}" font-size="12" font-weight="700" fill="{c["text_main"]}">AI ENGINEERING &amp; PYTHON BACKEND</text>',
        f'  <rect x="{W - 26 - 386}" y="14" width="386" height="24" rx="6" fill="{c["pill_bg"]}" stroke="{c["border"]}" stroke-width="1" />',
        f'  <text x="{W - 26 - 193}" y="30" text-anchor="middle" font-family="{font_mono}" font-size="9.8" fill="{c["text_sub"]}">{header_metrics}</text>',
        # Left panel
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{c["panel"]}" stroke="{c["border"]}" stroke-width="1" />',
        f'  <text x="{lx + 14}" y="{ly + 20}" font-family="{font_mono}" font-size="9.8" font-weight="700" fill="{c["text_sub"]}">01 // ILL-CONDITIONED OPTIMIZATION (ADAM vs. SGD)</text>',
        f'  <text x="{lx + lw - 14}" y="{ly + 20}" text-anchor="end" font-family="{font_mono}" font-size="8.8" fill="{c["text_muted"]}">L(x,y)</text>',
        f'  <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" rx="5" fill="{c["subpanel"]}" stroke="{c["border_soft"]}" stroke-width="1" />',
        '  <g clip-path="url(#opt-clip)">',
        "    " + "".join(contour_svg),
        f'    <polyline points="{sgd_pts}" fill="none" stroke="{c["sgd"]}" stroke-width="1.3" stroke-dasharray="3 3" opacity="0.72" />',
        f'    <polyline points="{adam_pts}" fill="none" stroke="{c["adam"]}" stroke-width="2.1" opacity="0.92" stroke-linejoin="round" />',
        f'    <circle cx="{sx_px:.1f}" cy="{sy_px:.1f}" r="3.0" fill="{c["text_muted"]}" />',
        f'    <text x="{sx_px + 7:.1f}" y="{sy_px - 6:.1f}" font-family="{font_mono}" font-size="8.6" fill="{c["text_muted"]}">start</text>',
        f'    <circle cx="{tx_px:.1f}" cy="{ty_px:.1f}" r="8" fill="{c["ok_soft"]}" stroke="{c["ok"]}" stroke-width="1.1" />',
        f'    <line x1="{tx_px - 11:.1f}" y1="{ty_px:.1f}" x2="{tx_px + 11:.1f}" y2="{ty_px:.1f}" stroke="{c["ok"]}" stroke-width="1" opacity="0.8" />',
        f'    <line x1="{tx_px:.1f}" y1="{ty_px - 11:.1f}" x2="{tx_px:.1f}" y2="{ty_px + 11:.1f}" stroke="{c["ok"]}" stroke-width="1" opacity="0.8" />',
        f'    <circle cx="{tx_px:.1f}" cy="{ty_px:.1f}" r="2.5" fill="{c["ok"]}" />',
        f'    <text x="{tx_px + 12:.1f}" y="{ty_px - 9:.1f}" font-family="{font_mono}" font-size="8.8" font-weight="700" fill="{c["ok"]}">min*</text>',
        f'    <circle cx="{sx_px:.1f}" cy="{sy_px:.1f}" r="6.5" fill="{c["sgd_soft"]}">',
        f'      <animate attributeName="cx" values="{sgd_cx}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        f'      <animate attributeName="cy" values="{sgd_cy}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        '    </circle>',
        f'    <circle cx="{sx_px:.1f}" cy="{sy_px:.1f}" r="3.8" fill="{c["sgd"]}" stroke="{c["panel"]}" stroke-width="1.2">',
        f'      <animate attributeName="cx" values="{sgd_cx}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        f'      <animate attributeName="cy" values="{sgd_cy}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        '    </circle>',
        f'    <circle cx="{sx_px:.1f}" cy="{sy_px:.1f}" r="7.5" fill="{c["adam_soft"]}">',
        f'      <animate attributeName="cx" values="{adam_cx}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        f'      <animate attributeName="cy" values="{adam_cy}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        '    </circle>',
        f'    <circle cx="{sx_px:.1f}" cy="{sy_px:.1f}" r="4.2" fill="{c["adam"]}" stroke="{c["panel"]}" stroke-width="1.3">',
        f'      <animate attributeName="cx" values="{adam_cx}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        f'      <animate attributeName="cy" values="{adam_cy}" keyTimes="{kt_opt}" dur="{dur_opt}" repeatCount="indefinite" />',
        '    </circle>',
        f'    <rect x="{plot_x + 8}" y="{plot_y + plot_h - 24}" width="246" height="17" rx="4" fill="{c["pill_bg"]}" stroke="{c["border"]}" stroke-width="0.8" />',
        f'    <text x="{plot_x + 15}" y="{plot_y + plot_h - 12.5}" font-family="{font_mono}" font-size="8.4" fill="{c["text_sub"]}">L &lt; 0.02: Adam {adam_conv_str} | SGD {sgd_conv_str}</text>',
        '  </g>',
        # Right panel
        f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{c["panel"]}" stroke="{c["border"]}" stroke-width="1" />',
        f'  <text x="{rx + 14}" y="{ry + 20}" font-family="{font_mono}" font-size="9.8" font-weight="700" fill="{c["text_sub"]}">02 // INFERENCE BACKEND (DYNAMIC BATCHING)</text>',
        f'  <text x="{rx + rw - 14}" y="{ry + 20}" text-anchor="end" font-family="{font_mono}" font-size="8.8" fill="{c["text_muted"]}">avg B={srv["avg_batch"]:.2f}</text>',
        '  <g>',
        "    " + "".join(wires_svg),
        "    " + "".join(packets_svg),
        "    " + "".join(nodes_svg),
        '  </g>',
        f'  <rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" rx="6" fill="{c["subpanel"]}" stroke="{c["border_soft"]}" stroke-width="1" />',
        f'  <text x="{chart_x + 12}" y="{chart_y + 17}" font-family="{font_mono}" font-size="8.7" font-weight="700" fill="{c["text_sub"]}">END-TO-END LATENCY (700 STEADY-STATE REQUESTS, {srv["rps"]:.0f} RPS)</text>',
        # Row 1: Single
        f'  <text x="{chart_x + 12}" y="{chart_y + 42}" font-family="{font_mono}" font-size="8.9" fill="{c["text_sub"]}">Single (B=1)</text>',
        f'  <rect x="{bar_x}" y="{chart_y + 32}" width="{bar_max_w:.1f}" height="14" rx="3" fill="{c["bar_bg"]}" />',
        f'  <rect x="{bar_x}" y="{chart_y + 32}" width="{s_p95_w:.1f}" height="14" rx="3" fill="{c["sgd_soft"]}" stroke="{c["sgd"]}" stroke-width="1" />',
        f'  <rect x="{bar_x}" y="{chart_y + 32}" width="{s_p50_w:.1f}" height="14" rx="3" fill="{c["sgd"]}" />',
        f'  <text x="{chart_x + chart_w - 10}" y="{chart_y + 42.5}" text-anchor="end" font-family="{font_mono}" font-size="8.6" fill="{c["text_muted"]}">p50 {srv["single_p50"]:.0f} | p95 {srv["single_p95"]:.0f} ms</text>',
        # Row 2: Batch
        f'  <text x="{chart_x + 12}" y="{chart_y + 68}" font-family="{font_mono}" font-size="8.9" fill="{c["text_sub"]}">Batch (B&lt;={srv["max_batch"]})</text>',
        f'  <rect x="{bar_x}" y="{chart_y + 58}" width="{bar_max_w:.1f}" height="14" rx="3" fill="{c["bar_bg"]}" />',
        f'  <rect x="{bar_x}" y="{chart_y + 58}" width="{b_p95_w:.1f}" height="14" rx="3" fill="{c["adam_soft"]}" stroke="{c["adam"]}" stroke-width="1" />',
        f'  <rect x="{bar_x}" y="{chart_y + 58}" width="{b_p50_w:.1f}" height="14" rx="3" fill="{c["adam"]}" />',
        f'  <text x="{chart_x + chart_w - 10}" y="{chart_y + 68.5}" text-anchor="end" font-family="{font_mono}" font-size="8.6" font-weight="700" fill="{c["adam"]}">p50 {srv["batch_p50"]:.0f} | p95 {srv["batch_p95"]:.0f} ms</text>',
        # Mini legend inside latency box
        f'  <rect x="{bar_x}" y="{chart_y + 79}" width="8" height="5" rx="1.5" fill="{c["text_muted"]}" />',
        f'  <text x="{bar_x + 12}" y="{chart_y + 84}" font-family="{font_mono}" font-size="7.9" fill="{c["text_muted"]}">solid = p50</text>',
        f'  <rect x="{bar_x + 86}" y="{chart_y + 79}" width="8" height="5" rx="1.5" fill="none" stroke="{c["text_muted"]}" stroke-width="1" />',
        f'  <text x="{bar_x + 98}" y="{chart_y + 84}" font-family="{font_mono}" font-size="7.9" fill="{c["text_muted"]}">outline = p95</text>',
        # Footer
        f'  <g transform="translate(26, 275)" font-family="{font_mono}" font-size="9.6" fill="{c["text_muted"]}">',
        f'    <circle cx="5" cy="-3.5" r="3.5" fill="{c["adam"]}" />',
        '    <text x="14" y="0">Adam / Batched</text>',
        f'    <circle cx="126" cy="-3.5" r="3.5" fill="{c["sgd"]}" />',
        '    <text x="135" y="0">SGD / Single</text>',
        f'    <circle cx="234" cy="-3.5" r="3.5" fill="{c["ok"]}" />',
        '    <text x="243" y="0">Global min / 200 OK</text>',
        f'    <text x="{W - 52}" y="0" text-anchor="end">deterministic numpy sim | seed=42 | source: banner.py</text>',
        '  </g>',
        '</svg>',
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    opt = simulate_optimization()
    srv = simulate_inference_backend()
    out_dir = Path(".")

    for theme in ("dark", "light"):
        svg_text = build_svg(opt, srv, theme_name=theme)
        out_path = out_dir / f"banner-{theme}.svg"
        out_path.write_text(svg_text, encoding="utf-8")
        print(f"Wrote {out_path} ({len(svg_text):,} bytes)")

    print(
        f"Opt  | Adam reached L<0.02 at step {opt['adam_conv']} (final L={opt['adam_loss'][-1]:.5f}) | "
        f"SGD reached L<0.02 at step {opt['sgd_conv']} (final L={opt['sgd_loss'][-1]:.5f})"
    )
    print(
        f"Srv  | Single: p50={srv['single_p50']:.1f} ms, p95={srv['single_p95']:.1f} ms | "
        f"Batch(B<={srv['max_batch']}): p50={srv['batch_p50']:.1f} ms, p95={srv['batch_p95']:.1f} ms "
        f"(-{srv['p95_drop_pct']:.1f}% p95) | avg batch={srv['avg_batch']:.2f}"
    )


if __name__ == "__main__":
    main()
