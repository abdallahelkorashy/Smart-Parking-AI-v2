"""Frame rendering for side-by-side runs (multi-floor aware) and ffmpeg packaging."""
from __future__ import annotations

import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as _np  # matplotlib depends on numpy
from matplotlib.patches import Circle, Rectangle

from .grid import CellType

CAR_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#0aa5c9", "#b8860b",
              "#d6336c", "#2b8a3e", "#1864ab"]
BG = {"#": (0.15, 0.22, 0.27), ".": (0.91, 0.93, 0.94), "n": (0.96, 0.64, 0.38),
      "E": (0.56, 0.88, 0.63), "R": (0.74, 0.62, 0.90), "P": (0.56, 0.79, 0.90)}
FIG_W, FIG_H, DPI = 16, 9, 80


def _static_image(grid, f):
    img = _np.zeros((grid.rows, grid.cols, 3))
    for r in range(grid.rows):
        for c in range(grid.cols):
            img[r, c] = BG[grid.cells[(f, r, c)].kind.value] if (f, r, c) in grid.cells else BG["#"]
    return img


def draw_panel(fig, grid, snap, rect, title, color, show_heat=True, routes=True, door_cells=None):
    """rect = (x0, y0, w, h) in figure fractions. Floors are placed side by side."""
    x0, y0, w, h = rect
    n_floors = grid.floors
    fig.text(x0 + w / 2, y0 + h + (0.02 if n_floors > 1 else 0.005), title, ha="center", va="bottom", fontsize=15,
             weight="bold", color=color)
    n = grid.floors
    fw = w / n
    occupied, blocked, heat = snap["occupied"], snap["blocked"], snap["heat"]
    axes = []
    for f in range(n):
        ax = fig.add_axes((x0 + f * fw, y0, fw * 0.97, h))
        axes.append(ax)
        img = _static_image(grid, f)
        for (ff, r, c), cell in grid.cells.items():
            if ff != f:
                continue
            if cell.kind is CellType.SPACE and (ff, r, c) in occupied:
                img[r, c] = (0.84, 0.25, 0.25)
            if (ff, r, c) in blocked:
                img[r, c] = (0.42, 0.09, 0.09)
        ax.imshow(img, extent=(0, grid.cols, grid.rows, 0), interpolation="nearest", zorder=1)
        if show_heat:
            for (ff, r, c), p in heat.items():
                if ff == f and (ff, r, c) in occupied:
                    ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#ffb703", alpha=min(0.8, 0.9 * p * p),
                                           edgecolor="none", zorder=2))
        if n > 1:
            ax.set_title(f"Floor {f}", fontsize=10, pad=2)
        ax.set_xlim(0, grid.cols)
        ax.set_ylim(grid.rows, 0)
        ax.set_aspect("equal")
        ax.set_anchor("N")
        ax.axis("off")
        if door_cells:
            for (ff, r, c) in door_cells:
                if ff == f:
                    ax.plot(c + 0.5, r + 0.5, marker="*", color="#222", ms=10, zorder=4)
    for cid, pos, state, path, pre in snap["cars"]:
        f, r, c = pos
        ax = axes[f]
        if pre:
            if state == "parked" and cid <= -1000:
                ax.add_patch(Circle((c + 0.5, r + 0.5), 0.3, facecolor="#555", edgecolor="none", zorder=3))
            continue
        col = CAR_COLORS[cid % len(CAR_COLORS)]
        if state == "parked":
            ax.add_patch(Circle((c + 0.5, r + 0.5), 0.36, facecolor=col, edgecolor="black", lw=0.6, zorder=5))
            continue
        if routes and path:
            seg = {}
            for (pf, pr, pc) in path:
                seg.setdefault(pf, []).append((pc + 0.5, pr + 0.5))
            for pf, pts in seg.items():
                axes[pf].plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2.2,
                              alpha=0.85, zorder=3, solid_capstyle="round")
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.45, facecolor=col, edgecolor="black", lw=1, zorder=6))
        ax.text(c + 0.5, r + 0.5, str(cid), ha="center", va="center", color="white",
                fontsize=7, weight="bold", zorder=7)
    return axes


def strip_text(snap, label):
    rows = snap["rows"]
    started = [r for r in rows if r[6]]
    parked = [r for r in started if r[2]]
    n = len(parked)
    avg_t = sum(r[1] for r in parked) / n if n else 0
    dist = sum(r[3] for r in started)
    turns = sum(r[4] for r in started)
    back = sum(r[5] for r in started)
    lines = [f"{label}   tick {snap['t']:3d}",
             f"parked {n:2d}/{len(rows)}   avg time to park {avg_t:5.1f}",
             f"distance driven {dist:6.0f}   turns {turns:3d}   backtracks {back:3d}",
             "time to park per car (ticks, * = still searching):"]
    chips = [f"#{r[0]}:{r[1]}{'' if r[2] else '*'}" for r in started]
    for i in range(0, len(chips), 8):
        lines.append("  ".join(f"{x:>7s}" for x in chips[i:i + 8]))
    return "\n".join(lines)


def _pct(a, b):
    return 100.0 * (a - b) / a if a else 0.0


def totals(snap):
    p = [r for r in snap["rows"] if r[2]]
    n = max(1, len(p))
    return dict(n=len(p), avg_t=sum(r[1] for r in p) / n, avg_d=sum(r[3] for r in p) / n)


def summary_line(naive_snap, ai_snap, final=False):
    a, b = totals(naive_snap), totals(ai_snap)
    if not final and min(a["n"], b["n"]) < 3:
        return "AI vs naive: collecting data (needs 3+ parked cars per side)"
    tag = "FINAL" if final else "so far"
    return (f"AI vs naive ({tag}):  {_pct(a['avg_t'], b['avg_t']):.0f}% less time to park,  "
            f"{_pct(a['avg_d'], b['avg_d']):.0f}% less distance driven per car")


def render_side_by_side(grid, left, right, out_path, titles=("Naive driver", "AI system"),
                        final=False, heat_right=True, doors=None,
                        suptitle="Smart Parking AI - same garage, same arrivals, same incidents"):
    multi = grid.floors > 1
    fig = plt.figure(figsize=(24, 7) if multi else (FIG_W, FIG_H), dpi=DPI)
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.98, suptitle, ha="center", va="top", fontsize=18 if multi else 14, color="#222")
    ys, map_h = (0.55, 0.33) if multi else (0.50, 0.37)
    draw_panel(fig, grid, left, (0.02, ys, 0.47, map_h), titles[0], "#c1121f", show_heat=False, door_cells=doors)
    draw_panel(fig, grid, right, (0.51, ys, 0.47, map_h), titles[1], "#1b7f3b", show_heat=heat_right, door_cells=doors)
    fs = 12 if multi else 10
    for x, snap, lab, col in ((0.02, left, titles[0], "#c1121f"), (0.51, right, titles[1], "#1b7f3b")):
        fig.text(x + 0.005, ys - 0.02, strip_text(snap, lab), ha="left", va="top", family="monospace",
                 fontsize=fs, color="#111",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#f1f3f5", edgecolor=col, lw=2))
    fig.text(0.5, 0.06, summary_line(left, right, final), ha="center", va="center",
             fontsize=20 if multi else 16, weight="bold", color="#0b5d1e",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#e6f4ea", edgecolor="#1b7f3b"))
    fig.text(0.98, 0.003, "legend: blue free  red occupied  dark-red blocked  purple ramp  orange tint = predicted to free soon",
             ha="right", va="bottom", fontsize=8, color="#555")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def render_single(grid, snap, out_path, title="AI system - multi-floor route", color="#1b7f3b", heat=False):
    """One wide panel: all floors side by side, active routes highlighted."""
    fig = plt.figure(figsize=(24, 8), dpi=DPI)
    fig.text(0.5, 0.97, "Smart Parking AI - multi-floor garage (ramps cost 4, lanes cost 1)", ha="center",
             va="top", fontsize=18)
    draw_panel(fig, grid, snap, (0.02, 0.30, 0.96, 0.56), title, color, show_heat=heat)
    fig.text(0.02, 0.26, strip_text(snap, "AI system"), ha="left", va="top", family="monospace", fontsize=12,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f1f3f5", edgecolor=color, lw=2))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def encode(frames_dir, pattern, mp4, gif, fps=6, hold_last=12):
    """ffmpeg: mp4 (h264) and gif from numbered frames."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(frames_dir, pattern), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4], check=True)
    pal = os.path.join(frames_dir, "_palette.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(frames_dir, pattern), "-vf", "scale=960:-1:flags=lanczos,palettegen", pal], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(frames_dir, pattern), "-i", pal, "-lavfi",
                    "scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse", gif], check=True)
