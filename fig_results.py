"""Result figures for the FootfallCam staff pipeline (multi-staff).

Reads the detector outputs (staff_presence.csv / staff_summary.json) and the
source video, writes <out>/figures/fig_results.png. Relative paths only —
runs from the project root on any machine (macOS/Linux):

    python fig_results.py                    # uses staff_out/ + upload/sample.mp4
    python fig_results.py --out mydir --video clip.mp4
"""
import argparse
import csv
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAFF_COLORS = {  # one color per staff id (hex, matplotlib side)
    "S1": "#0E7490", "S2": "#D97706", "S3": "#7C3AED", "S4": "#15803D",
}
ACCENT = "#87702a"
GRAY = "#9CA3AF"


def find_video(explicit=None):
    for p in ([explicit] if explicit else []) + [
            "upload/sample.mp4", "sample.mp4", "upload/sample.MOV",
            "upload/sample.avi"]:
        if p and os.path.exists(p):
            return p
    return None


def median_frame(cap, step=10):
    """Temporal-median frame (stable scene) — a calm background for the
    trajectory panel; no model, no network, just a median."""
    samples = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        samples.append(fr)
    if not samples:
        return None
    return np.median(np.stack(samples[::step]), axis=0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="staff_out", help="detector output dir")
    ap.add_argument("--video", default=None, help="source video (auto-detected)")
    args = ap.parse_args()

    csv_path = os.path.join(args.out, "staff_presence.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"no such file: {csv_path} — run staff_detector.py first")
    video = find_video(args.video)
    if video is None:
        raise SystemExit("source video not found (tried upload/sample.mp4, ./sample.mp4)")

    # ---- load per-frame rows, grouped by staff_id ----
    per = {}
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            if r["present"] != "1":
                continue
            per.setdefault(r["staff_id"], []).append(
                (int(r["frame"]), float(r["time_s"]), float(r["x"]), float(r["y"]),
                 float(r["tag_conf"]) if r["tag_conf"] else 0.0,
                 int(r["interp"] or 0)))
    ids = sorted(per, key=lambda k: per[k][0][0])
    if not ids:
        raise SystemExit("no presence rows found")

    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    cap = cv2.VideoCapture(video)
    bg = median_frame(cap)
    cap.release()
    if bg is None:
        raise SystemExit("could not read video")

    fig = plt.figure(figsize=(12.4, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    for sid in ids:
        col = STAFF_COLORS.get(sid, "#6B7280")
        xs = [p[2] for p in per[sid]]
        ys = [p[3] for p in per[sid]]
        ax1.plot(xs, ys, "-", color=col, lw=1.4, alpha=0.85,
                 label=f"{sid} trajectory")
        ax1.plot(xs[0], ys[0], "*", color=col, ms=15, mec="white", mew=0.8)
        ax1.plot(xs[-1], ys[-1], "X", color=col, ms=11, mec="white", mew=0.8)
    ax1.set_title("tracked positions on the stable scene (temporal median)",
                  fontsize=10.5)
    ax1.set_xlabel("x [px]", fontsize=9)
    ax1.set_ylabel("y [px]", fontsize=9)
    ax1.legend(fontsize=8.5, loc="upper right", framealpha=0.9)
    ax1.tick_params(labelsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    for k, sid in enumerate(ids):
        col = STAFF_COLORS.get(sid, "#6B7280")
        rows = per[sid]
        # solid bar for detected spans, hatched for interpolated
        spans, ispans = [], []
        for p, q in zip(rows, rows[1:]):
            if q[5] == 0:
                spans.append((p[1], q[1] - p[1]))
            else:
                ispans.append((p[1], q[1] - p[1]))
        spans.append((rows[-1][1], 1e-3))
        ax2.broken_barh(spans, (10 + k * 26 - 8, 16), facecolors=col,
                        edgecolor="none", alpha=0.95)
        ax2.broken_barh(ispans, (10 + k * 26 - 8, 16), facecolors="none",
                        edgecolors=col, linewidth=0.8, linestyle=(0, (2, 2)))
        ax2.text(0.3, 10 + k * 26 + 11, sid, transform=ax2.get_yaxis_transform(),
                 fontsize=9, color=col, va="center")
    ax2.set_ylim(-4, 10 + len(ids) * 26)
    ax2.set_title("presence per frame (solid = motion-detected, "
                  "dashed = interpolated pause)", fontsize=10.5)
    ax2.set_xlabel("time [s]", fontsize=9)
    ax2.set_yticks([])
    ax2.tick_params(labelsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    for sid in ids:
        col = STAFF_COLORS.get(sid, "#6B7280")
        ax3.plot([p[1] for p in per[sid]], [p[2] for p in per[sid]],
                 "-", color=col, lw=1.2, label=sid)
    ax3.set_title("x position over time", fontsize=10.5)
    ax3.set_xlabel("time [s]", fontsize=9)
    ax3.set_ylabel("x [px]", fontsize=9)
    ax3.legend(fontsize=8.5)
    ax3.grid(alpha=0.25)
    ax3.tick_params(labelsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    for sid in ids:
        col = STAFF_COLORS.get(sid, "#6B7280")
        ax4.plot([p[1] for p in per[sid]], [p[3] for p in per[sid]],
                 "-", color=col, lw=1.2, label=sid)
        det = [p for p in per[sid] if p[4] > 0]
        if det:
            ax4.scatter([p[1] for p in det], [p[3] for p in det], s=9,
                        color=ACCENT, zorder=5,
                        label="tag detected" if sid == ids[0] else None)
    ax4.set_title("y position over time (gold dots = tag sighting)",
                  fontsize=10.5)
    ax4.set_xlabel("time [s]", fontsize=9)
    ax4.set_ylabel("y [px]", fontsize=9)
    ax4.grid(alpha=0.25)
    ax4.tick_params(labelsize=8)

    out = os.path.join(fig_dir, "fig_results.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()