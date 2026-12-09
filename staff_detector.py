"""
FootballCam 3D-sensor staff identification — classical CV pipeline (OpenCV only).

Finds the frames where a staff member (person wearing a name tag) is present in
fixed-camera footage, and reports their (x, y) position. No model downloads,
no GPU, no internet: only numpy + OpenCV.

Pipeline (4 ideas):

  1. PERSON DETECTION FOR A FIXED SENSOR
     MOG2 background subtraction isolates moving people. In a fixed 3D-sensor
     view this is robust and cheap; static furniture and seated people never
     produce candidate blobs, which already removes most of the scene.

  2. NAME-TAG VERIFICATION (the key part)
     The tag is a small, striped, high-contrast rectangle (light badge with
     dark print, or dark badge with light print) worn on the torso. A high-pass
     filter (gray - boxBlur(gray)) extracts small locally-contrasted patches;
     filters on size / aspect / fill / on-body position / patch-vs-surround
     contrast keep only tag-shaped ones. Both polarities are handled.

  3. TRACKING + TEMPORAL VOTING
     Blobs are linked frame-to-frame (greedy IoU + centroid distance) into
     tracks. Tag evidence is accumulated per track and a track is STAFF only
     if the tag fires often enough AND the track looks like a corridor walker
     (long duration, long traveled path). Single-frame false positives
     (shirt logos, reflections, carried items) do not accumulate the way a
     physically-attached badge does, and short stationary fragments are
     rejected by the motion criteria.

  4. STATIONARY-PERSON EXTENSION
     A staff member who stops moving is absorbed by MOG2 into the background.
     The temporal MEDIAN of the clip is a stable scene model that contains
     only things present most of the time (furniture, long-seated people).
     At the edges of a staff presence span, the frame is differenced against
     this model: if a person-shaped blob persists at the track's last known
     position, presence (and xy) is extended until the person truly leaves.

  5. MULTI-STAFF IDENTITY (appearance gate)
     Several staff members may share the corridor. Time-and-space linking
     alone cannot tell "same person paused" from "a different person took
     over the spot" — the ambiguity that would merge two people into one
     timeline. Every person blob therefore carries a clothing signature
     (8-bin hue + 8-bin value histogram of the blob, masked to the person).
     The signature gates frame-to-frame linking, fragment chaining and the
     stationary extension, so fragments of one person chain together and
     fragments of different people never do. Output is multi-instance:
     each frame can carry several staff records (S1, S2, ...), one CSV row
     per (frame, person).

Usage:
    python staff_detector.py sample.mp4                    # outputs to ./staff_out
    python staff_detector.py sample.mp4 --out mydir --viz

Outputs (in --out dir):
    staff_presence.csv    one row per (frame, staff member):
                          frame, time_s, present, x, y, staff_id, tag_conf
    staff_summary.json    per-member intervals and stats + union view, timing
    staff_annotated.mp4   visualization (each member in its own color)  [--viz]
    staff_timeline.png    one presence band per member (OpenCV drawn)
    console report

Requirements: python>=3.8, numpy, opencv-python.
Runs ~2-4x faster than real time on a modern laptop CPU (no GPU needed).
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuration — thresholds are kept resolution/pose relative where possible
# so the pipeline transfers to other 3D-sensor clips with minimal retuning.
# ---------------------------------------------------------------------------
CONFIG = {
    # --- stable scene model (stationary-person extension) ---
    "median_sample_step": 10,      # sample every Nth frame for the median bg
    "median_downscale": 2,         # compute median at 1/N resolution (memory)
    "static_diff_thresh": 26,      # |frame - median| gray threshold (0-255)
    "static_max_extend": 450,      # max frames to extend a presence span
    "static_search_radius": 110,   # px around last known position

    # --- motion segmentation (MOG2) ---
    "mog_history": 300,
    "mog_var_threshold": 45,

    # --- person blobs ---
    "blob_min_area": 1200,         # min foreground area of a person blob (px)
    "blob_max_area": 90000,
    "morph_open": 5,               # opening kernel (speck removal)
    "morph_dilate": 9,             # dilation kernel (merge body parts)

    # --- tag verification ---
    "tag_highpass_ksize": 41,      # box blur size for high-pass (local contrast)
    "tag_highpass_thresh": 35,     # |gray - localMean| threshold
    "tag_min_w": 8,                # tag candidate bbox bounds (px)
    "tag_max_w": 55,
    "tag_min_h": 8,
    "tag_max_h": 60,
    "tag_aspect_lo": 0.40,         # w/h bounds
    "tag_aspect_hi": 2.80,
    "tag_min_area": 60,            # contour area bounds (px)
    "tag_max_area": 900,
    "tag_fill_min": 0.45,          # contour area / bbox area
    "tag_inner_std_min": 20,       # internal striping/texture (reject flat patches)
    "tag_inside_frac": 0.60,       # fraction of candidate inside person mask
    "tag_ring_pad": 4,             # annulus width for surround contrast
    "tag_contrast_min": 50,        # |inner_mean - ring_mean| gray levels
    "tag_max_blob_frac": 0.25,     # candidate area / person-blob area (max)
    "tag_edge_margin": 0.05,       # candidate center within [m, 1-m] of blob
    "tag_check_min_blob": (36, 42),  # min blob (w, h) to attempt tag check

    # --- tracking ---
    "track_max_dist": 110,         # px centroid jump allowed between frames
    "track_lost_frames": 45,       # frames a track may coast unseen (~1.8s)
    "merge_gap_frames": 250,       # bridge fragments separated <= this (~10s
                                   # @25fps) — long enough to cover a
                                   # stationary pause; safe ONLY because the
                                   # identity gate rejects different people

    # --- appearance identity (multi-staff separation) ---
    # Signature = [8-bin hue | 8-bin value] histogram of the person blob.
    # Two records are the SAME person iff similarity >= app_*_min_sim AND
    # |mean-brightness difference| <= app_max_meanv_shift. Measured on the
    # office footage: same-person pairs differ by <= 22 brightness levels,
    # different people by >= 26 (intersection alone cannot split them: a
    # shared dark-hair peak keeps cross-person V-intersection ~0.67).
    "app_h_weight": 0.35,          # sim = w*hue-inter + (1-w)*value-inter
                                   # (raise for colorful clothing, lower when
                                   # clothing separates by light/dark)
    "app_max_meanv_shift": 25,     # max mean-brightness diff, same person
    "app_link_min_sim": 0.55,      # frame-to-frame link gate (0 = off)
    "app_link_min_frames": 3,      # track history needed before gating links
    "app_merge_min_sim": 0.62,     # fragment-chain identity gate
    "app_extend_min_sim": 0.62,    # stationary-extension identity gate

    # --- staff decision (temporal vote + walking criteria) ---
    "frag_min_tag_frames": 2,      # per-fragment: min tag-positive frames
    "frag_min_vote": 0.08,         # per-fragment: tag_frames / checked_frames
    "merge_gap_dist": 130,         # chaining: spatially closer than this
    "staff_min_tag_frames": 5,     # merged: min tag-positive frames
    "staff_min_vote": 0.10,        # merged: tag vote
    "staff_min_duration": 140,     # merged: min track duration (frames, 5.6s@25fps)
    "staff_min_path": 400,         # merged: min traveled distance (px)
}


# ---------------------------------------------------------------------------
# Stable scene model (temporal median) + stationary-person extension
# ---------------------------------------------------------------------------
def learn_median_background(cap, cfg):
    """Temporal median of sampled, downscaled gray frames, upsampled back.
    Contains only what is present most of the time: furniture and
    long-seated people. Anyone transient (e.g. a corridor walker, even when
    standing still) differs from it."""
    ds = cfg["median_downscale"]
    step = cfg["median_sample_step"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    samples = []
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi % step == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if ds > 1:
                g = cv2.resize(g, (g.shape[1] // ds, g.shape[0] // ds),
                               interpolation=cv2.INTER_AREA)
            samples.append(g)
        fi += 1
    if not samples:
        return None
    med = np.median(np.stack(samples), axis=0).astype(np.uint8)
    if ds > 1:
        med = cv2.resize(med, (med.shape[1] * ds, med.shape[0] * ds),
                         interpolation=cv2.INTER_LINEAR)
    return med


def static_person_blob(gray, median_bg, cfg, near_xy, radius):
    """Person-sized |frame - median| blob near a position, or None.
    Returns {d, cx, cy, box} of the closest qualifying component."""
    diff = cv2.absdiff(gray, median_bg)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, m = cv2.threshold(diff, cfg["static_diff_thresh"], 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (cfg["blob_min_area"] <= area <= cfg["blob_max_area"]):
            continue
        cx, cy = cents[i]
        d = np.hypot(cx - near_xy[0], cy - near_xy[1])
        if d <= radius and (best is None or d < best["d"]):
            best = {"d": float(d), "cx": int(cx), "cy": int(cy),
                    "box": (int(x), int(y), int(w), int(h))}
    return best


def _spans(frames):
    """Contiguous spans of a frame collection: [(a, b), ...]."""
    fs = sorted(frames)
    if not fs:
        return []
    out = []
    a = prev = fs[0]
    for f in fs[1:]:
        if f != prev + 1:
            out.append((a, prev))
            a = f
        prev = f
    out.append((a, prev))
    return out


def _ext_app(bgr, gray, median_bg, box, cfg):
    """Clothing signature for a static-extension candidate blob, using the
    |frame - median| difference (restricted to the blob box) as the mask."""
    x, y, w, h = box
    roi = bgr[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    diff = cv2.absdiff(gray, median_bg)[y:y + h, x:x + w]
    m = (diff > cfg["static_diff_thresh"]).astype(np.uint8) * 255
    if cv2.countNonZero(m) < 30:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh = cv2.calcHist([hsv], [0], m, [8], [0, 180])
    vv = cv2.calcHist([hsv], [2], m, [8], [0, 256])
    if hh.sum() <= 0 or vv.sum() <= 0:
        return None
    return np.concatenate([hh.flatten() / hh.sum(), vv.flatten() / vv.sum()])


def extend_person(cap, cfg, median_bg, person, n_frames):
    """[Optional --extend mode] Extend ONE person's spans while a person-shaped
    static blob persists at the span edge AND matches that person's clothing
    signature — a different person taking over the spot stops the extension.
    Note: in scenes where seated people shift around, the stable-background
    difference can be cluttered; use with care."""
    if median_bg is None:
        return person["map"]
    pmap = person["map"]
    for (a, b) in _spans(list(pmap)):
        for edge, forward in ((b, True), (a, False)):
            pos = (pmap[edge][0], pmap[edge][1])
            if forward:
                rng = range(b + 1, min(n_frames, b + 1 + cfg["static_max_extend"]))
            else:
                rng = range(a - 1, max(-1, a - 1 - cfg["static_max_extend"]), -1)
            for f in rng:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hit = static_person_blob(gray, median_bg, cfg, pos,
                                         cfg["static_search_radius"])
                if hit is None:
                    break
                if person["sig"] is not None:
                    av = _ext_app(frame, gray, median_bg, hit["box"], cfg)
                    if av is None:
                        break
                    if not identity_ok(av, person["sig"], cfg,
                                       cfg["app_extend_min_sim"]):
                        break  # looks like a different person — stop here
                pos = (hit["cx"], hit["cy"])
                if f not in pmap:
                    pmap[f] = (hit["cx"], hit["cy"], 0.0, None, False, 2)
    return pmap


# ---------------------------------------------------------------------------
# Person detection
# ---------------------------------------------------------------------------
class PersonDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=cfg["mog_history"],
            varThreshold=cfg["mog_var_threshold"],
            detectShadows=True,
        )
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                (cfg["morph_open"],) * 2)
        self.k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (cfg["morph_dilate"],) * 2)

    def detect(self, frame_gray):
        cfg = self.cfg
        motion = self.mog.apply(frame_gray)
        _, motion = cv2.threshold(motion, 200, 255, cv2.THRESH_BINARY)  # drop shadows
        presence = cv2.morphologyEx(motion, cv2.MORPH_OPEN, self.k_open)
        presence = cv2.dilate(presence, self.k_dil)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(presence, 8)
        blobs = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if cfg["blob_min_area"] <= area <= cfg["blob_max_area"]:
                blobs.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h),
                              "area": int(area)})
        return blobs, presence


# ---------------------------------------------------------------------------
# Name-tag verification
# ---------------------------------------------------------------------------
class TagVerifier:
    """Small, striped, high-local-contrast rectangular patch on the torso."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.k_hp = (cfg["tag_highpass_ksize"],) * 2
        self.k_open = np.ones((2, 2), np.uint8)

    def verify(self, frame_gray, presence_mask, blob):
        cfg = self.cfg
        x, y, w, h = blob["x"], blob["y"], blob["w"], blob["h"]
        mw, mh = cfg["tag_check_min_blob"]
        if w < mw or h < mh:
            return False, {"reason": "blob_too_small", "tag": None, "conf": 0.0}

        pad = 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(frame_gray.shape[1], x + w + pad)
        y1 = min(frame_gray.shape[0], y + h + pad)
        roi = frame_gray[y0:y1, x0:x1]
        mroi = presence_mask[y0:y1, x0:x1]
        if roi.shape[0] < 10 or roi.shape[1] < 10:
            return False, {"reason": "roi_tiny", "tag": None, "conf": 0.0}

        # local contrast: deviation from the local mean (box blur)
        low = cv2.boxFilter(roi, ddepth=-1, ksize=self.k_hp, normalize=True,
                            borderType=cv2.BORDER_REFLECT)
        hp = cv2.absdiff(roi, low)
        cand = (hp > cfg["tag_highpass_thresh"]).astype(np.uint8) * 255
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, self.k_open)

        cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blob_fg = max(1, cv2.countNonZero(mroi))
        best = None
        for c in cnts:
            ca = cv2.contourArea(c)
            bx, by, bw, bh = cv2.boundingRect(c)
            if not (cfg["tag_min_w"] <= bw <= cfg["tag_max_w"]):
                continue
            if not (cfg["tag_min_h"] <= bh <= cfg["tag_max_h"]):
                continue
            aspect = bw / max(1, bh)
            if not (cfg["tag_aspect_lo"] <= aspect <= cfg["tag_aspect_hi"]):
                continue
            if not (cfg["tag_min_area"] <= ca <= cfg["tag_max_area"]):
                continue
            if ca / (bw * bh) < cfg["tag_fill_min"]:
                continue
            if ca > cfg["tag_max_blob_frac"] * blob_fg:
                continue
            # candidate must lie on the person, not on background seen between
            # body parts
            cm = mroi[by:by + bh, bx:bx + bw]
            if cm.size == 0 or cv2.countNonZero(cm) / cm.size < cfg["tag_inside_frac"]:
                continue
            # candidate center should sit inside the blob (not on its border)
            cxr = (bx + bw / 2) / roi.shape[1]
            cyr = (by + bh / 2) / roi.shape[0]
            m = cfg["tag_edge_margin"]
            if not (m <= cxr <= 1 - m and m <= cyr <= 1 - m):
                continue
            inner = roi[by:by + bh, bx:bx + bw]
            if float(inner.std()) < cfg["tag_inner_std_min"]:
                continue  # flat patch (paper, plain fabric) — not a badge
            # surround contrast: patch mean vs annulus mean
            p = cfg["tag_ring_pad"]
            ax0, ay0 = max(0, bx - p), max(0, by - p)
            ax1 = min(roi.shape[1], bx + bw + p)
            ay1 = min(roi.shape[0], by + bh + p)
            ring_img = roi[ay0:ay1, ax0:ax1]
            ring_msk = np.ones(ring_img.shape, np.uint8)
            ring_msk[by - ay0:by - ay0 + bh, bx - ax0:bx - ax0 + bw] = 0
            if cv2.countNonZero(ring_msk) < 8:
                continue
            ring_mean = float(ring_img[ring_msk > 0].mean())
            contrast = abs(float(inner.mean()) - ring_mean)
            if contrast < cfg["tag_contrast_min"]:
                continue
            if best is None or contrast > best["conf"]:
                best = {"tag": (x0 + bx, y0 + by, bw, bh), "conf": contrast}
        if best is None:
            return False, {"reason": "no_candidate", "tag": None, "conf": 0.0}
        return True, best


# ---------------------------------------------------------------------------
# Appearance identity (multi-staff separation)
# ---------------------------------------------------------------------------
def appearance_vector(bgr, presence_mask, blob):
    """Clothing signature of a person blob: [8-bin hue | 8-bin value]
    histogram of the blob area (masked to the person), each half normalized
    to sum 1. Hue carries clothing color (lighting-tolerant); value separates
    light vs dark clothing."""
    x, y, w, h = blob["x"], blob["y"], blob["w"], blob["h"]
    roi = bgr[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    mroi = presence_mask[y:y + h, x:x + w]
    if cv2.countNonZero(mroi) == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh = cv2.calcHist([hsv], [0], mroi, [8], [0, 180])
    vv = cv2.calcHist([hsv], [2], mroi, [8], [0, 256])
    if hh.sum() <= 0 or vv.sum() <= 0:
        return None
    return np.concatenate([hh.flatten() / hh.sum(), vv.flatten() / vv.sum()])


def appearance_sim(a, b, h_weight=0.6):
    """Similarity in [0, 1]: weighted histogram intersection of two
    signatures (1 = identical clothing distribution)."""
    inter_h = float(np.minimum(a[:8], b[:8]).sum())
    inter_v = float(np.minimum(a[8:], b[8:]).sum())
    return h_weight * inter_h + (1.0 - h_weight) * inter_v


_V_CENTERS = np.array([16, 48, 80, 112, 144, 176, 208, 240], dtype=np.float64)


def sig_mean_v(sig):
    """Mean brightness (0-255) represented by a signature."""
    return float(np.sum(sig[8:] * _V_CENTERS))


def identity_ok(a, b, cfg, min_sim):
    """Do two records/signatures belong to the same person?
    Requires both a shape-similar value distribution AND a close mean
    brightness. Returns True when either signature is missing (no
    evidence — do not block the link)."""
    if a is None or b is None:
        return True
    if appearance_sim(a, b, cfg["app_h_weight"]) < min_sim:
        return False
    if abs(sig_mean_v(a) - sig_mean_v(b)) > cfg["app_max_meanv_shift"]:
        return False
    return True


def track_signature(t):
    """Robust (median) clothing signature of a track or chain."""
    vs = [a for a in t.get("app", []) if a is not None]
    if not vs:
        return None
    return np.median(np.stack(vs), axis=0)


# ---------------------------------------------------------------------------
# Tracking: greedy IoU + centroid linking
# ---------------------------------------------------------------------------
class TrackManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = []
        self.next_id = 1

    def update(self, frame_idx, blobs, tag_results, apps=None):
        cfg = self.cfg
        if apps is None:
            apps = [None] * len(blobs)
        assigned = [False] * len(blobs)
        for t in sorted(self.tracks, key=lambda t: -t["frames"][-1]):
            if frame_idx - t["frames"][-1] > cfg["track_lost_frames"]:
                continue
            last = t["boxes"][-1]
            lx, ly = last[0] + last[2] / 2, last[1] + last[3] / 2
            best_i, best_key = None, None
            for i, b in enumerate(blobs):
                if assigned[i]:
                    continue
                bx, by = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
                d = np.hypot(bx - lx, by - ly)
                if d > cfg["track_max_dist"]:
                    continue
                # identity gate: never link a blob that looks like a
                # different person (prevents ID swaps at crossings)
                if (apps[i] is not None and t["app_sig"] is not None
                        and len(t["app"]) >= cfg["app_link_min_frames"]
                        and not identity_ok(t["app_sig"], apps[i], cfg,
                                            cfg["app_link_min_sim"])):
                    continue
                ix0 = max(b["x"], last[0]); iy0 = max(b["y"], last[1])
                ix1 = min(b["x"] + b["w"], last[0] + last[2])
                iy1 = min(b["y"] + b["h"], last[1] + last[3])
                inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                union = b["w"] * b["h"] + last[2] * last[3] - inter
                iou = inter / union if union > 0 else 0.0
                key = iou - d / 2000.0
                if best_key is None or key > best_key:
                    best_i, best_key = i, key
            if best_i is not None:
                self._append(self.tracks[[t["id"] for t in self.tracks].index(t["id"])],
                             frame_idx, blobs[best_i], tag_results[best_i],
                             apps[best_i])
                assigned[best_i] = True
        for i, b in enumerate(blobs):
            if assigned[i]:
                continue
            t = {"id": self.next_id, "frames": [], "boxes": [], "cx": [], "cy": [],
                 "tag_flags": [], "tag_boxes": [], "confs": [], "checked": 0,
                 "checked_flags": [], "app": [], "app_sig": None}
            self.next_id += 1
            self._append(t, frame_idx, b, tag_results[i], apps[i])
            self.tracks.append(t)

    def _append(self, t, frame_idx, b, tag_result, app=None):
        found, info = tag_result
        checked = info.get("reason") != "blob_too_small"
        t["frames"].append(frame_idx)
        t["boxes"].append((b["x"], b["y"], b["w"], b["h"]))
        t["cx"].append(b["x"] + b["w"] // 2)
        t["cy"].append(b["y"] + b["h"] // 2)
        t["tag_flags"].append(bool(found))
        t["tag_boxes"].append(info.get("tag") if found else None)
        t["confs"].append(info.get("conf", 0.0) if found else 0.0)
        t["checked_flags"].append(checked)
        if checked:
            t["checked"] += 1
        t["app"].append(app)
        vs = [a for a in t["app"] if a is not None]
        if vs:
            t["app_sig"] = np.median(np.stack(vs), axis=0)


def track_stats(t):
    pts = list(zip(t["cx"], t["cy"]))
    path = sum(np.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))
    return {
        "duration": t["frames"][-1] - t["frames"][0],
        "path": float(path),
        "tag_frames": int(sum(t["tag_flags"])),
        "checked": int(t["checked"]),
    }


def merge_fragments(frags, cfg):
    """Chain tag-positive fragments into person timelines.

    Candidate edges (pairs) must be close in time AND space AND pass the
    identity gate (clothing signature: similarity + mean brightness).
    Edges are then added strongest-first (Kruskal-style); an edge that would
    fuse two components whose collective signatures are incompatible is
    skipped — this stops a low-confidence 'bridge' fragment (e.g. a
    duplicate track created when two people pass close) from merging two
    different people into one timeline.
    """
    n = len(frags)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # --- collect candidate edges (time + space + identity) ---
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = frags[i], frags[j]
            fa, fb = a["frames"], b["frames"]
            if fa[0] > fb[0]:
                a, b, fa, fb = b, a, fa, fb
            if fb[0] - fa[-1] > cfg["merge_gap_frames"]:
                continue
            # nearest-in-time points
            best = None
            for k, f in enumerate(fa):
                if best is None or abs(f - fb[0]) < best[0]:
                    best = (abs(f - fb[0]), k)
            j0 = min(range(len(fb)), key=lambda jj: abs(fb[jj] - fa[best[1]]))
            d = np.hypot(a["cx"][best[1]] - b["cx"][j0],
                         a["cy"][best[1]] - b["cy"][j0])
            if d > cfg["merge_gap_dist"]:
                continue
            sa, sb = track_signature(a), track_signature(b)
            if not identity_ok(sa, sb, cfg, cfg["app_merge_min_sim"]):
                continue
            strength = (appearance_sim(sa, sb, cfg["app_h_weight"])
                        if (sa is not None and sb is not None) else 0.0)
            edges.append((strength, i, j))
    edges.sort(key=lambda e: -e[0])

    # --- add edges strongest-first with chain-level compatibility ---
    def comp_records(r):
        out = []
        for k in range(n):
            if find(k) == r:
                out.extend(frags[k].get("app", []))
        return [x for x in out if x is not None]

    for _strength, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        va, vb = comp_records(ri), comp_records(rj)
        ma = np.median(np.stack(va), axis=0) if va else None
        mb = np.median(np.stack(vb), axis=0) if vb else None
        if not identity_ok(ma, mb, cfg, cfg["app_merge_min_sim"]):
            continue  # would fuse different people — skip this edge
        parent[ri] = rj

    chains = {}
    for i in range(n):
        chains.setdefault(find(i), []).append(frags[i])

    out = []
    for members in chains.values():
        per_frame = {}
        for t in members:
            for i, f in enumerate(t["frames"]):
                key = f
                rec = (t["cx"][i], t["cy"][i], t["id"], t["confs"][i],
                       t["tag_boxes"][i], bool(t["tag_flags"][i]),
                       t["checked_flags"][i])
                old = per_frame.get(key)
                # keep the record with a tag detection, else the first
                if old is None or (rec[5] and not old[5]):
                    per_frame[key] = rec
        frames = sorted(per_frame)
        tl = {
            "ids": [t["id"] for t in members],
            "frames": frames,
            "cx": [per_frame[f][0] for f in frames],
            "cy": [per_frame[f][1] for f in frames],
            "tag_flags": [per_frame[f][5] for f in frames],
            "tag_boxes": [per_frame[f][4] for f in frames],
            "confs": [per_frame[f][3] for f in frames],
            "checked": sum(1 for f in frames if per_frame[f][6]),
            "checked_flags": [per_frame[f][6] for f in frames],
            "app": [a for t in members for a in t.get("app", [])],
        }
        out.append(tl)
    return out


def _absorb(target, frag):
    """Attach a fragment's records to a staff timeline (per-frame dedup:
    a tag-positive record wins over a non-tag one)."""
    pf = {}
    for i, f in enumerate(target["frames"]):
        pf[f] = (target["cx"][i], target["cy"][i], target["confs"][i],
                 target["tag_boxes"][i], target["tag_flags"][i],
                 target["checked_flags"][i])
    for i, f in enumerate(frag["frames"]):
        rec = (frag["cx"][i], frag["cy"][i], frag["confs"][i],
               frag["tag_boxes"][i], frag["tag_flags"][i],
               frag["checked_flags"][i])
        old = pf.get(f)
        if old is None or (rec[4] and not old[4]):
            pf[f] = rec
    frames = sorted(pf)
    target["frames"] = frames
    target["cx"] = [pf[f][0] for f in frames]
    target["cy"] = [pf[f][1] for f in frames]
    target["confs"] = [pf[f][2] for f in frames]
    target["tag_boxes"] = [pf[f][3] for f in frames]
    target["tag_flags"] = [pf[f][4] for f in frames]
    target["checked_flags"] = [pf[f][5] for f in frames]
    target["checked"] = sum(1 for x in target["checked_flags"] if x)
    target["ids"] = target["ids"] + [frag["id"]]
    target["app"] = target.get("app", []) + frag.get("app", [])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(video_path, out_dir, viz=False, debug=False, extend=False):
    os.makedirs(out_dir, exist_ok=True)
    cfg = CONFIG

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"error: cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    det = PersonDetector(cfg)
    tagver = TagVerifier(cfg)
    mgr = TrackManager(cfg)

    t0 = time.time()
    median_bg = learn_median_background(cap, cfg)
    t_bg = time.time() - t0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind after the learning pass

    frame_records = {}
    t1 = time.time()
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blobs, presence = det.detect(gray)
        tag_results = [tagver.verify(gray, presence, b) for b in blobs]
        apps = [appearance_vector(frame, presence, b) for b in blobs]
        mgr.update(frame_idx, blobs, tag_results, apps)
        frame_records[frame_idx] = [((b["x"], b["y"], b["w"], b["h"]), tr)
                                    for b, tr in zip(blobs, tag_results)]
        frame_idx += 1
    cap.release()
    n_frames = frame_idx
    t_proc = time.time() - t1

    # ---- staff decision ----
    # 1) candidate fragments with enough tag evidence
    frags = []
    for t in mgr.tracks:
        s = track_stats(t)
        if s["tag_frames"] >= cfg["frag_min_tag_frames"] and \
           s["checked"] > 0 and \
           s["tag_frames"] / s["checked"] >= cfg["frag_min_vote"]:
            frags.append(t)
    if debug:
        print(f"[debug] {len(mgr.tracks)} tracks, {len(frags)} tag-positive fragments")
        for t in frags:
            s = track_stats(t)
            sig = track_signature(t)
            mv = float(np.sum(sig[8:] * np.array([16, 48, 80, 112, 144, 176, 208, 240]))) if sig is not None else -1
            print(f"[debug]   frag #{t['id']} frames {t['frames'][0]}-{t['frames'][-1]} "
                  f"tag {s['tag_frames']}/{s['checked']} path {s['path']:.0f} meanV {mv:.0f}")
        if len(frags) > 1:
            print("[debug] clothing-appearance similarity between fragments "
                  "(low = different people):")
            for i in range(len(frags)):
                for j in range(i + 1, len(frags)):
                    sa, sb = track_signature(frags[i]), track_signature(frags[j])
                    if sa is None or sb is None:
                        continue
                    sim = appearance_sim(sa, sb, cfg["app_h_weight"])
                    h_i = float(np.minimum(sa[:8], sb[:8]).sum())
                    v_i = float(np.minimum(sa[8:], sb[8:]).sum())
                    dv = abs(sig_mean_v(sa) - sig_mean_v(sb))
                    print(f"[debug]   #{frags[i]['id']} vs #{frags[j]['id']}: "
                          f"{sim:.2f} (H {h_i:.2f}, V {v_i:.2f}, dV {dv:.0f})")
    # 2) chain fragments into timelines, then require walker-like statistics
    staff = []
    for chain in merge_fragments(frags, cfg):
        s = track_stats(chain)
        if debug:
            print(f"[debug] chain {chain['ids']}: frames {chain['frames'][0]}-"
                  f"{chain['frames'][-1]} tag {s['tag_frames']}/{s['checked']} "
                  f"dur {s['duration']} path {s['path']:.0f}")
        if (s["tag_frames"] >= cfg["staff_min_tag_frames"]
                and s["checked"] > 0
                and s["tag_frames"] / s["checked"] >= cfg["staff_min_vote"]
                and s["duration"] >= cfg["staff_min_duration"]
                and s["path"] >= cfg["staff_min_path"]):
            chain["stats"] = s
            staff.append(chain)

    # 3) attach leftover tag-positive fragments to the matching timeline by
    #    identity: the walker criteria have established WHO is staff; every
    #    further sighting of that person belongs to them (no walker
    #    requirement — identity is already established). Matching is
    #    nearest-member against a PURE gallery (only the tier-1 chain
    #    members — attachments never widen the gallery, so identity cannot
    #    drift). A fragment that matches BOTH timelines is ambiguous
    #    (typically a duplicate track born when two people passed close)
    #    and is dropped rather than guessed.
    if staff:
        frag_by_id = {f["id"]: f for f in frags}
        ts = list(staff)
        galleries = [set(t["ids"]) for t in ts]
        member_ids = {i for t in ts for i in t["ids"]}
        leftovers = [f for f in frags if f["id"] not in member_ids]
        progress = True
        while progress:
            progress = False
            for f in list(leftovers):
                fsig = track_signature(f)
                matches = []
                for t, gal in zip(ts, galleries):
                    gap = max(t["frames"][0] - f["frames"][-1],
                              f["frames"][0] - t["frames"][-1], 0)
                    if gap > cfg["merge_gap_frames"]:
                        continue
                    best_key_t = None
                    for m_id in gal:
                        m = frag_by_id.get(m_id)
                        if m is None:
                            continue
                        msig = track_signature(m)
                        if not identity_ok(fsig, msig, cfg, cfg["app_merge_min_sim"]):
                            continue
                        key = (appearance_sim(fsig, msig, cfg["app_h_weight"])
                               if (fsig is not None and msig is not None) else 0.0)
                        if best_key_t is None or key > best_key_t:
                            best_key_t = key
                    if best_key_t is not None:
                        matches.append((best_key_t, t))
                if len(matches) == 1:
                    _absorb(matches[0][1], f)
                    leftovers.remove(f)
                    progress = True
                    if debug:
                        print(f"[debug] attach frag #{f['id']} "
                              f"({f['frames'][0]}-{f['frames'][-1]}) -> "
                              f"timeline {matches[0][1]['ids']}")
                elif len(matches) > 1 and debug:
                    print(f"[debug] ambiguous frag #{f['id']} "
                          f"({f['frames'][0]}-{f['frames'][-1]}) matches "
                          f"{len(matches)} timelines — dropped")
        for t in staff:
            t["stats"] = track_stats(t)
        if debug:
            for t in staff:
                s = t["stats"]
                print(f"[debug] final timeline {t['ids']}: "
                      f"frames {t['frames'][0]}-{t['frames'][-1]} "
                      f"tag {s['tag_frames']}/{s['checked']} dur {s['duration']} "
                      f"path {s['path']:.0f}")

    # ---- per-person presence (multi-instance) ----
    # Each accepted timeline is one person (S1, S2, ...). A frame can carry
    # several people at once; records are kept per person.
    staff.sort(key=lambda t: t["frames"][0])
    people = []
    for k, t in enumerate(staff):
        sid = f"S{k + 1}"
        pmap = {}
        for i, f in enumerate(t["frames"]):
            pmap[f] = (t["cx"][i], t["cy"][i],
                       t["confs"][i] if t["tag_flags"][i] else 0.0,
                       t["tag_boxes"][i], t["tag_flags"][i], 0)
        people.append({"sid": sid, "ids": t["ids"], "map": pmap,
                       "stats": t["stats"], "sig": track_signature(t),
                       "motion_frames": list(t["frames"])})

    # fill small gaps inside each person (stationary pause / occlusion);
    # interpolated rows are marked interp=1 in the outputs
    for p in people:
        fs = sorted(p["map"])
        for a, b in zip(fs, fs[1:]):
            if 0 < b - a <= cfg["merge_gap_frames"]:
                for f in range(a + 1, b):
                    if f in p["map"]:
                        continue
                    prev, nxt = p["map"][a], p["map"][b]
                    w = (f - a) / (b - a)
                    p["map"][f] = (int(prev[0] + w * (nxt[0] - prev[0])),
                                   int(prev[1] + w * (nxt[1] - prev[1])),
                                   0.0, None, False, 1)

    # stationary-person extension, per person, identity-gated (opt-in)
    if extend and people:
        cap2 = cv2.VideoCapture(video_path)
        for p in people:
            p["map"] = extend_person(cap2, cfg, median_bg, p, n_frames)
        cap2.release()

    # flatten: frame -> list of (x, y, sid, tag_conf, tag_box, tag_flag, interp)
    staff_frames = {}
    for p in people:
        for f, rec in p["map"].items():
            staff_frames.setdefault(f, []).append(
                (rec[0], rec[1], p["sid"], rec[2], rec[3], rec[4], rec[5]))

    rows = []
    for f in range(n_frames):
        for r in staff_frames.get(f, []):
            rows.append({"frame": f, "time_s": round(f / fps, 3), "present": 1,
                         "x": r[0], "y": r[1], "staff_id": r[2],
                         "tag_conf": round(r[3], 1), "interp": r[6]})

    # ---------- outputs ----------
    with open(os.path.join(out_dir, "staff_presence.csv"), "w") as fh:
        fh.write("frame,time_s,present,x,y,staff_id,tag_conf,interp\n")
        for r in rows:
            fh.write(f"{r['frame']},{r['time_s']},{r['present']},{r['x']},"
                     f"{r['y']},{r['staff_id']},{r['tag_conf']},{r['interp']}\n")

    union_frames = sorted(staff_frames)
    union_spans = _spans(union_frames)
    summary = {
        "video": os.path.basename(video_path),
        "frames": n_frames, "fps": fps,
        "duration_s": round(n_frames / fps, 2), "resolution": f"{W}x{H}",
        "n_staff": len(people),
        "staff": [{
            "staff_id": p["sid"],
            "track_ids": p["ids"],
            "intervals_frames": [list(s) for s in _spans(list(p["map"]))],
            "intervals_time": [[round(a / fps, 2), round(b / fps, 2)]
                                for a, b in _spans(list(p["map"]))],
            "intervals_motion_frames": [list(s) for s in _spans(p["motion_frames"])],
            "motion_frames": len(p["motion_frames"]),
            "interpolated_frames": len(p["map"]) - len(p["motion_frames"]),
            "present_frames": len(p["map"]),
            "tag_positive_frames": p["stats"]["tag_frames"],
            "checked_frames": p["stats"]["checked"],
            "vote": round(p["stats"]["tag_frames"] / max(1, p["stats"]["checked"]), 3),
            "path_px": round(p["stats"]["path"], 1),
            "mean_xy": [int(np.mean([r[0] for r in p["map"].values()])),
                        int(np.mean([r[1] for r in p["map"].values()]))],
        } for p in people],
        # union view (any staff member present) — kept for compatibility
        "staff_present_frames": len(union_frames),
        "staff_presence_ratio": round(len(union_frames) / n_frames, 3),
        "presence_intervals_frames": [list(s) for s in union_spans],
        "presence_intervals_time": [[round(a / fps, 2), round(b / fps, 2)]
                                    for a, b in union_spans],
        "n_all_tracks": len(mgr.tracks),
        "n_tag_fragments": len(frags),
        "timing": {"processing_s": round(t_proc, 2),
                   "fps_processing": round(n_frames / t_proc, 1),
                   "realtime_factor": round((n_frames / fps) / t_proc, 2)},
    }
    with open(os.path.join(out_dir, "staff_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # annotated video (2nd pass): each staff member in their own color
    staff_colors = [(0, 220, 0), (0, 140, 255), (255, 80, 180),
                    (200, 0, 220), (0, 200, 255)]
    if viz:
        cap = cv2.VideoCapture(video_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(os.path.join(out_dir, "staff_annotated.mp4"),
                                 fourcc, fps, (W, H))
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            recs = staff_frames.get(fi, [])
            for (x, y, w, h), (found, info) in frame_records.get(fi, []):
                hit = None
                for r in recs:
                    if abs(r[0] - (x + w // 2)) < 3 and abs(r[1] - (y + h // 2)) < 3:
                        hit = r
                        break
                if hit is not None:
                    col = staff_colors[(int(hit[2][1:]) - 1) % len(staff_colors)]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
                    cv2.putText(frame, f"STAFF {hit[2]}", (x, max(14, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                    if hit[4]:
                        tx, ty, tw, th = hit[4]
                        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th),
                                      (0, 255, 255), 1)
                else:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (140, 140, 140), 1)
            ids = ",".join(r[2] + ("*" if r[6] else "") for r in recs) or "no"
            xy = f" xy=({recs[0][0]},{recs[0][1]})" if recs else ""
            cv2.putText(frame, f"f{fi} t={fi/fps:.1f}s staff={ids}{xy}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 220, 0) if recs else (200, 200, 200), 1, cv2.LINE_AA)
            writer.write(frame)
            fi += 1
        cap.release()
        writer.release()

    # timeline image (OpenCV only): one presence band per staff member
    tl_h, tl_w = 320, 1200
    tl = np.full((tl_h, tl_w, 3), 255, np.uint8)
    n_bands = max(1, len(people))
    band_h = min(56, max(24, int(160 / n_bands)))
    for k, p in enumerate(people):
        y0 = 44 + k * (band_h + 16)
        col = staff_colors[k % len(staff_colors)]
        for f in p["map"]:
            xx = int(f / max(1, n_frames - 1) * (tl_w - 60)) + 30
            cv2.line(tl, (xx, y0), (xx, y0 + band_h), col, 2)
        cv2.putText(tl, f"{p['sid']} presence", (30, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for k, p in enumerate(people):
        col = staff_colors[k % len(staff_colors)]
        for f, rec in p["map"].items():
            if rec[2] > 0:
                xx = int(f / max(1, n_frames - 1) * (tl_w - 60)) + 30
                yy = 300 - min(float(rec[2]), 120) * 0.42
                cv2.circle(tl, (xx, int(yy)), 2, col, -1)
    cv2.putText(tl, "staff presence per frame (one band per member; *=interpolated)",
                (30, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(tl, "tag contrast when detected (a.u.)", (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.line(tl, (30, 300), (tl_w - 30, 300), (200, 200, 200), 1)
    cv2.imwrite(os.path.join(out_dir, "staff_timeline.png"), tl)

    # console report
    print("=" * 66)
    print(f"STAFF DETECTION — {os.path.basename(video_path)}")
    print(f"  frames: {n_frames}  ({n_frames/fps:.1f}s @ {fps:.0f}fps, {W}x{H})")
    print(f"  staff members: {len(people)}")
    for p in people:
        spans = _spans(list(p["map"]))
        span_txt = ", ".join(f"{a}-{b} (t={a/fps:.2f}-{b/fps:.2f}s)"
                             for a, b in spans) or "-"
        print(f"    {p['sid']}: {len(p['map'])} frames — {span_txt}")
        print(f"        tag+ {p['stats']['tag_frames']}/{p['stats']['checked']} "
              f"(vote {p['stats']['tag_frames']/max(1, p['stats']['checked']):.2f}), "
              f"path {p['stats']['path']:.0f}px")
    print(f"  union presence: {len(union_frames)}/{n_frames} frames "
          f"({len(union_frames)/n_frames*100:.1f}%)")
    print(f"  speed: {summary['timing']['fps_processing']} fps "
          f"({summary['timing']['realtime_factor']}x realtime)")
    print("=" * 66)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="input video (mp4/avi/mov)")
    ap.add_argument("--out", default="staff_out", help="output directory")
    ap.add_argument("--viz", action="store_true", help="write annotated video")
    ap.add_argument("--debug", action="store_true", help="verbose fragment log")
    ap.add_argument("--extend", action="store_true",
                    help="extend presence through stationary periods using the "
                         "stable-background model, identity-gated per person "
                         "(can still over-trigger in busy scenes)")
    args = ap.parse_args()
    run(args.video, args.out, viz=args.viz, debug=args.debug, extend=args.extend)


if __name__ == "__main__":
    main()