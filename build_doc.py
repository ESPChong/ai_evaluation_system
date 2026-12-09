"""Build the 1-2 page solution-design PDF (FootfallCam staff identification).

Portable: pure ReportLab, no skill-folder dependencies. Fonts resolve per
platform (Linux FreeSerif -> macOS Times New Roman -> ReportLab built-ins).
Figures are read from --figs (default staff_out/figures); missing figures
are skipped gracefully.

    python build_doc.py                       # writes Staff_Identification_Design_Brief.pdf
    python build_doc.py --out brief.pdf --figs staff_out/figures
"""
import argparse
import os

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, Image, KeepTogether, HRFlowable,
                                 CondPageBreak)

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None

# ---------------------------------------------------------------- fonts
_FONT_CANDIDATES = {
    "serif": [
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    ],
    "serif-b": [
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    ],
    "serif-i": [
        "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ],
}
# built-in fallbacks (always present in ReportLab)
_BUILTIN = {"serif": "Times-Roman", "serif-b": "Times-Bold",
            "serif-i": "Times-Italic", "mono": "Courier"}


def _resolve_fonts():
    out = {}
    for key, paths in _FONT_CANDIDATES.items():
        name = _BUILTIN[key]
        for p in paths:
            if os.path.exists(p):
                try:
                    pdfmetrics.registerFont(TTFont(key, p))
                    name = key
                    break
                except Exception:
                    pass
        out[key] = name
    registerFontFamily(out["serif"], normal=out["serif"], bold=out["serif-b"],
                       italic=out["serif-i"], boldItalic=out["serif-b"])
    return out


F = _resolve_fonts()
SERIF, SERIF_B, SERIF_I, MONO = F["serif"], F["serif-b"], F["serif-i"], F["mono"]

# ---------------------------------------------------------------- palette
from reportlab.lib import colors

SECTION_BG = colors.HexColor('#f2f1f0')
HEADER_FILL = colors.HexColor('#504933')
BORDER = colors.HexColor('#cfcab8')
ICON = colors.HexColor('#8c7e52')
ACCENT = colors.HexColor('#87702a')
TEXT_PRIMARY = colors.HexColor('#1c1c1a')
TEXT_MUTED = colors.HexColor('#78766f')

# ---------------------------------------------------------------- document
ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="Staff_Identification_Design_Brief.pdf")
ap.add_argument("--figs", default="staff_out/figures")
args = ap.parse_args()
OUT = args.out
FIGS = args.figs
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)

MARGIN = 0.75 * inch
TOP, BOTTOM = 0.72 * inch, 0.62 * inch
PAGE_W, PAGE_H = A4
AVAIL_W = PAGE_W - 2 * MARGIN
AVAIL_H = PAGE_H - TOP - BOTTOM

DOC_TITLE = "Staff Identification from 3D-Sensor Footage"


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont(SERIF, 7.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(MARGIN, PAGE_H - 40, DOC_TITLE)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 40, "Solution design brief")
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(1.4)
    canvas.line(MARGIN, PAGE_H - 46, PAGE_W - MARGIN, PAGE_H - 46)
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(MARGIN, 38, PAGE_W - MARGIN, 38)
    canvas.setFont(SERIF, 7.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(MARGIN, 27, "FootfallCam AI evaluation - classical CV solution")
    canvas.drawRightString(PAGE_W - MARGIN, 27, str(canvas.getPageNumber()))
    canvas.restoreState()


doc = SimpleDocTemplate(
    OUT, pagesize=A4,
    leftMargin=MARGIN, rightMargin=MARGIN, topMargin=TOP, bottomMargin=BOTTOM,
    title=DOC_TITLE, author="Z.ai", creator="Z.ai",
    subject="Classical CV pipeline design brief: two staff members identified by "
            "name tag + clothing signature in 3D-sensor video",
)

# ---------------------------------------------------------------- styles
S = {
    "title": ParagraphStyle("title", fontName=SERIF, fontSize=21, leading=25,
                            textColor=TEXT_PRIMARY, alignment=TA_LEFT, spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName=SERIF_I, fontSize=10.5,
                               leading=14.5, textColor=TEXT_MUTED, alignment=TA_LEFT,
                               spaceAfter=6),
    "meta": ParagraphStyle("meta", fontName=SERIF, fontSize=8.2, leading=11.5,
                           textColor=ICON, alignment=TA_LEFT),
    "h": ParagraphStyle("h", fontName=SERIF, fontSize=13.5, leading=16,
                        textColor=TEXT_PRIMARY, spaceBefore=6, spaceAfter=2),
    "body": ParagraphStyle("body", fontName=SERIF, fontSize=9.8, leading=13.2,
                           textColor=TEXT_PRIMARY, alignment=TA_JUSTIFY, spaceAfter=4.5),
    "bullet": ParagraphStyle("bullet", fontName=SERIF, fontSize=9.4, leading=12.4,
                             textColor=TEXT_PRIMARY, alignment=TA_LEFT,
                             leftIndent=10, bulletIndent=0, spaceAfter=3,
                             bulletFontName=SERIF),
    "caption": ParagraphStyle("caption", fontName=SERIF, fontSize=8.2, leading=10.5,
                              textColor=TEXT_MUTED, alignment=TA_CENTER, spaceBefore=2),
    "stat": ParagraphStyle("stat", fontName=SERIF, fontSize=15, leading=18,
                           textColor=ACCENT, alignment=TA_CENTER),
    "statlab": ParagraphStyle("statlab", fontName=SERIF, fontSize=7.6, leading=10,
                              textColor=TEXT_MUTED, alignment=TA_CENTER),
    "code": ParagraphStyle("code", fontName=MONO, fontSize=7.8, leading=10.8,
                           textColor=TEXT_PRIMARY, alignment=TA_LEFT),
}


def heading(num, text):
    return [
        CondPageBreak(AVAIL_H * 0.14),
        Paragraph(f"<b>{num}.  {text}</b>", S["h"]),
        HRFlowable(width="100%", color=ACCENT, thickness=1.1,
                   spaceBefore=0, spaceAfter=6),
    ]


def embed(path, max_w, max_h):
    """Figure scaled to fit; returns None if the file is missing."""
    if not os.path.exists(path):
        return None
    if PILImage is not None:
        ow, oh = PILImage.open(path).size
    else:  # rough fallback: assume 2:1
        ow, oh = 2000, 1000
    r = min(max_w / ow, max_h / oh, 1.0)
    return Image(path, width=ow * r, height=oh * r)


def figure(path, cap, max_w, max_h):
    im = embed(path, max_w, max_h)
    if im is None:
        return []
    return [KeepTogether([im, Paragraph(cap, S["caption"])])]


story = []

# ================================================================ title band
story.append(Paragraph(f"<b>{DOC_TITLE}</b>", S["title"]))
story.append(Paragraph(
    "A pure OpenCV pipeline that identifies each name-tagged staff member separately, "
    "reports their exact presence frames, and tracks x-y per person - fully offline, "
    "CPU only, 2.4x faster than real time.",
    S["subtitle"]))
story.append(Paragraph(
    "APPROACH  classical CV: background subtraction + name-tag verification + "
    "clothing-signature identity + temporal voting  ·  "
    "STACK  numpy + OpenCV, zero model downloads  ·  "
    "RUNTIME  60.4 fps on this clip (Apple-Silicon-class CPU)",
    S["meta"]))
story.append(HRFlowable(width="100%", color=ACCENT, thickness=2.2,
                        spaceBefore=6, spaceAfter=8))

# ================================================================ 1. problem
story.extend(heading(1, "Problem and key insight"))
story.append(Paragraph(
    "The 3D sensor watches a retail floor from the ceiling: the sample clip is 960 x 720 "
    "at 25 fps (1,341 frames) with about 25 people in view, most of them seated. "
    "<b>Two staff members</b> - one in a light shirt, one in a dark jacket - walk the "
    "corridor at overlapping times, and each wears a name tag that from overhead reads "
    "as a 10-20 px high-contrast striped rectangle on the torso (bright badge on the "
    "dark jacket, dark badge on the light shirt). Two properties make a classical "
    "solution viable: the sensor is fixed, so background subtraction cleanly isolates "
    "moving people; and the tag's invariant is polarity-agnostic local contrast, not "
    "color. The hard part is identity: the two members share one corridor, so "
    "time-and-space linking alone cannot tell <i>same person paused</i> from "
    "<i>different person took over the spot</i> - the exact ambiguity that would "
    "merge two people into one timeline.", S["body"]))

# ================================================================ 2. method
story.extend(heading(2, "Method"))
story.append(Paragraph(
    "Four always-on stages plus one optional mode (Figure 1). Every threshold is "
    "resolution-relative and lives in one CONFIG dict, so the pipeline transfers to "
    "other sensor clips with minimal retuning.", S["body"]))

story.extend(figure(os.path.join(FIGS, "fig_pipeline.png"),
                    "Figure 1 - Pipeline. Four always-on stages; the dashed bar is the "
                    "optional stationary-extension mode.",
                    AVAIL_W * 0.94, 104))
story.append(Spacer(1, 6))

comp = [
    ("Person detection.", "MOG2 subtraction (history 300), shadow removal, open + "
     "dilate, then person-sized connected components; furniture and seated people "
     "never form blobs."),
    ("Name-tag verification.", "A high-pass filter (gray minus a 41 px box blur) "
     "extracts small high-contrast patches; a candidate must be tag-sized (8-55 px), "
     "rectangular (aspect 0.4-2.8), striped (inner sigma >= 20), at least 60% on-body, "
     "and at least 50 gray levels brighter or darker than its surround. One filter set "
     "covers both polarities."),
    ("Multi-staff identity gate.", "Every person blob carries a clothing signature: "
     "an 8-bin hue + 8-bin value histogram of the blob, masked to the person. Two "
     "records are the same person only if their histograms intersect at >= 0.62 "
     "similarity AND their mean brightness differs by <= 25 levels (measured on this "
     "footage: same-person pairs differ by <= 22, different people by >= 26 - "
     "intersection alone cannot split them, a shared dark-hair peak keeps it ~0.67). "
     "The signature gates frame-to-frame linking, fragment chaining (strongest-first, "
     "so a weak 'bridge' fragment can never fuse two people) and the attachment of "
     "leftover sightings to an established person. A sighting that matches both "
     "members is dropped as ambiguous rather than guessed."),
    ("Staff decision.", "A timeline is staff only if the tag fires in at least 10% of "
     "checkable frames and moves like a walker (>= 5.6 s duration, >= 400 px path). "
     "Short stationary fragments and flickering lookalikes (logos, monitors, "
     "reflections) never accumulate and are rejected."),
    ("Stationary extension (optional, --extend).", "At span edges, differencing "
     "against the clip's temporal-median scene model keeps presence alive while a "
     "member stands still, identity-gated per person; off by default in cluttered "
     "scenes where seated people shift."),
]
for lead, text in comp:
    story.append(Paragraph(f"<b>{lead}</b> {text}", S["body"]))

# ================================================================ 3. results
story.extend(heading(3, "Results on sample.mp4"))
stat_data = [
    [Paragraph("<b>2 staff members</b>", S["stat"]),
     Paragraph("<b>S1  4.60 - 53.60 s</b>", S["stat"]),
     Paragraph("<b>S2  12.96 - 51.92 s</b>", S["stat"]),
     Paragraph("<b>60.4 fps</b>", S["stat"])],
    [Paragraph("detected separately, one timeline each", S["statlab"]),
     Paragraph("light shirt - 1,226 frames (91.4% of clip)", S["statlab"]),
     Paragraph("dark jacket - 975 frames (72.7%)", S["statlab"]),
     Paragraph("processing speed, 2.4x realtime on CPU", S["statlab"])],
]
st = Table(stat_data, colWidths=[AVAIL_W / 4.0] * 4, hAlign="CENTER")
st.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), SECTION_BG),
    ("BOX", (0, 0), (-1, -1), 1, ACCENT),
    ("LINEBEFORE", (1, 0), (3, -1), 0.5, BORDER),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, 0), 4),
    ("BOTTOMPADDING", (0, 1), (-1, 1), 4),
    ("TOPPADDING", (0, 1), (-1, 1), 1),
    ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
]))
story.append(st)
story.append(Spacer(1, 8))

f2 = embed(os.path.join(FIGS, "fig_results.png"), AVAIL_W * 0.66, 172)
f3 = embed(os.path.join(FIGS, "fig_evidence.jpg"), AVAIL_W * 0.30, 172)
if f2 is not None:
    cells = [[f2, f3] if f3 is not None else [f2, ""]]
    caps = [Paragraph(
        "Figure 2 - tracked positions (top left), presence per frame with "
        "detected/interpolated spans (top right), x(t)/y(t) with tag sightings "
        "(gold)", S["caption"])]
    if f3 is not None:
        caps.append(Paragraph("Figure 3 - the two doc-snapshot moments, tag boxed, "
                               "test-document snapshot inset", S["caption"]))
    row = Table(cells, colWidths=[AVAIL_W * 0.67, AVAIL_W * 0.31], hAlign="CENTER")
    row.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(KeepTogether([row] + caps))
story.append(Spacer(1, 4))

story.append(Paragraph(
    "<b>Validation.</b> The test document's own snapshots are crops of this clip: "
    "normalized cross-correlation places snapshot 1 at frame 860 (t = 34.4 s, score "
    "0.999) and snapshot 2 at frame 428 (t = 17.1 s) - they are <b>two different "
    "people</b> (snapshot 1: the dark jacket; snapshot 2: the light shirt), and each "
    "falls inside its own member's interval. The tag verifier fired on 127/435 "
    "checkable frames for S1 (vote 0.29, path 13,870 px) and 144/520 for S2 (vote "
    "0.28, path 19,280 px); their mean blob brightness differs by ~50 levels "
    "(85 vs 36), which is what the identity gate keys on.", S["body"]))

# ================================================================ 4. robustness
story.extend(heading(4, "Robustness, limits, and the production path"))
bullets = [
    ("<b>On-the-spot demo.</b> numpy + opencv-python only, no network, no GPU; runs "
     "from a plain venv on any laptop (macOS Apple Silicon included). On a new clip, "
     "retune at most two or three values using --debug, which prints per-fragment tag "
     "votes and the pairwise clothing-similarity table."),
    ("<b>Known limits.</b> Motion-based presence ends when a member stands perfectly "
     "still; pauses up to 10 s are bridged by interpolation and every such row is "
     "flagged interp=1 in the CSV (977 detected vs 1,224 interpolated rows on this "
     "clip). --extend covers longer stillness but can over-trigger where seated "
     "people shift. Tags below 8 px are unverifiable."),
    ("<b>Identity limits.</b> The clothing signature separates people while they wear "
     "distinguishable clothing (true here: light vs dark). If two members wore "
     "identical uniforms, hue/value histograms could not split them and tag-level "
     "IDs (printed pattern) would be needed - beyond a classical offline scope. "
     "Ambiguous duplicate sightings are dropped, never guessed."),
    ("<b>Production path.</b> With the sensor's depth, map x-y to floor coordinates "
     "via homography. At fleet scale, swap the tag filter for a tiny CNN trained on "
     "auto-mined torso crops - the identity and voting layers stay unchanged."),
]
for b in bullets:
    story.append(Paragraph(b, S["bullet"], bulletText="-"))

# ================================================================ 5. run it
story.extend(heading(5, "Run it anywhere (offline, CPU)"))
code_lines = [
    "# macOS (Apple Silicon) / Linux / Windows - plain venv, no internet needed",
    "python3 -m venv .venv && source .venv/bin/activate",
    "pip install -r requirements.txt        # opencv-python, numpy (+ matplotlib, reportlab)",
    "python staff_detector.py upload/sample.mp4 --out staff_out --viz",
    "python fig_results.py                  # figures from staff_out/",
    "python build_doc.py                    # this PDF",
]
code_tbl = Table([[Paragraph(l.replace(" ", " "), S["code"])] for l in code_lines],
                 colWidths=[AVAIL_W], hAlign="CENTER")
code_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), SECTION_BG),
    ("LINEBEFORE", (0, 0), (0, -1), 2.2, ACCENT),
    ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ("TOPPADDING", (0, 0), (-1, -1), 1.2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2),
]))
story.append(code_tbl)

doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("built", OUT)