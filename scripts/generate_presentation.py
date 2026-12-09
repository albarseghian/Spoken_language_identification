"""Generates a 13-slide widescreen (16:9) university presentation deck with speaker notes.

Outputs written to ``outputs/presentation/``:
    - ``Spoken_Language_Identification_Presentation.pptx`` (modern PowerPoint)
    - ``Spoken_Language_Identification_Presentation.ppt``  (legacy PowerPoint via LibreOffice)
    - ``Spoken_Language_Identification_Presentation.pdf``  (PDF handout / slide preview)
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
PLOTS = ROOT / "outputs" / "plots"
PRES_DIR = ROOT / "outputs" / "presentation"

# Academic color palette
NAVY = RGBColor(15, 23, 42)        # #0F172A deep slate navy
NAVY_2 = RGBColor(30, 41, 59)      # #1E293B card dark
BLUE = RGBColor(37, 99, 235)       # #2563EB primary accent
ROYAL = RGBColor(29, 78, 216)      # #1D4ED8 deep accent
TEAL = RGBColor(13, 148, 136)      # #0D9488 emerald/teal highlight
AMBER = RGBColor(217, 119, 6)      # #D97706 warm highlight
PURPLE = RGBColor(124, 58, 237)    # #7C3AED violet accent
BG_LIGHT = RGBColor(248, 250, 252) # #F8FAFC slide light background
CARD_BG = RGBColor(255, 255, 255)  # #FFFFFF white card
SOFT_BLUE = RGBColor(239, 246, 255)# #EFF6FF highlight tint
SOFT_TEAL = RGBColor(240, 253, 250)# #F0FDFA teal tint
BORDER = RGBColor(203, 213, 225)   # #CBD5E1 subtle border
TEXT_DARK = RGBColor(15, 23, 42)   # #0F172A primary text
TEXT_MUTED = RGBColor(71, 85, 105) # #475569 secondary text
TEXT_LIGHT = RGBColor(226, 232, 240)
WHITE = RGBColor(255, 255, 255)

FONT = "Liberation Sans"
MONO = "Liberation Mono"
SLIDE_W = 13.333
SLIDE_H = 7.5
TOTAL_SLIDES = 13


# ======================================================================================
# Low-level layout helpers
# ======================================================================================
def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x: float, y: float, w: float, h: float, fill_color: RGBColor,
             border_color: RGBColor | None = None, rounded: bool = False,
             border_pt: float = 1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if rounded:
        shp.adjustments[0] = 0.04
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, x: float, y: float, w: float, h: float, text: str = "",
                size: float = 14, bold: bool = False, color: RGBColor = TEXT_DARK,
                align=PP_ALIGN.LEFT, font_name: str = FONT, italic: bool = False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x: float, y: float, w: float, h: float,
                items: list[tuple[str, str]], size: float = 13.5,
                space_after: float = 7, color: RGBColor = TEXT_DARK,
                lead_color: RGBColor = ROYAL):
    """items: list of (bold_lead, body_text)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        r0 = p.add_run()
        r0.text = "▸ "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = BLUE
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = color
    return tb


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    """Embed PNG centered inside (x, y, max_w, max_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), Inches(w), Inches(h))


def add_chrome(slide, section: str, title: str, subtitle: str, slide_num: int, notes: str) -> None:
    """Standard header banner, accent bar, footer, and speaker notes."""
    set_bg(slide, BG_LIGHT)
    # Top navy header bar
    add_rect(slide, 0, 0, SLIDE_W, 1.08, NAVY)
    add_rect(slide, 0, 1.08, SLIDE_W, 0.05, BLUE)

    # Section pill text + slide title
    add_textbox(slide, 0.55, 0.11, 10.5, 0.26, section.upper(), size=9.5, bold=True,
                color=RGBColor(96, 165, 250))
    add_textbox(slide, 0.55, 0.34, 11.8, 0.44, title, size=21.5, bold=True, color=WHITE)
    if subtitle:
        add_textbox(slide, 0.55, 0.76, 12.0, 0.26, subtitle, size=10.5, italic=True,
                    color=RGBColor(203, 213, 225))

    # Footer bar
    add_rect(slide, 0, 7.15, SLIDE_W, 0.35, RGBColor(241, 245, 249))
    add_textbox(slide, 0.55, 7.20, 9.5, 0.24,
                "Aleksandr Barseghyan  •  Data Processing 2: Analysis of Sound, Images, and Computer Vision  •  Spoken LID",
                size=8.8, color=TEXT_MUTED)
    add_textbox(slide, 11.4, 7.20, 1.4, 0.24, f"{slide_num} / {TOTAL_SLIDES}",
                size=9, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)

    ns = slide.notes_slide
    ns.notes_text_frame.text = notes


def add_kpi_card(slide, x: float, y: float, w: float, h: float, value: str, label: str,
                 sub: str = "", accent: RGBColor = BLUE, val_size: float = 23):
    add_rect(slide, x, y, w, h, CARD_BG, border_color=BORDER, rounded=True)
    add_rect(slide, x, y, 0.08, h, accent)
    add_textbox(slide, x + 0.18, y + 0.10, w - 0.26, 0.48, value, size=val_size, bold=True, color=accent)
    add_textbox(slide, x + 0.18, y + 0.58, w - 0.26, 0.30, label, size=11, bold=True, color=NAVY)
    if sub:
        add_textbox(slide, x + 0.18, y + 0.85, w - 0.26, 0.30, sub, size=9.2, color=TEXT_MUTED)


def add_styled_table(slide, x: float, y: float, w: float, h: float,
                     headers: list[str], rows: list[list[str]],
                     col_widths: list[float] | None = None,
                     highlight_rows: set[int] | None = None, font_pt: float = 10.5):
    highlight_rows = highlight_rows or set()
    shp = slide.shapes.add_table(1 + len(rows), len(headers),
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shp.table
    if col_widths:
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)
    for j, htext in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htext
        r.font.name = FONT
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        is_hi = i in highlight_rows
        bg = SOFT_BLUE if is_hi else (WHITE if i % 2 == 0 else RGBColor(248, 250, 252))
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_pt)
            r.font.bold = is_hi or j == 0
            r.font.color.rgb = ROYAL if is_hi else TEXT_DARK
    return tbl


# ======================================================================================
# Slide builders (13 slides)
# ======================================================================================
def build_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Cover / Title Slide
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    add_rect(s, 0, 0, 0.22, SLIDE_H, BLUE)
    add_rect(s, 0.22, 0, 0.07, SLIDE_H, TEAL)

    add_textbox(s, 0.9, 0.85, 11.5, 0.36,
                "MASTER'S COURSE PROJECT  •  DATA PROCESSING 2: ANALYSIS OF SOUND, IMAGES, AND COMPUTER VISION",
                size=11, bold=True, color=RGBColor(96, 165, 250))
    add_textbox(s, 0.9, 1.38, 11.6, 1.55,
                "Speaker-Disjoint Spoken Language\nIdentification Across European Languages",
                size=35, bold=True, color=WHITE)
    add_textbox(s, 0.9, 2.95, 11.3, 0.65,
                "A Comparative Study of Classical Machine Learning, 2D-CNNs with SpecAugment,\n"
                "and Attentive Bidirectional GRUs on VoxPopuli Speech",
                size=16.0, color=TEXT_LIGHT)
    add_textbox(s, 0.9, 3.74, 11.3, 0.42,
                "Presented by:  Aleksandr Barseghyan",
                size=15.5, bold=True, color=RGBColor(45, 212, 191))

    # 4 metric badges on dark cards
    badges = [
        ("4 Languages", "EN • FR • DE • ES", "Germanic & Romance families", RGBColor(59, 130, 246)),
        ("594 Speakers", "0% Speaker Overlap", "Strict 70 / 15 / 15 speaker split", RGBColor(20, 184, 166)),
        ("77.04% Test Acc", "2D-CNN + SpecAugment", "+30.99 pp over RBF-SVM baseline", RGBColor(245, 158, 11)),
        ("0.85 ms / clip", "GPU & ONNX Runtime", "100% PyTorch–ONNX parity", RGBColor(167, 139, 250)),
    ]
    for idx, (big, mid, small, col) in enumerate(badges):
        bx = 0.9 + idx * 2.95
        add_rect(s, bx, 4.35, 2.75, 1.65, NAVY_2, border_color=col, rounded=True, border_pt=1.5)
        add_textbox(s, bx + 0.16, 4.50, 2.45, 0.45, big, size=20, bold=True, color=col)
        add_textbox(s, bx + 0.16, 5.02, 2.45, 0.32, mid, size=12, bold=True, color=WHITE)
        add_textbox(s, bx + 0.16, 5.38, 2.45, 0.40, small, size=10, color=RGBColor(148, 163, 184))

    add_textbox(s, 0.9, 6.55, 11.5, 0.40,
                "Author: Aleksandr Barseghyan   |   Corpus: facebook/voxpopuli (5,438 utterances • 10,988 clips @ 16 kHz)   |   Academic Year 2026",
                size=11, color=RGBColor(148, 163, 184))
    s.notes_slide.notes_text_frame.text = (
        "Welcome everyone, my name is Aleksandr Barseghyan. Today I am presenting my end-to-end Spoken Language Identification project for Data Processing 2. "
        "We compare classical ML baselines, a 2D-CNN with SpecAugment on Log-Mel spectrograms, and an attentive BiGRU on MFCC dynamics "
        "across English, French, German, and Spanish under a strictly verified zero-overlap speaker-disjoint split."
    )

    # ------------------------------------------------------------------
    # SLIDE 2: Motivation, Problem Statement & Speaker Leakage Trap
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "1. Motivation & Problem Statement",
        "Why Speaker-Disjoint Short-Utterance LID Is Challenging",
        "Identifying spoken language within 3.0 seconds without memorizing speaker identity",
        2,
        "Explain why 3-second LID is challenging (~6-10 syllables) and highlight the #1 methodological flaw in student and benchmark LID studies: "
        "utterance-level random splitting leaks speaker voices across train and test, inflating accuracy by 15-25%."
    )
    add_rect(s, 0.55, 1.35, 6.0, 5.55, CARD_BG, border_color=BORDER, rounded=True)
    add_rect(s, 0.55, 1.35, 6.0, 0.45, NAVY)
    add_textbox(s, 0.72, 1.43, 5.6, 0.32, "Real-World Task & Acoustic Constraints", size=13, bold=True, color=WHITE)
    add_bullets(s, 0.70, 1.95, 5.7, 4.8, [
        ("Front-End Speech Routing:", "Essential for multilingual ASR, universal translators, emergency call routing, and parliamentary indexing."),
        ("Strict 3.0-Second Budget:", "At 16 kHz (48,000 samples), a clip holds only ~6–10 syllables—no lexical transcript is available."),
        ("Genealogical Proximity:", "Distinguishing Germanic (English vs. German) and Romance (French vs. Spanish) speech relies on subtle formant transitions, fricative spectra, and syllable rhythm."),
        ("High Nuisance Variance:", "Speaker pitch (F0), vocal tract length, gender, accent, and microphone gain often dominate raw spectral distance."),
    ], size=13, space_after=10)

    add_rect(s, 6.80, 1.35, 5.98, 2.62, SOFT_BLUE, border_color=BLUE, rounded=True, border_pt=1.5)
    add_textbox(s, 7.00, 1.48, 5.6, 0.35, "Crucial Methodological Trap: Speaker Leakage",
                size=14, bold=True, color=ROYAL)
    add_bullets(s, 6.96, 1.88, 5.65, 2.0, [
        ("Naive Random Split (Flawed):", "Splitting utterances randomly puts the same speaker in Train & Test → network becomes a Speaker ID classifier (inflated >90% accuracy)."),
        ("Our Protocol (Strict Disjoint):", "Group all recordings by speaker_id BEFORE splitting (70 / 15 / 15) → 0 shared speakers across splits."),
    ], size=12.5, space_after=8)

    add_rect(s, 6.80, 4.18, 5.98, 2.72, CARD_BG, border_color=BORDER, rounded=True)
    add_rect(s, 6.80, 4.18, 5.98, 0.45, TEAL)
    add_textbox(s, 6.98, 4.26, 5.6, 0.32, "Research Questions Addressed", size=13, bold=True, color=WHITE)
    add_bullets(s, 6.96, 4.74, 5.65, 2.1, [
        ("RQ1 (Representations):", "How much discriminative power is lost when collapsing time into summary statistics vs. frame sequences vs. 2D spectrograms?"),
        ("RQ2 (Architectures):", "Do 2D spectro-temporal convolutions + SpecAugment outperform attentive BiGRUs on unseen speakers?"),
        ("RQ3 (Deployment):", "Can we achieve real-time (<10 ms) portable CPU inference via ONNX with zero accuracy loss?"),
    ], size=12.2, space_after=6, lead_color=TEAL)

    # ------------------------------------------------------------------
    # SLIDE 3: End-to-End System Architecture
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "2. System Design",
        "End-to-End Modular Pipeline Architecture",
        "Reproducible Python/PyTorch codebase (seed = 42) from raw Hugging Face Parquet shards to ONNX & CLI inference",
        3,
        "Walk through the five modular stages of the repository: dataset.py, features.py, models.py, train.py, and evaluate.py, "
        "all orchestrated from a single CLI entrypoint main.py."
    )
    stages = [
        ("1. Data & Split", "src/dataset.py", BLUE, [
            "VoxPopuli Parquet",
            "EN, FR, DE, ES",
            "Round-robin cap=20",
            "Speaker-grouped",
            "70 / 15 / 15 split",
            "Zero-overlap assert",
        ]),
        ("2. Audio DSP", "16 kHz • 3.0 s", TEAL, [
            "Mono downmixing",
            "SoXR 16 kHz resample",
            "Silence trim (30 dB)",
            "Peak norm (0.95)",
            "Train: ≤4×3s crops",
            "Eval: 1 center crop",
        ]),
        ("3. Acoustic Front-End", "src/features.py", PURPLE, [
            "STFT 1024 / hop 256",
            "188 frames / 3.0 s",
            "Log-Mel: 64 × 188",
            "MFCC+Δ+ΔΔ: 120×188",
            "Summary stats: 480-d",
            "300 DPI EDA plots",
        ]),
        ("4. Three Model Families", "src/models.py", AMBER, [
            "RF (500 trees) + SVM",
            "2D-CNN (1.36M params)",
            "Utterance CMN +",
            "SpecAugment masking",
            "BiGRU (1.15M params)",
            "Bahdanau Attention",
        ]),
        ("5. Eval & Deployment", "src/evaluate.py", ROYAL, [
            "Disk checkpoint reload",
            "93 unseen speakers",
            "Macro P / R / F1",
            "ONNX opset-17 export",
            "100% ONNX parity",
            "main.py --predict CLI",
        ]),
    ]
    for i, (head, sub, col, lines) in enumerate(stages):
        sx = 0.50 + i * 2.50
        add_rect(s, sx, 1.45, 2.32, 4.25, CARD_BG, border_color=col, rounded=True, border_pt=1.5)
        add_rect(s, sx, 1.45, 2.32, 0.72, col)
        add_textbox(s, sx + 0.10, 1.51, 2.12, 0.34, head, size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s, sx + 0.10, 1.84, 2.12, 0.26, sub, size=9.8, color=TEXT_LIGHT, align=PP_ALIGN.CENTER, font_name=MONO)
        for k, line in enumerate(lines):
            add_textbox(s, sx + 0.12, 2.32 + k * 0.52, 2.08, 0.44, f"• {line}", size=11.3, color=TEXT_DARK)
        if i < len(stages) - 1:
            add_textbox(s, sx + 2.30, 3.25, 0.22, 0.5, "➜", size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    add_rect(s, 0.50, 5.92, 12.32, 0.98, NAVY_2, rounded=True)
    add_textbox(s, 0.72, 6.02, 11.9, 0.32,
                "Unified Reproducible CLI Entrypoint  (deterministic seed = 42 across Python, NumPy & CUDA):",
                size=11, bold=True, color=RGBColor(96, 165, 250))
    add_textbox(s, 0.72, 6.38, 11.9, 0.40,
                "$ python main.py --stage all    |    $ python main.py --predict outputs/demo_samples/demo_fr.wav    |    $ python main.py --smoke-test",
                size=10.1, color=WHITE, font_name=MONO)

    # ------------------------------------------------------------------
    # SLIDE 4: Dataset & Speaker-Disjoint Split Verification
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "3. Dataset & Partitioning",
        "VoxPopuli Corpus & Zero-Overlap Speaker-Disjoint Split",
        "5,438 utterances → 10,988 three-second segments across 594 distinct European Parliament speakers",
        4,
        "Highlight why VoxPopuli was chosen over FLEURS (no speaker_id column) and Common Voice (gated token). "
        "Point out the verified zero speaker intersection numbers and how 3-second multi-segment cropping augments training without speaker leakage."
    )
    add_kpi_card(s, 0.55, 1.30, 2.90, 1.18, "5,438", "Unique Utterances", "10,988 3.0-s segments total", BLUE)
    add_kpi_card(s, 3.65, 1.30, 2.90, 1.18, "594", "Distinct Speakers", "411 Train • 90 Val • 93 Test", TEAL)
    add_kpi_card(s, 6.75, 1.30, 2.90, 1.18, "0 Speakers", "Cross-Split Leakage", "|Train∩Test| = |Train∩Val| = 0", AMBER)
    add_kpi_card(s, 9.85, 1.30, 2.93, 1.18, "69.4 / 15.4 / 15.1", "Realized Split %", "Target: 70% / 15% / 15%", PURPLE, val_size=18.5)

    add_rect(s, 0.55, 2.65, 7.35, 4.30, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s, PLOTS / "class_distribution.png", 0.65, 2.75, 7.15, 4.10)

    add_styled_table(
        s, 8.05, 2.65, 4.73, 3.05,
        ["Language", "Train Segs (Spk)", "Val (Spk)", "Test (Spk)"],
        [
            ["English", "2,473 (196)", "245 (42)", "214 (47)"],
            ["French", "2,450 (96)", "207 (20)", "223 (27)"],
            ["German", "2,240 (82)", "217 (19)", "210 (18)"],
            ["Spanish", "2,163 (71)", "170 (13)", "176 (12)"],
            ["Global Total", "9,326 (411)", "839 (90)", "823 (93)"],
        ],
        col_widths=[1.23, 1.40, 1.05, 1.05],
        highlight_rows={4},
        font_pt=10.0,
    )
    add_rect(s, 8.05, 5.82, 4.73, 1.13, SOFT_TEAL, border_color=TEAL, rounded=True)
    add_textbox(s, 8.20, 5.90, 4.45, 0.98,
                "Why VoxPopuli? Public Hugging Face Parquet access (no auth gate) + verified speaker_id annotations (absent in FLEURS). "
                "Round-robin cap of 20 clips/speaker prevents dominant voices.",
                size=10.2, color=TEXT_DARK)

    # ------------------------------------------------------------------
    # SLIDE 5: Signal Preprocessing & Acoustic Feature Engineering
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "4. Signal Processing & Acoustic Features",
        "Audio Standardization & Multi-Representation Feature Extraction",
        "Comparing 2D time-frequency Log-Mel spectrograms, frame-level MFCC dynamics, and collapsed summary statistics",
        5,
        "Explain the DSP preprocessing parameters and show the visual differences in Figure 2 across English, French, German, and Spanish: "
        "high-frequency fricative energy in German/English vs. clear vowel harmonic bars in French/Spanish."
    )
    add_rect(s, 0.55, 1.32, 4.35, 5.62, CARD_BG, border_color=BORDER, rounded=True)
    add_rect(s, 0.55, 1.32, 4.35, 0.44, NAVY)
    add_textbox(s, 0.72, 1.39, 4.0, 0.30, "DSP & Feature Specifications", size=12.5, bold=True, color=WHITE)
    add_bullets(s, 0.68, 1.86, 4.10, 5.0, [
        ("Waveform Prep:", "Mono @ 16,000 Hz (soxr_hq), silence trim (top_db = 30), peak norm (0.95), fixed 3.0 s = 48,000 samples."),
        ("STFT Framing:", "n_fft = 1024 (64 ms Hann window), hop_length = 256 (16 ms stride) → T = 188 frames."),
        ("1) Log-Mel (64 × 188):", "64 Mel filterbanks [20–8,000 Hz] in dB (80 dB range) → feeds 2D-CNN."),
        ("2) MFCC+Δ+ΔΔ (120 × 188):", "40 static MFCCs + 1st (Δ velocity) & 2nd (ΔΔ acceleration) derivatives → feeds BiGRU."),
        ("3) MFCC Moments (480-d):", "Temporal mean, std, min, max across 120 channels + StandardScaler → feeds RF & SVM."),
    ], size=11.6, space_after=8)

    add_rect(s, 5.08, 1.32, 7.70, 5.62, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s, PLOTS / "feature_comparison.png", 5.16, 1.40, 7.54, 5.46)

    # ------------------------------------------------------------------
    # SLIDE 6: Corpus-Level Acoustic Profiles (Why Static Pooling Fails)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "4. Exploratory Acoustic Analysis",
        "Why Static Time-Averaging Fails: Corpus Spectral & MFCC Profiles",
        "Heavy overlap in long-term average spectra motivates joint spectro-temporal neural modeling",
        6,
        "Point to the overlapping 95% confidence interval curves: when we average over time, English, French, German, and Spanish "
        "look nearly identical except for minor mid-band vowel energy in Spanish. Phonotactics live in the transitions over time!"
    )
    add_rect(s, 0.55, 1.32, 12.23, 3.85, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s, PLOTS / "mean_feature_profiles.png", 0.68, 1.40, 11.96, 3.68)

    cards = [
        ("Spectral Overlap Across Speakers",
         "Time-averaged Mel and MFCC curves overlap heavily across the 411 training speakers; inter-speaker pitch/timbre variance exceeds inter-language static mean shifts.",
         BLUE),
        ("Subtle Vowel Energy Tilt",
         "Spanish exhibits slightly higher mean energy in the 500 Hz–2.5 kHz vowel formant band, explaining its higher precision even in simpler models.",
         TEAL),
        ("Key Takeaway for Modeling",
         "Discriminating Germanic vs. Romance speech requires capturing local 2D formant trajectories, consonant release bursts, and syllable timing—not global averages.",
         AMBER),
    ]
    for i, (ctitle, cbody, col) in enumerate(cards):
        cx = 0.55 + i * 4.14
        add_rect(s, cx, 5.34, 3.95, 1.60, CARD_BG, border_color=col, rounded=True, border_pt=1.3)
        add_rect(s, cx, 5.34, 0.08, 1.60, col)
        add_textbox(s, cx + 0.18, 5.42, 3.68, 0.32, ctitle, size=12, bold=True, color=col)
        add_textbox(s, cx + 0.18, 5.76, 3.68, 1.10, cbody, size=10.5, color=TEXT_DARK)

    # ------------------------------------------------------------------
    # SLIDE 7: Three Model Architectures Compared
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "5. Model Architectures",
        "Three Modeling Paradigms Implemented & Benchmarked",
        "Classical ML on cepstral moments vs. 2D spectro-temporal CNN vs. Attentive Bidirectional GRU",
        7,
        "Contrast the inductive biases of the three architectures: time-collapsed kernel/tree learners, 2D local time-frequency pattern detectors "
        "with utterance CMN and SpecAugment, and sequential recurrent modeling with Bahdanau additive temporal attention."
    )
    arch_cols = [
        ("1. Classical ML Baselines", "480-d MFCC Summary Stats", AMBER, [
            ("StandardScaler:", "Zero-mean, unit-variance fit strictly on Train split."),
            ("Random Forest:", "500 CART trees, max_features='sqrt', balanced class priors."),
            ("RBF-Kernel SVM:", "C = 10.0, gamma = 'scale', balanced weights + 5-fold Platt sigmoid probability calibration."),
            ("Inductive Bias:", "Treats utterance as a static bag-of-moments (ignores temporal phoneme ordering)."),
        ]),
        ("2. Option A — LanguageCNN", "Log-Mel (64 × 188) • 1.36M Params", BLUE, [
            ("Embedded Normalizer + CMN:", "Dataset z-norm buffer + per-utterance Mel-band mean subtraction removes mic/channel coloration."),
            ("SpecAugment (Train):", "Random freq mask (F=8) & time mask (T=20) prevents harmonic memorization."),
            ("4× Conv2d Blocks:", "[Conv3×3 → BN → ReLU → MaxPool2×2 → Dropout2d(0.08)] × (64→128→256→384)."),
            ("Classifier Head:", "AdaptiveAvgPool2d(1) → Linear(384→256) → ReLU → Dropout(0.35) → 4 logits."),
        ]),
        ("3. Option B — LanguageBiGRU", "MFCC+Δ+ΔΔ (120 × 188) • 1.15M Params", TEAL, [
            ("Embedded Normalizer:", "Per-channel z-score buffers + 2× train-time temporal masks (T=20 frames)."),
            ("2-Layer BiGRU Encoder:", "Hidden size H = 192 per direction (384-d bi-contextual states), dropout = 0.35."),
            ("Bahdanau Attention Pool:", "α_t = softmax(vᵀ tanh(W h_t)) weights informative syllabic nuclei over micro-pauses."),
            ("Classifier Head:", "LayerNorm(384) → Linear(384→192) → ReLU → Dropout(0.40) → 4 logits."),
        ]),
    ]
    for i, (atitle, asub, col, bullets) in enumerate(arch_cols):
        ax = 0.55 + i * 4.14
        add_rect(s, ax, 1.35, 3.95, 5.58, CARD_BG, border_color=col, rounded=True, border_pt=1.5)
        add_rect(s, ax, 1.35, 3.95, 0.74, col)
        add_textbox(s, ax + 0.14, 1.41, 3.68, 0.34, atitle, size=14, bold=True, color=WHITE)
        add_textbox(s, ax + 0.14, 1.76, 3.68, 0.26, asub, size=10.2, color=TEXT_LIGHT, font_name=MONO)
        add_bullets(s, ax + 0.12, 2.20, 3.72, 4.65, bullets, size=11.4, space_after=9, lead_color=col)

    # ------------------------------------------------------------------
    # SLIDE 8: Training Dynamics, Regularization & Convergence
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "6. Training Dynamics & Regularization",
        "Optimization Protocol & Learning Curves (2D-CNN vs. BiGRU)",
        "AdamW + label smoothing (0.1) + ReduceLROnPlateau + early stopping on speaker-disjoint validation accuracy",
        8,
        "Compare the two training curves: SpecAugment + utterance CMN gives 2D-CNN smooth generalization up to 81.88% validation accuracy at epoch 62, "
        "whereas BiGRU fits MFCC sequences rapidly (peaking at epoch 12 with 74.49% val accuracy) before early stopping triggers at epoch 26."
    )
    add_rect(s, 0.55, 1.32, 8.20, 5.62, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s, PLOTS / "training_curves.png", 0.65, 1.40, 8.00, 5.46)

    add_rect(s, 8.92, 1.32, 3.86, 5.62, CARD_BG, border_color=BORDER, rounded=True)
    add_rect(s, 8.92, 1.32, 3.86, 0.44, NAVY)
    add_textbox(s, 9.08, 1.39, 3.55, 0.30, "Training & Ablation Takeaways", size=12.5, bold=True, color=WHITE)
    add_bullets(s, 9.02, 1.88, 3.68, 4.95, [
        ("Optimizer & Loss:", "AdamW (lr = 1e-3, wd = 1e-3), batch = 64, grad clip = 5.0, Cross-Entropy with label smoothing ε = 0.1."),
        ("2D-CNN Convergence:", "Peaks at Epoch 62 with 81.88% validation accuracy as LR anneals (1e-3 → 5e-4 → 2.5e-4)."),
        ("BiGRU Early Stopping:", "Rapid convergence to 74.49% val accuracy at Epoch 12; early stopping halts training at Epoch 26."),
        ("CMN Ablation Finding:", "Utterance mean subtraction boosts Log-Mel CNN generalization, whereas static z-norm works best for zero-mean Δ/ΔΔ MFCCs (+3.3 pp on BiGRU)."),
        ("Data Scaling Gain:", "Scaling from 700 → 1,500 clips/lang lifted CNN test accuracy from 65.35% → 77.04% (+11.69 pp)."),
    ], size=11.0, space_after=8)

    # ------------------------------------------------------------------
    # SLIDE 9: Overall Test-Set Performance & Latency Benchmark
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "7. Quantitative Evaluation",
        "Unseen Speaker-Disjoint Test Set Performance & Latency",
        "Evaluated on 823 held-out utterances from 93 completely unseen speakers (reloaded from models/)",
        9,
        "Present the main benchmark table and bar chart. Emphasize the clear progression: RF (36.2%) -> SVM (46.1%) -> BiGRU (69.4%) -> 2D-CNN (77.04%), "
        "and note that 2D-CNN forward pass takes just 0.85 ms on GPU and 6.35 ms on CPU via ONNX."
    )
    add_styled_table(
        s, 0.55, 1.30, 12.23, 2.35,
        ["Model Architecture", "Input Representation", "Params", "Val Acc", "Test Acc", "Macro Prec", "Macro Rec", "Macro F1", "Model ms"],
        [
            ["Random Forest (500 trees)", "MFCC summary stats (480)", "—", "35.64%", "36.21%", "0.3704", "0.3553", "0.3514", "119.81 ms"],
            ["SVM (RBF Kernel, Calibrated)", "MFCC summary stats (480)", "—", "46.36%", "46.05%", "0.4696", "0.4528", "0.4530", "5.68 ms"],
            ["BiGRU + Bahdanau Attention", "MFCC+Δ+ΔΔ (120×188)", "1.15M", "74.49%", "69.38%", "0.7008", "0.6899", "0.6908", "4.30 ms"],
            ["2D-CNN + CMN + SpecAugment", "Log-Mel (64×188)", "1.36M", "81.88%", "77.04%", "0.7847", "0.7634", "0.7675", "0.85 ms"],
            ["2D-CNN [ONNX Runtime CPU]", "Log-Mel (64×188)", "1.36M", "81.88%", "77.04%", "0.7847", "0.7634", "0.7675", "6.35 ms"],
        ],
        col_widths=[2.75, 2.35, 0.90, 1.00, 1.05, 1.08, 1.05, 1.00, 1.05],
        highlight_rows={3, 4},
        font_pt=10.2,
    )
    add_rect(s, 0.55, 3.80, 12.23, 3.18, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s, PLOTS / "model_comparison_bar.png", 0.68, 3.86, 11.96, 3.06)

    # ------------------------------------------------------------------
    # SLIDE 10: Per-Language Metrics & Confusion Matrix Analysis
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "7. Error Analysis & Linguistic Interpretation",
        "Confusion Matrices & Genealogical Error Structure",
        "2D-CNN achieves the highest F1 on every language; remaining errors follow Germanic vs. Romance families",
        10,
        "Walk through the confusion matrices. Point out how classical baselines collapse toward French, while 2D-CNN produces a clean diagonal. "
        "Highlight the linguistic insight: remaining confusions are intra-family (Germanic EN<->DE, Romance ES->FR), while cross-family DE->ES is 0.48%!"
    )
    add_rect(s, 0.55, 1.32, 8.05, 5.62, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s, PLOTS / "confusion_matrices.png", 0.63, 1.40, 7.88, 5.46)

    add_styled_table(
        s, 8.75, 1.32, 4.03, 2.55,
        ["Language", "SVM F1", "BiGRU F1", "CNN F1"],
        [
            ["English (214)", "0.491", "0.691", "0.753"],
            ["French (223)", "0.526", "0.750", "0.828"],
            ["German (210)", "0.395", "0.619", "0.738"],
            ["Spanish (176)", "0.401", "0.703", "0.751"],
            ["Macro Avg", "0.453", "0.691", "0.768"],
        ],
        col_widths=[1.33, 0.90, 0.90, 0.90],
        highlight_rows={4},
        font_pt=10.0,
    )

    add_rect(s, 8.75, 4.02, 4.03, 2.92, CARD_BG, border_color=BLUE, rounded=True, border_pt=1.3)
    add_textbox(s, 8.90, 4.10, 3.75, 0.30, "Linguistic Error Insights", size=12.5, bold=True, color=ROYAL)
    add_bullets(s, 8.86, 4.44, 3.82, 2.45, [
        ("Best Class — French:", "88.3% recall, 0.828 F1 (distinctive nasal vowels & uvular /ʁ/)."),
        ("Highest Precision — Spanish:", "90.4% precision on 2D-CNN (rapid syllable-timed vowel formants)."),
        ("Genealogical Clustering:", "Primary off-diagonals are intra-Germanic (EN↔DE) and intra-Romance (ES→FR); cross-family DE→ES is ~0% (1/210 clips)."),
    ], size=10.6, space_after=6)

    # ------------------------------------------------------------------
    # SLIDE 11: Model Persistence, ONNX Deployment & Live CLI Demo
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "8. Engineering & Portable Deployment",
        "Self-Contained Checkpointing, ONNX Export & Live Demo CLI",
        "Zero-dependency CPU inference via ONNX Runtime + sliding-window WAV/MP3 CLI predictor",
        11,
        "Demonstrate that this is a deployable system, not a notebook: checkpoints embed normalization buffers, label mappings, and DSP parameters; "
        "ONNX export matches CUDA PyTorch to 2.4e-6; and main.py --predict scores live WAV/MP3 files with >99.5% confidence."
    )
    add_rect(s, 0.55, 1.35, 5.75, 5.55, CARD_BG, border_color=BORDER, rounded=True)
    add_rect(s, 0.55, 1.35, 5.75, 0.45, TEAL)
    add_textbox(s, 0.72, 1.43, 5.4, 0.30, "Persisted Artifacts in models/ & ONNX Parity", size=12.8, bold=True, color=WHITE)
    add_bullets(s, 0.68, 1.92, 5.50, 4.9, [
        ("Classical Baselines (joblib):", "baseline_scaler.joblib, baseline_rf.joblib, baseline_svm.joblib + metadata JSON."),
        ("PyTorch Checkpoints (.pt):", "cnn_best.pt (16 MB) & bigru_best.pt (14 MB) bundle state_dict, optimizer, epoch, val_accuracy, id2label/label2id, feature_config, and FeatureNormalizer buffers."),
        ("Portable ONNX Graph (5.2 MB):", "best_lid_model.onnx exported at opset 17 with dynamic batch axis."),
        ("Verified Numerical Parity:", "max |p_torch − p_onnx| = 2.41 × 10⁻⁶ across all 823 test clips → 100.00% argmax agreement at 6.35 ms/clip on CPU."),
        ("Automated Smoke Test:", "python main.py --smoke-test validates shapes, split assertions, checkpoints & ONNX in <25 s."),
    ], size=11.5, space_after=8, lead_color=TEAL)

    # Terminal mockup for Live CLI Demo
    add_rect(s, 6.50, 1.35, 6.28, 5.55, NAVY, border_color=BLUE, rounded=True, border_pt=1.5)
    add_rect(s, 6.50, 1.35, 6.28, 0.42, NAVY_2)
    add_textbox(s, 6.70, 1.42, 5.9, 0.28, "●  ●  ●   Live Presentation Demo — Unseen Test Speakers",
                size=11, bold=True, color=RGBColor(148, 163, 184), font_name=MONO)
    cli_output = (
        "$ python main.py --predict outputs/demo_samples/demo_fr.wav\n"
        "Model     : cnn (cnn_best.pt, val acc 0.819)\n"
        "Audio     : 3.0 s after trimming, 1 x 3-s window(s)\n"
        "----------------------------------------------------\n"
        "  French      99.57%  ##############################\n"
        "  Spanish      0.15%\n"
        "  German       0.15%\n"
        "  English      0.13%\n"
        "----------------------------------------------------\n"
        "Predicted : FRENCH (99.6%)   |  cuda\n\n"
        "$ python main.py --predict outputs/demo_samples/demo_de.wav\n"
        "  German      99.91%  ##############################\n"
        "Predicted : GERMAN (99.9%)\n\n"
        "$ python main.py --predict outputs/demo_samples/demo_en.wav\n"
        "  English     99.56%  ##############################\n"
        "Predicted : ENGLISH (99.6%)\n\n"
        "$ python main.py --predict outputs/demo_samples/demo_es.wav\n"
        "  Spanish     99.85%  ##############################\n"
        "Predicted : SPANISH (99.8%)"
    )
    add_textbox(s, 6.70, 1.86, 5.95, 4.95, cli_output, size=9.6, color= RGBColor(167, 243, 208), font_name=MONO)

    # ------------------------------------------------------------------
    # SLIDE 12: Limitations & Future Directions
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(
        s, "9. Discussion & Future Work",
        "Current Limitations & Next-Generation Extensions",
        "From 3-second parliamentary speech toward open-domain multilingual foundation models",
        12,
        "Discuss realistic limitations honestly—L2 non-native English accents in European Parliament speeches and isolated 3-second clip length—"
        "and outline concrete technical extensions such as wav2vec 2.0 XLS-R / Whisper encoders and expanding to Armenian."
    )
    add_rect(s, 0.55, 1.35, 5.95, 5.55, CARD_BG, border_color=AMBER, rounded=True, border_pt=1.4)
    add_rect(s, 0.55, 1.35, 5.95, 0.46, AMBER)
    add_textbox(s, 0.72, 1.43, 5.6, 0.30, "Current Domain & Acoustic Limitations", size=13, bold=True, color=WHITE)
    add_bullets(s, 0.70, 1.98, 5.65, 4.75, [
        ("L2 Accent Overlap in Parliament:", "VoxPopuli English includes non-native European MEPs speaking English with German or French phonology, accounting for part of the EN↔DE confusion."),
        ("Short 3.0-Second Context:", "Isolated 3.0 s windows containing shared proper nouns ('European Parliament', 'Commission') offer ambiguous lexical cues."),
        ("Clean Plenary Acoustics:", "Trained on parliamentary booth microphones; far-field street noise or telephony codecs (8 kHz) would benefit from noise/RIR augmentation."),
    ], size=12.2, space_after=12, lead_color=AMBER)

    add_rect(s, 6.80, 1.35, 5.98, 5.55, CARD_BG, border_color=BLUE, rounded=True, border_pt=1.4)
    add_rect(s, 6.80, 1.35, 5.98, 0.46, BLUE)
    add_textbox(s, 6.98, 1.43, 5.6, 0.30, "Future Research & Engineering Roadmap", size=13, bold=True, color=WHITE)
    add_bullets(s, 6.96, 1.98, 5.65, 4.75, [
        ("Self-Supervised Speech Backbones:", "Fine-tune wav2vec 2.0 XLS-R or Whisper-tiny encoder features with attentive statistics pooling (ECAPA-TDNN) to exceed 95% speaker-disjoint accuracy."),
        ("Multi-Window Utterance Aggregation:", "Averaging sliding 3-s windows over 6–9 s recordings (already built into predict_file) sharply reduces single-window variance."),
        ("Broader Typological Coverage:", "Extend inventory beyond Indo-European to Armenian, Georgian, and Arabic by combining speaker-tagged corpora + MUSAN noise augmentation."),
        ("Quantized Edge Inference:", "INT8 static quantization of best_lid_model.onnx for <2 ms mobile/embedded voice routing."),
    ], size=12.0, space_after=10, lead_color=ROYAL)

    # ------------------------------------------------------------------
    # SLIDE 13: Conclusions & Summary
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    add_rect(s, 0, 0, 0.22, SLIDE_H, BLUE)
    add_rect(s, 0.22, 0, 0.07, SLIDE_H, TEAL)

    add_textbox(s, 0.9, 0.65, 11.5, 0.32, "10. CONCLUSION & SUMMARY OF CONTRIBUTIONS",
                size=11, bold=True, color=RGBColor(96, 165, 250))
    add_textbox(s, 0.9, 1.05, 11.6, 0.58,
                "Key Takeaways — Speaker-Disjoint Spoken Language Identification",
                size=23.5, bold=True, color=WHITE)

    summary_points = [
        ("1. Rigorous Zero-Leakage Benchmark:",
         "Grouped 5,438 VoxPopuli utterances across 594 speakers into a verified speaker-disjoint 70/15/15 split (|Train ∩ Test| = 0), measuring true language generalization rather than speaker memorization."),
        ("2. Clear Representation & Architecture Hierarchy:",
         "2D-CNN + Utterance CMN + SpecAugment on Log-Mel spectrograms (77.04% test / 81.88% val)  >  Attentive 2-Layer BiGRU on MFCC+Δ+ΔΔ (69.38%)  >  RBF-SVM (46.05%)  >  Random Forest (36.21%)."),
        ("3. Linguistically Meaningful Error Structure:",
         "2D-CNN wins every language (up to 0.828 F1 on French, 90.4% precision on Spanish), with residual confusions restricted to genealogical neighbors (Germanic EN↔DE, Romance ES→FR)."),
        ("4. Production-Ready Real-Time Deployment:",
         "0.85 ms/clip GPU inference and 6.35 ms/clip portable ONNX Runtime CPU inference with 100.0% PyTorch parity (max |Δp| = 2.41e-6) and a ready-to-run live demo CLI."),
    ]
    for idx, (lead, body) in enumerate(summary_points):
        sy = 1.92 + idx * 1.06
        add_rect(s, 0.9, sy, 11.6, 0.92, NAVY_2, border_color=RGBColor(59, 130, 246), rounded=True)
        add_textbox(s, 1.12, sy + 0.09, 11.2, 0.30, lead, size=13.5, bold=True, color=RGBColor(96, 165, 250))
        add_textbox(s, 1.12, sy + 0.41, 11.2, 0.44, body, size=11.5, color=TEXT_LIGHT)

    add_textbox(s, 0.9, 6.38, 11.6, 0.55,
                "Thank You!  •  Aleksandr Barseghyan  •  Questions & Live CLI Demo  (python main.py --predict ...)",
                size=14.5, bold=True, color=RGBColor(45, 212, 191), align=PP_ALIGN.CENTER)
    s.notes_slide.notes_text_frame.text = (
        "Wrap up with the four core takeaways: strict zero-speaker-overlap evaluation, a +31 percentage point gain from 2D spectro-temporal CNNs "
        "with SpecAugment over classical baselines, linguistically interpretable intra-family confusions, and sub-millisecond GPU / 6.35 ms ONNX CPU deployment. "
        "Invite questions and offer to run live CLI predictions on unseen-speaker WAV samples."
    )

    return prs


def main() -> None:
    PRES_DIR.mkdir(parents=True, exist_ok=True)
    pptx_path = PRES_DIR / "Spoken_Language_Identification_Presentation.pptx"
    ppt_path = PRES_DIR / "Spoken_Language_Identification_Presentation.ppt"
    pdf_path = PRES_DIR / "Spoken_Language_Identification_Presentation.pdf"

    prs = build_deck()
    prs.save(str(pptx_path))

    # Convert .pptx -> legacy .ppt and .pdf using LibreOffice headless
    for fmt in ("ppt", "pdf"):
        subprocess.run(
            ["libreoffice", "--headless", "--convert-to", fmt, "--outdir", str(PRES_DIR), str(pptx_path)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    for p in (pptx_path, ppt_path, pdf_path):
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
