"""
Version 2 : lecture plus fiable des coupes pressiométriques.

Dépend de extractor.py (fonctions bas niveau : rendu, OCR, géométrie).

Améliorations par rapport à la version 1 :
- Pl est identifié par la couleur (bleu) ; Pf / Em par la position (rouge).
- Pics isolés détectés (ex. 64,8 -> 4,3 -> 64,8) : nouvelle lecture ciblée,
  sinon valeur marquée « suspect ».
- Lithologie : vocabulaire fermé + correspondance floue ; sinon case vide
  et texte brut conservé dans « Lithologie brute ».
- Nom du sondage : lecture plus tolérante (SP_Reta_001, SP_Reta001, O/0, I/1...).
- Colonne « À vérifier » avec la raison de chaque doute ; noms en double signalés.
- Excel : lignes à vérifier surlignées en jaune.
"""
import difflib
import re
from collections import Counter
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

import extractor as base
from extractor import (
    PageSkip, OCR_AVAILABLE, SYMBOL_BAND, TEXT_BAND_FRAC,
    render, find_vertical_lines, find_plot_frame, detect_pink_lines,
    detect_symbol_changes, native_words, read_words, reread_numbers,
    parse_value, cluster_1d, cx, cy, join_words, clean_label, fitz,
)

# Vocabulaire des lithologies. À compléter avec la légende réelle des coupes.
# « Calcaire dure » apparaissait dans la v1 : vérifier s'il faut « Calcaire dur ».
LITHO_VOCAB = [
    "Terre végétale", "Tuf calcaire", "Argile à matrice rocheuse",
    "Sable à matrice rocheuse", "Roche schisteuse dure", "Roche granitique grise",
    "Roche conglomératique", "Calcaire massif", "Calcaire dure",
    "Argile graveleux", "Sable graveleux", "Argile", "Argile sableuse",
    "Sable argileux", "Alluvions",
]
_VOCAB_LOWER = {v.lower(): v for v in LITHO_VOCAB}

# SP_Reta_001 / SP_Reta001 / SP_Reta0O1 ...
NAME_RE = re.compile(r"S\s*P\s*[_\-\s.]?\s*([A-Za-z]{3,8})\s*[_\-\s.]?\s*([0-9OoIl|!SZB]{3})")
DIGIT_FIX = str.maketrans("OoIl|!SZB", "001111528")

BLUE_MIN = 35        # B - R au-delà duquel une valeur est considérée bleue
SPIKE_EM_RATIO = 5   # Em : facteur par rapport aux deux voisins
SPIKE_PL_ABS = 2.5   # Pl : écart absolu (MPa) par rapport aux deux voisins


# --------------------------------------------------------------------------- #
# Couleur et contrôle de cohérence
# --------------------------------------------------------------------------- #
def word_colour(arr, w):
    """Renvoie 'bleu', 'rouge' ou 'noir' selon les pixels sombres de la boîte du mot."""
    l, t, r, b = (int(round(v)) for v in w[:4])
    sub = arr[max(t, 0):max(b, 0), max(l, 0):max(r, 0)].reshape(-1, 3).astype(np.int16)
    ink = sub[sub.min(axis=1) < 170] if sub.size else sub
    if len(ink) < 3:
        return "noir"
    R, G, B = ink.mean(axis=0)
    if B - R > BLUE_MIN:
        return "bleu"
    if R - G > BLUE_MIN and R - B > BLUE_MIN:
        return "rouge"
    return "noir"


def is_spike(v, neighbours, col):
    """Vrai si v s'écarte fortement des DEUX voisins (pic isolé)."""
    if col == "Em":
        return all(v > SPIKE_EM_RATIO * n or v < n / SPIKE_EM_RATIO for n in neighbours)
    return all(abs(v - n) > SPIKE_PL_ABS for n in neighbours)


def check_spikes(rows, col, dark):
    """Pour chaque valeur suspecte : nouvelle lecture ; si ça ne suffit pas, on signale."""
    for i, r in enumerate(rows):
        p = r[col]
        if p is None:
            continue
        nb = [rows[j][col]["val"] for j in (i - 1, i + 1)
              if 0 <= j < len(rows) and rows[j][col] is not None]
        if len(nb) < 2 or not is_spike(p["val"], nb, col):
            continue
        cands = [parse_value(t, col) for t in reread_numbers(dark, p["w"])]
        good = [c for c in cands if c is not None and not is_spike(c, nb, col)]
        if good:
            r["flags"].append(f"{col} relu ({p['val']:g} -> {good[0]:g})")
            p["val"] = good[0]
        else:
            r["flags"].append(f"{col} suspect ({p['val']:g})")


# --------------------------------------------------------------------------- #
# Nom du sondage et lithologie
# --------------------------------------------------------------------------- #
def normalise_name(prefix, digits):
    return f"SP_{prefix}_{digits.translate(DIGIT_FIX)}"


def read_name(page, dark, rect):
    if page is not None:
        m = NAME_RE.search(page.get_text("text"))
        if m:
            return normalise_name(m.group(1), m.group(2))
    x0, y0, x1, y1 = (int(v) for v in rect)
    crop = dark[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if crop.size == 0:
        return ""
    # plusieurs essais : agrandissement et seuils différents
    for scale, psm, thr in ((1, 6, 150), (2, 6, 150), (2, 11, 170), (3, 6, 160), (3, 11, 140)):
        c = crop
        if scale > 1:
            c = np.array(Image.fromarray(crop).resize(
                (crop.shape[1] * scale, crop.shape[0] * scale), Image.BICUBIC))
        ws = base.ocr_crop(c, (0, 0, c.shape[1], c.shape[0]), psm=psm, lang="fra", thr=thr)
        text = " ".join(w[4] for w in sorted(ws, key=lambda w: (round(cy(w) / 15), w[0])))
        m = NAME_RE.search(text)
        if m:
            return normalise_name(m.group(1), m.group(2))
    return ""


def match_litho(raw):
    """Renvoie (libellé reconnu ou '', douteux?)."""
    key = raw.lower().strip()
    if not re.findall(r"[a-zà-ÿ]{3,}", key):
        return "", True
    if key in _VOCAB_LOWER:
        return _VOCAB_LOWER[key], False
    m = difflib.get_close_matches(key, list(_VOCAB_LOWER), n=1, cutoff=0.6)
    if m:
        return _VOCAB_LOWER[m[0]], False
    return "", True


def _join_flag(s, msg):
    return msg if not s else f"{s}; {msg}"


# --------------------------------------------------------------------------- #
# Analyse d'une page
# --------------------------------------------------------------------------- #
def analyze_page(page, page_no, step=0.5, assign="axe", compact_names=True):
    arr = render(page)
    H, W, _ = arr.shape
    dark = arr.min(axis=2)
    ink = dark < 225
    ri, gi, bi = (arr[:, :, k].astype(np.int16) for k in range(3))
    pink = (ri >= 200) & ((ri - gi) >= 15) & ((ri - bi) >= 15)
    gray_ink = ink & ~pink

    # ---- colonnes
    lines = find_vertical_lines(ink, int(0.30 * H))
    if len(lines) < 4:
        raise PageSkip("colonnes de mesures introuvables (pas une coupe ?)")
    xs = [l[0] for l in lines]
    L = xs[-4:]
    widths = np.diff(L)
    if widths.min() <= 0 or widths.max() / widths.min() > 2.5:
        raise PageSkip("colonnes Pf / Pl / Em incohérentes")
    Wm = L[3] - L[0]
    lith_hi = L[0] - 0.285 * Wm
    if len(xs) >= 6 and abs((L[0] - xs[-6]) - 0.285 * Wm) < 0.08 * Wm:
        lith_hi = xs[-6]
    text_lo = lith_hi - TEXT_BAND_FRAC * Wm

    # ---- axe de profondeur
    top, bottom = find_plot_frame(gray_ink, L[0] + 6, L[3] - 6)
    strip = (lith_hi - 0.80 * Wm, top - 4, lith_hi - 0.62 * Wm, bottom + 0.02 * H)
    lab = read_words(page, dark, strip, psm=11, whitelist="0123456789", thr=150)
    ests = [(cy(w) - top) / int(w[4]) for w in lab
            if re.fullmatch(r"\d{1,2}", w[4]) and 4 <= int(w[4]) <= 40]
    dmax = 16.0
    if len(ests) >= 3 and np.median(ests) > 0:
        c = round((bottom - top) / float(np.median(ests)))
        if 5 <= c <= 40:
            dmax = float(c)
    a = (bottom - top) / dmax

    # ---- nom du sondage
    flags_page = []
    raw_name = read_name(page, dark, (lith_hi - 0.20 * Wm, top - 0.25 * (bottom - top), L[3], top))
    if raw_name:
        name = base.format_name(raw_name, compact_names)
    else:
        name = f"page_{page_no}"
        flags_page.append("nom non lu")

    # ---- valeurs : couleur (bleu = Pl) puis position
    vrect = (L[0] + 5, top + 3, L[3] + 3, bottom - 3)
    vws = read_words(page, dark, vrect, psm=11, whitelist="0123456789.,", thr=140,
                     erase_cols=(L[1], L[2]))
    has_native = bool(native_words(page, vrect))
    pts = []
    for w in vws:
        x, y = cx(w), cy(w)
        if word_colour(arr, w) == "bleu":
            col = "Pl"
        else:
            col = "Pf" if x < L[1] else ("Pl" if x < L[2] else "Em")
        texts = [w[4]] if has_native else [w[4]] + reread_numbers(dark, w)
        parsed = [parse_value(t, col) for t in texts]
        votes = Counter(v for v in parsed if v is not None)
        if not votes:
            continue
        best = max(votes.values())
        val = next(v for v in parsed if v is not None and votes[v] == best)
        pts.append({"y": y, "x": x, "col": col, "val": val, "w": w})
    if not pts:
        raise PageSkip("aucune valeur détectée")

    rows = []
    for grp in cluster_1d(pts, key=lambda p: p["y"], tol=0.4 * a):
        row = {"y": float(np.mean([p["y"] for p in grp])), "flags": []}
        for col in ("Pf", "Pl", "Em"):
            c = sorted((p for p in grp if p["col"] == col), key=lambda p: p["x"])
            row[col] = c[0] if c else None
        rows.append(row)

    # ---- contrôle de cohérence (pics isolés)
    check_spikes(rows, "Pl", dark)
    check_spikes(rows, "Em", dark)

    # ---- limites des couches : traits roses, sinon changement de symbole
    lo, hi = top + 0.1 * a, bottom - 0.1 * a
    bnds = [y for y in detect_pink_lines(arr, lith_hi - 0.50 * Wm, lith_hi - 0.05 * Wm, top, bottom)
            if lo < y < hi]
    how = "traits"
    if not bnds:
        how = "symboles"
        sx0, sx1 = lith_hi - SYMBOL_BAND[0] * Wm, lith_hi - SYMBOL_BAND[1] * Wm
        bnds = [y for y in detect_symbol_changes(dark, sx0, sx1, top, bottom, a) if lo < y < hi]
    bnds = sorted(bnds)
    edges = [top] + bnds + [bottom]
    bnd_depth = [round(((y - top) / a) / 0.5) * 0.5 for y in bnds]

    layers = []  # (libellé, texte brut, douteux)
    for t, bt in zip(edges[:-1], edges[1:]):
        raw = clean_label(join_words(read_words(
            page, dark, (text_lo, t + 2, lith_hi - 3, bt - 2), psm=6, lang="fra", thr=150)))
        label, doubtful = match_litho(raw)
        layers.append((label, raw, doubtful))

    # ---- lignes de sortie
    out = []
    for r in rows:
        d = max(step, round(((r["y"] - top) / a) / step) * step)
        if assign == "axe":
            idx = sum(1 for bd in bnd_depth if bd < d - 1e-6)
        else:
            idx = sum(1 for e in bnds if e < r["y"])
        idx = min(idx, len(layers) - 1)
        label, raw, doubtful = layers[idx]

        pf = r["Pf"]["val"] if r["Pf"] else np.nan
        pl = r["Pl"]["val"] if r["Pl"] else np.nan
        em = r["Em"]["val"] if r["Em"] else np.nan

        flags = list(flags_page) + r["flags"]
        if np.isnan(pl):
            flags.append("Pl manquant")
        elif pl > 8.5:
            flags.append(f"Pl élevé ({pl:g})")
        if np.isnan(em):
            flags.append("Em manquant")
        elif em < 1 or em > 5000:
            flags.append(f"Em hors plage ({em:g})")
        if doubtful:
            flags.append("lithologie non reconnue")

        out.append({
            "Nom du sondage": name,
            "Profondeur (m)": d,
            "Lithologie": label,
            "Pf (MPa)": pf,
            "Pl* (MPa)": pl,
            "Em (MPa)": em,
            "Page": page_no,
            "À vérifier": "; ".join(flags),
            "Lithologie brute": raw,
        })

    zones, prev = [], 0.0
    for bd, (lab_, _, _) in zip(bnd_depth + [dmax], layers):
        zones.append(f"{prev:g}-{bd:g} {lab_}")
        prev = bd
    info = {
        "page": page_no,
        "sondage": name,
        "source": "texte" if has_native else "ocr",
        "essais": len(rows),
        "limites": f"{len(bnds)} ({how})",
        "couches": zones,
    }
    return out, info


# --------------------------------------------------------------------------- #
# PDF complet
# --------------------------------------------------------------------------- #
COLUMNS = ["Nom du sondage", "Profondeur (m)", "Lithologie", "Pf (MPa)", "Pl* (MPa)",
           "Em (MPa)", "Page", "À vérifier", "Lithologie brute"]


def process_pdf(pdf_bytes, step=0.5, assign="axe", compact_names=True, progress=None):
    if not OCR_AVAILABLE:
        raise RuntimeError("pytesseract / Pillow non installés (voir requirements.txt et packages.txt).")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_rows, infos, skipped = [], [], []
    n = len(doc)
    for i in range(n):
        try:
            rows, info = analyze_page(doc[i], i + 1, step, assign, compact_names)
            all_rows.extend(rows)
            infos.append(info)
        except PageSkip as e:
            skipped.append((i + 1, str(e)))
        except Exception as e:
            skipped.append((i + 1, f"erreur : {e}"))
        if progress:
            progress((i + 1) / n)
    doc.close()

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    if df.empty:
        return df, infos, skipped

    # Un même nom sur plusieurs pages : probablement une lecture erronée. On signale.
    for name, grp in df.groupby("Nom du sondage"):
        pages = sorted(grp["Page"].unique())
        if len(pages) > 1:
            msg = f"nom en double (pages {', '.join(map(str, pages))})"
            df.loc[grp.index, "À vérifier"] = df.loc[grp.index, "À vérifier"].map(
                lambda s: _join_flag(s, msg))
    return df, infos, skipped


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    from openpyxl.styles import PatternFill

    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Pressiometre")
        ws = writer.sheets["Pressiometre"]
        headers = [c.value for c in ws[1]]
        k = headers.index("À vérifier") if "À vérifier" in headers else None
        fill = PatternFill("solid", fgColor="FFF2CC")
        if k is not None:
            for row in ws.iter_rows(min_row=2):
                if row[k].value:
                    for c in row:
                        c.fill = fill
        for col_cells in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(width + 3, 40)
    return out.getvalue()
