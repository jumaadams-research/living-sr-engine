"""PRISMA 2020 flow diagram, drawn as SVG directly from pipeline counts."""
from __future__ import annotations

from html import escape


def _box(x, y, w, h, lines, fill="#ffffff", stroke="#2b4c7e", bold_first=True):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="1.6"/>']
    ty = y + 24
    for i, line in enumerate(lines):
        weight = "700" if (i == 0 and bold_first) else "400"
        out.append(f'<text x="{x + 14}" y="{ty}" font-size="14" font-weight="{weight}" '
                   f'fill="#1f2937">{escape(line)}</text>')
        ty += 20
    return "\n".join(out)


def _arrow(x1, y1, x2, y2):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#2b4c7e" stroke-width="1.6" '
            f'marker-end="url(#ah)"/>')


def svg(c: dict, title: str = "PRISMA 2020 flow diagram") -> str:
    """``c`` keys: identified (dict source->n), duplicates, screened, excluded_ta,
    sought, not_retrieved, assessed, excluded_ft (dict reason->n), included,
    included_ma, awaiting (optional)."""
    src = "; ".join(f"{k}: {v}" for k, v in c["identified"].items())
    total_id = sum(c["identified"].values())
    ft = c.get("excluded_ft", {}) or {}
    ft_lines = [f"Reports excluded (n = {sum(ft.values())})"] + [f"  {r}: {n}" for r, n in ft.items()]
    W, LX, RX, BW, RW = 980, 40, 560, 440, 380
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 900" '
             f'font-family="Nunito, Segoe UI, Helvetica, Arial, sans-serif">',
             '<defs><marker id="ah" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">'
             '<path d="M0,0 L10,4 L0,8 z" fill="#2b4c7e"/></marker></defs>',
             f'<text x="{LX}" y="30" font-size="20" font-weight="800" fill="#2b4c7e">{escape(title)}</text>']
    y = 60
    parts.append(_box(LX, y, BW, 90, [f"Records identified (n = {total_id})", src[:60], src[60:120]],
                      fill="#eef4ff"))
    parts.append(_box(RX, y, RW, 70, [f"Duplicates removed (n = {c['duplicates']})",
                                       "fuzzy DOI / PMID / title matching"], fill="#fff7ed",
                      stroke="#c2410c"))
    parts.append(_arrow(LX + BW, y + 40, RX, y + 40))
    parts.append(_arrow(LX + BW / 2, y + 90, LX + BW / 2, y + 130))
    y = 190
    parts.append(_box(LX, y, BW, 70, [f"Records screened (n = {c['screened']})",
                                      "active learning + human decisions"]))
    parts.append(_box(RX, y, RW, 70, [f"Records excluded (n = {c['excluded_ta']})",
                                       "title / abstract"], fill="#fff7ed", stroke="#c2410c"))
    parts.append(_arrow(LX + BW, y + 35, RX, y + 35))
    parts.append(_arrow(LX + BW / 2, y + 70, LX + BW / 2, y + 110))
    y = 300
    parts.append(_box(LX, y, BW, 60, [f"Reports sought for retrieval (n = {c['sought']})"]))
    parts.append(_box(RX, y, RW, 60, [f"Reports not retrieved (n = {c.get('not_retrieved', 0)})"],
                      fill="#fff7ed", stroke="#c2410c"))
    parts.append(_arrow(LX + BW, y + 30, RX, y + 30))
    parts.append(_arrow(LX + BW / 2, y + 60, LX + BW / 2, y + 100))
    y = 400
    parts.append(_box(LX, y, BW, 60, [f"Reports assessed for eligibility (n = {c['assessed']})"]))
    h = 30 + 20 * len(ft_lines)
    parts.append(_box(RX, y, RW, h, ft_lines, fill="#fff7ed", stroke="#c2410c"))
    parts.append(_arrow(LX + BW, y + 30, RX, y + 30))
    parts.append(_arrow(LX + BW / 2, y + 60, LX + BW / 2, y + 120))
    y = 520
    lines = [f"Studies included in review (n = {c['included']})",
             f"Studies in meta-analysis (n = {c['included_ma']})"]
    if c.get("awaiting"):
        lines.append(f"Awaiting full-text extraction (n = {c['awaiting']})")
    parts.append(_box(LX, y, BW, 30 + 20 * len(lines), lines, fill="#ecfdf5", stroke="#047857"))
    parts.append("</svg>")
    return "\n".join(parts)
