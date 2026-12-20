"""
chart.py — Draw the benchmark's headline chart from a results file.

Field accuracy per document type: the table-grounded pipeline against the same regex
given the full text but no table structure. Writes a light and a dark SVG so the README
can show the one matching the reader's GitHub theme.

Usage::

    python -m benchmark.chart                      # from benchmark/results/latest.json
    python -m benchmark.chart --results x.json --out docs/images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
TYPES = [("invoice", "Invoice"), ("receipt", "Receipt"), ("bank_statement", "Bank statement"),
         ("payslip", "Payslip")]

# Validated default palette, categorical slots 1 and 2 (see the dataviz reference palette).
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "series": ("#257de0", "#f47230")},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#333333",
             "series": ("#338ced", "#e76624")},
}
SERIES = ("Table-grounded pipeline", "Same regex, text only")
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def _bar(x: float, y: float, width: float, height: float, color: str, radius: float = 4) -> str:
    """A bar anchored to the baseline with rounded top corners only."""
    r = min(radius, height / 2, width / 2)
    bottom = y + height
    return (f'<path d="M{x:.1f},{bottom:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} '
            f'H{x + width - r:.1f} Q{x + width:.1f},{y:.1f} {x + width:.1f},{y + r:.1f} V{bottom:.1f} Z" '
            f'fill="{color}"/>')


def svg(result: dict, theme: str) -> str:
    t = THEMES[theme]
    slices = result["slices"]["doc_type"]
    width, height = 760, 380
    left, right, top, bottom = 56, 24, 96, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    baseline = top + plot_h

    def y_of(value: float) -> float:
        return top + plot_h * (1 - value)

    docs = result["overall"]["documents"]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-labelledby="title desc" font-family="{FONT}">',
        '<title id="title">Field accuracy by document type</title>',
        f'<desc id="desc">Share of printed fields extracted correctly from {docs} labelled documents: '
        + "; ".join(f"{label} {slices[key]['fields']['accuracy'] * 100:.0f}% with tables, "
                    f"{slices[key]['baseline_text_only']['accuracy'] * 100:.0f}% text only"
                    for key, label in TYPES if key in slices) + ".</desc>",
        f'<rect width="{width}" height="{height}" rx="12" fill="{t["surface"]}"/>',
        f'<text x="{left}" y="36" font-size="18" font-weight="600" fill="{t["text"]}">'
        "Field accuracy by document type</text>",
        f'<text x="{left}" y="58" font-size="13" fill="{t["muted"]}">{docs} labelled documents (EN/DE, PDF/DOCX/XLSX/CSV) '
        "· LLM off · higher is better</text>",
    ]
    # legend
    lx = left
    for name, color in zip(SERIES, t["series"], strict=False):
        out.append(f'<rect x="{lx}" y="72" width="12" height="12" rx="3" fill="{color}"/>')
        out.append(f'<text x="{lx + 18}" y="82.5" font-size="13" fill="{t["text"]}">{name}</text>')
        lx += 18 + len(name) * 7.4 + 24
    # recessive grid and axis labels
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        y = y_of(tick)
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{t["grid"]}" '
                   f'stroke-width="1"/>')
        out.append(f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="12" text-anchor="end" fill="{t["muted"]}">'
                   f"{tick * 100:.0f}%</text>")
    # bars
    group_w = plot_w / len(TYPES)
    bar_w, gap = 44, 2
    for i, (key, label) in enumerate(TYPES):
        if key not in slices:
            continue
        values = (slices[key]["fields"]["accuracy"], slices[key]["baseline_text_only"]["accuracy"])
        cx = left + group_w * (i + 0.5)
        x0 = cx - bar_w - gap / 2
        for j, (value, color) in enumerate(zip(values, t["series"], strict=False)):
            x = x0 + j * (bar_w + gap)
            y = y_of(value)
            out.append(_bar(x, y, bar_w, baseline - y, color))
            out.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 7:.1f}" font-size="13" font-weight="600" '
                       f'text-anchor="middle" fill="{t["text"]}">{value * 100:.0f}%</text>')
        out.append(f'<text x="{cx:.1f}" y="{baseline + 24}" font-size="13" text-anchor="middle" fill="{t["text"]}">'
                   f"{label}</text>")
        out.append(f'<text x="{cx:.1f}" y="{baseline + 41}" font-size="11" text-anchor="middle" '
                   f'fill="{t["muted"]}">{slices[key]["documents"]} docs</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{baseline}" y2="{baseline}" stroke="{t["muted"]}" '
               'stroke-width="1"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(Path(__file__).parent / "results" / "latest.json"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "images"))
    args = parser.parse_args(argv)
    result = json.loads(Path(args.results).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (out / f"benchmark-{theme}.svg").write_text(svg(result, theme), encoding="utf-8")
    print(f"wrote benchmark-light.svg and benchmark-dark.svg to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
