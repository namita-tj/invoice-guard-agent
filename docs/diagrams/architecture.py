"""
architecture.py — Draw the README's architecture diagram (light and dark SVG).

Usage::

    python docs/diagrams/architecture.py      # writes docs/images/architecture-{light,dark}.svg
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
W, H = 1400, 820
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "line": "#8a8a8a",
              "pipeline": "#257de0", "agent": "#6a4ce2", "memory": "#00a07f", "human": "#f47230", "output": "#008a17"},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "line": "#7a7a7a",
             "pipeline": "#338ced", "agent": "#9887ef", "memory": "#00a888", "human": "#e76624", "output": "#0aac23"},
}


class Svg:
    def __init__(self, theme: str):
        self.t = THEMES[theme]
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=12, weight=400, color="text", anchor="start") -> None:
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{self.t[color]}" '
                 f'text-anchor="{anchor}">{escape(s)}</text>')

    def box(self, x, y, w, h, title, lines=(), accent="pipeline", title_size=14) -> None:
        c = self.t[accent]
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{c}" fill-opacity="0.09" '
                 f'stroke="{c}" stroke-width="1.5"/>')
        self.add(f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2.5" fill="{c}"/>')
        self.text(x + 16, y + 24, title, size=title_size, weight=600)
        for i, line in enumerate(lines):
            self.text(x + 16, y + 44 + i * 17, line, size=12, color="muted")

    def arrow(self, points, label=None, label_at=None, dashed=False, color="line", anchor="middle") -> None:
        d = "M" + " L".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{self.t[color]}" stroke-width="1.6"{dash} '
                 f'marker-end="url(#head-{color})"/>')
        if label:
            lx, ly = label_at or points[len(points) // 2]
            self.text(lx, ly, label, size=11, color="muted", anchor=anchor)

    def render(self) -> str:
        markers = "".join(
            f'<marker id="head-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{self.t[name]}"/></marker>'
            for name in ("line", "memory", "human"))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
                f'role="img" aria-labelledby="t d" font-family="{FONT}"><title id="t">Invoice Guard Agent architecture'
                f'</title><desc id="d">A deterministic pipeline (files, tables, classify, extract, guardrails and checks, file and '
                f'audit) feeds a search index and reports. Scanned documents take a vision model path into extraction. '
                f'Documents in doubt go to the repair agent and then to a person. Memory holds vendor profiles, learned '
                f'labels and document history and is written only by verified documents and people. Four '
                f'Markdown-defined agents call models through a provider layer: Ollama by default, or Groq, OpenRouter, '
                f'Gemini, Claude or OpenAI. An MCP server exposes the pipeline to clients. Langfuse traces and evals '
                f'observe the whole system.</desc>'
                f'<defs>{markers}</defs><rect width="{W}" height="{H}" rx="14" fill="{self.t["surface"]}"/>'
                + "".join(self.parts) + "</svg>\n")


def draw(theme: str) -> str:
    s = Svg(theme)
    s.text(40, 44, "Invoice Guard Agent — architecture", size=20, weight=700)
    s.text(40, 68, "Deterministic where it can be, agents where judgment helps, a person where it matters. "
                   "Local by default; hosted models are opt-in.", size=13, color="muted")

    # 1 · pipeline
    s.text(40, 100, "1   PIPELINE — every document, fast, no model needed", size=11, weight=700, color="muted")
    steps = [("Files", ["PDF · DOCX", "XLSX · CSV"]),
             ("Tables", ["table-rag (PDF)", "rows · pages"]),
             ("Classify", ["memory · LLM · rules", "+ table layout"]),
             ("Extract", ["YAML schema", "text or --vision"]),
             ("Guardrails + checks", ["injection scan · schema", "math · IBAN · memory"]),
             ("File & audit", ["Organised/ · log", "undo"])]
    bw, gap = 160, 36
    xs = [40 + i * (bw + gap) for i in range(6)]
    for x, (title, lines) in zip(xs, steps, strict=True):
        s.box(x, 112, bw, 82, title, lines)
    for a, b in zip(xs, xs[1:], strict=False):
        s.arrow([(a + bw, 153), (b - 2, 153)])
    s.text(xs[5] - gap / 2, 145, "ok", size=11, color="muted", anchor="middle")

    # outputs
    ox = xs[5] + bw + gap
    s.box(ox, 112, 150, 82, "Search", ["table-rag index", "Q&A + sources"], accent="output", title_size=13)
    s.box(ox, 214, 150, 72, "Reports", ["CSV · JSON", "payments"], accent="output", title_size=13)
    s.arrow([(xs[5] + bw, 153), (ox - 2, 153)])
    s.arrow([(xs[5] + bw, 182), (ox - gap / 2, 182), (ox - gap / 2, 249), (ox - 2, 249)])

    # 2 · doubt
    s.text(xs[1], 290, "2   ENTRY · VISION · WHEN IN DOUBT", size=11, weight=700, color="muted")
    s.box(xs[0], 248, bw, 76, "MCP server", ["idp-mcp · read-only default", "Claude Desktop, Claude Code"],
          accent="human")
    s.arrow([(xs[0] + 80, 248), (xs[0] + 80, 196)], "process_document", (xs[0] + 88, 226), anchor="start",
            color="human")
    s.box(xs[3], 248, bw, 76, "Vision model (VLM)", ["scans and photos", "--vision · same checks"], accent="agent")
    s.arrow([(xs[3] + 80, 248), (xs[3] + 80, 196)], "no text layer", (xs[3] + 88, 226), anchor="start")
    s.box(xs[4], 248, bw, 76, "Repair agent", ["printed values only", "checks must pass"], accent="agent")
    s.box(xs[5], 248, bw, 76, "You review", ["accept or correct", "--feedback"], accent="human")
    s.arrow([(xs[4] + 80, 196), (xs[4] + 80, 246)], "doubt", (xs[4] + 88, 226), anchor="start")
    s.arrow([(xs[4] + bw, 292), (xs[5] - 2, 292)])
    s.text(xs[5] - gap / 2, 284, "no fix", size=11, color="muted", anchor="middle")
    s.arrow([(xs[4] + 140, 248), (xs[5] + 30, 196)], "fixed", (xs[5] + 46, 228), anchor="start")
    s.arrow([(xs[5] + 120, 248), (xs[5] + 120, 196)], color="human")

    # 3 · memory
    s.text(40, 352, "3   MEMORY — local, inspectable, deletable (--memory · --forget)", size=11, weight=700,
           color="muted")
    mw = xs[4] - gap - 40 - 30
    s.box(40, 364, mw, 132, "Memory", [
        "Vendor profiles: IBAN · currency · VAT rate · number format · usual amounts",
        "     → a changed IBAN sends the invoice to review (classic invoice fraud)",
        "Learned label words: a label you corrected twice becomes a rule",
        "Document history: duplicates · invoice ↔ payment matching",
        "Written only by verified documents and by you — never by an agent or by document text"], accent="memory")
    s.box(ox, 364, 150, 132, "Observability", ["Langfuse traces", "every step and call", "60 eval cases", "CORD benchmark"],
          accent="output", title_size=13)
    lane = xs[4] - gap / 2
    s.arrow([(40 + mw, 392), (lane, 392), (lane, 180), (xs[4] - 2, 180)], "compare", (lane - 8, 342),
            color="memory", anchor="end")
    s.arrow([(xs[5] + 80, 326), (xs[5] + 80, 460), (40 + mw + 2, 460)],
            "learns from verified documents and from you", ((40 + mw + xs[5] + 80) / 2, 452), dashed=True,
            color="memory")

    # 4 · agents
    s.text(40, 532, "4   AGENTS — on demand · defined in agents/*.md · local model via Ollama · tools and permissions "
                    "enforced in code", size=11, weight=700, color="muted")
    cards = [("Repair", ["fixes misread documents", "trigger: checks fail or can't run", "writes: nothing — fix is verified"]),
             ("Schema", ["drafts schemas for new types", "trigger: tables, unknown type",
                         "writes: drafts — you approve"]),
             ("Corpus", ["answers questions, matches", "invoices to payments · --ask", "writes: nothing (read-only)"]),
             ("Action", ["reminders · email drafts", "trigger: --actions", "writes: outbox — asks every time"])]
    cw = (W - 80 - 3 * 16) / 4
    for i, (title, lines) in enumerate(cards):
        s.box(40 + i * (cw + 16), 544, cw, 100, f"{title} agent", lines, accent="agent")
    s.text(40, 672, "5   LLM PROVIDER LAYER — one switch (--provider, --model); hosted models never see sensitive "
                    "documents unless --allow-cloud-sensitive", size=11, weight=700, color="muted")
    provs = [("Ollama", "local · default"), ("Groq", "hosted"), ("OpenRouter", "hosted"),
             ("Gemini", "hosted"), ("Claude", "hosted"), ("OpenAI", "hosted")]
    pw = (W - 80 - 5 * 12) / 6
    for i, (name, note) in enumerate(provs):
        s.box(40 + i * (pw + 12), 684, pw, 50, name, [note], accent="pipeline" if i else "memory", title_size=13)
    s.text(40, 766, "Without a model the agents are skipped and the deterministic pipeline still works. "
                    "No agent can write to memory, move files or send anything.", size=12, color="muted")
    s.text(40, 792, "Legend:", size=11, weight=700, color="muted")
    for i, (name, label) in enumerate((("pipeline", "deterministic step"), ("agent", "agent"),
                                       ("human", "you"), ("memory", "memory"), ("output", "output"))):
        x = 100 + i * 150
        s.add(f'<rect x="{x}" y="782" width="12" height="12" rx="3" fill="{s.t[name]}"/>')
        s.text(x + 18, 792, label, size=11, color="muted")
    return s.render()


def main() -> int:
    out = ROOT / "docs" / "images"
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (out / f"architecture-{theme}.svg").write_text(draw(theme), encoding="utf-8")
    print(f"wrote architecture-light.svg and architecture-dark.svg to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
