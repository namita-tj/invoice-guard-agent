"""
make_demo.py — Record the README's terminal demo from a real run.

Builds a small Downloads folder (a correct invoice, the same invoice saved twice, a bank
statement with one misprinted balance, a payslip and a receipt whose total is wrong),
runs the agent on it for real in a sandbox — its own HOME, logs, category memory and
vendor memory, so your learned corrections, profiles and audit log are untouched — and renders the captured output as an
animated terminal GIF. Nothing in the output is typed by hand.

Needs ffmpeg, the DejaVu Sans Mono font and Noto Color Emoji (for the agent's icons).

Usage::

    python docs/demo/make_demo.py                 # writes docs/images/demo.gif
"""

from __future__ import annotations

import random
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.generate import make_bank_statement, make_invoice, make_payslip, make_receipt, render  # noqa: E402

MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"

COLS, ROWS, SIZE, LINE = 100, 27, 15, 21
PAD, BAR = 20, 34
COLORS = {"bg": "#0d1117", "bar": "#161b22", "fg": "#c9d1d9", "dim": "#8b949e", "green": "#3fb950",
          "red": "#f85149", "amber": "#d29922", "blue": "#58a6ff", "prompt": "#7ee787"}

# The agent runs with its audit log and memory redirected into the sandbox.
RUNNER = """
import runpy, sys
from pathlib import Path
import src.actor, src.memory, src.idp_memory
src.actor.MOVES_LOG = Path(sys.argv[1]) / "logs" / "moves.log"
src.memory.MEMORY_FILE = Path(sys.argv[1]) / "memory.json"
src.idp_memory.MEMORY_PATH = Path(sys.argv[1]) / "idp_memory.json"
sys.argv = ["main.py"] + sys.argv[2:]
runpy.run_path("main.py", run_name="__main__")
"""


def build_folder(downloads: Path) -> None:
    def first(maker, seed: int, lang: str, error: str | None, layout: str | None = None):
        for s in range(seed, seed + 200):
            doc = maker(random.Random(s), 0, lang, "pdf", error)
            if layout is None or doc.layout.startswith(layout):
                return doc
        raise RuntimeError("no document matched")

    invoice = first(make_invoice, 1, "en", None, "kv")
    invoice.file = f"{invoice.truth['vendor'].split()[0].lower()}_{invoice.truth['invoice_id']}.pdf"
    render(invoice, downloads)
    shutil.copy(downloads / invoice.file, downloads / invoice.file.replace(".pdf", "_copy.pdf"))
    for maker, seed, lang, error, name in ((make_bank_statement, 2, "de", "broken_running", "kontoauszug_maerz.pdf"),
                                           (make_payslip, 3, "en", None, "payslip_march_2026.pdf"),
                                           (make_receipt, 4, "de", "wrong_total", "kassenbon_markthalle.pdf")):
        doc = first(maker, seed, lang, error)
        doc.file = name
        render(doc, downloads)


def run_agent(sandbox: Path, *args: str) -> str:
    env = {"HOME": str(sandbox), "PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONWARNINGS": "ignore"}
    out = subprocess.run([sys.executable, "-c", RUNNER, str(sandbox), *args], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout
    return out.replace(str(sandbox), "~")


# ── rendering ──────────────────────────────────────────────────────────────────

class Terminal:
    def __init__(self) -> None:
        self.font = ImageFont.truetype(MONO, SIZE)
        self.bold = ImageFont.truetype(MONO_BOLD, SIZE)
        self.emoji_font = ImageFont.truetype(EMOJI, 109)  # the only size the bitmap font has
        self.cell = self.font.getlength("M")
        self.width = int(PAD * 2 + COLS * self.cell)
        self.height = BAR + PAD + ROWS * LINE + PAD
        self._emoji: dict[str, Image.Image] = {}

    def emoji(self, ch: str) -> Image.Image:
        if ch not in self._emoji:
            canvas = Image.new("RGBA", (136, 128), (0, 0, 0, 0))
            ImageDraw.Draw(canvas).text((0, 0), ch, font=self.emoji_font, embedded_color=True)
            canvas = canvas.crop(canvas.getbbox() or (0, 0, 1, 1))
            side = LINE - 4
            self._emoji[ch] = canvas.resize((side, side), Image.LANCZOS)
        return self._emoji[ch]

    @staticmethod
    def style(line: str) -> tuple[str, bool]:
        text = line.strip()
        if text.startswith("$"):
            return "fg", True
        if "✗" in text or "NEEDS REVIEW" in text:
            return "red", False
        if text.startswith("- "):
            return "amber", False
        if "✓" in text:
            return "green", False
        if "SENSITIVE" in text or "Not indexed" in text:
            return "amber", False
        if text.startswith("─") or text.startswith("💡") or text.startswith("Classifying"):
            return "dim", False
        if text.startswith("[") and "]" in text:
            return "blue", True
        return "fg", False

    def frame(self, lines: list[str], cursor: bool = False) -> Image.Image:
        image = Image.new("RGB", (self.width, self.height), COLORS["bg"])
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self.width, BAR), fill=COLORS["bar"])
        for i, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
            draw.ellipse((PAD + i * 22 - 6, BAR / 2 - 6, PAD + i * 22 + 6, BAR / 2 + 6), fill=color)
        title = "invoice-guard-agent"
        draw.text(((self.width - self.font.getlength(title)) / 2, BAR / 2 - 9), title, font=self.font,
                  fill=COLORS["dim"])
        visible = lines[-ROWS:]
        for row, line in enumerate(visible):
            y = BAR + PAD + row * LINE
            color, bold = self.style(getattr(line, "source", line))
            x = PAD
            if line.startswith("$ "):
                draw.text((x, y), "$", font=self.bold, fill=COLORS["prompt"])
                x += 2 * self.cell
                line = line[2:]
            for ch in line:
                if ord(ch) >= 0x1F300:
                    image.paste(self.emoji(ch), (int(x), y + 1), self.emoji(ch))
                    x += 2 * self.cell
                    continue
                draw.text((x, y), ch, font=self.bold if bold else self.font, fill=COLORS[color])
                x += self.cell
            if cursor and row == len(visible) - 1:
                draw.rectangle((x + 2, y + 2, x + self.cell, y + LINE - 3), fill=COLORS["fg"])
        return image


class Wrapped(str):
    """A screen line that remembers the output line it came from, so a wrapped tail keeps its colour."""

    source: str


def wrap(text: str) -> list[str]:
    out = []
    for line in text.rstrip("\n").splitlines():
        width = COLS - sum(1 for ch in line if ord(ch) >= 0x1F300)  # emoji take two cells
        for piece in textwrap.wrap(line, width, subsequent_indent="         ", drop_whitespace=False,
                                   replace_whitespace=False) or [""]:
            wrapped = Wrapped(piece)
            wrapped.source = line
            out.append(wrapped)
    return out


def build_frames(term: Terminal, sessions: list[tuple[str, str]]) -> list[tuple[Image.Image, int]]:
    frames: list[tuple[Image.Image, int]] = []
    screen: list[str] = []
    for command, output in sessions:
        typed = "$ "
        for i in range(0, len(command), 3):
            typed = "$ " + command[: i + 3]
            frames.append((term.frame(screen + [typed], cursor=True), 45))
        frames.append((term.frame(screen + [typed], cursor=True), 600))
        screen.append(typed)
        for line in wrap(output):
            screen.append(line)
            pause = 70
            if line.strip().startswith("✓ Moved") or line.strip().startswith("- "):
                pause = 700  # let each verdict sit for a moment
            frames.append((term.frame(screen), pause))
        screen.append("")
    frames.append((term.frame(screen + ["$ "], cursor=True), 4500))
    return frames


def write_gif(frames: list[tuple[Image.Image, int]], target: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        listing = []
        for i, (image, ms) in enumerate(frames):
            name = f"{tmp}/f{i:04d}.png"
            image.save(name)
            listing += [f"file '{name}'", f"duration {ms / 1000:.3f}"]
        listing.append(f"file '{tmp}/f{len(frames) - 1:04d}.png'")
        Path(tmp, "list.txt").write_text("\n".join(listing))
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp}/list.txt",
                        "-vf", "split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];"
                               "[b][p]paletteuse=dither=none:diff_mode=rectangle",
                        "-loop", "0", str(target)], check=True)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp)
        downloads = sandbox / "Downloads"
        downloads.mkdir()
        build_folder(downloads)
        run = run_agent(sandbox, "--path", str(downloads), "--move", "--table-rag-db", str(sandbox / "index.db"))
        review = run_agent(sandbox, "--review")
    run = run.strip("\n")
    term = Terminal()
    frames = build_frames(term, [("python main.py --path ~/Downloads --move", run)])
    target = ROOT / "docs" / "images" / "demo.gif"
    write_gif(frames, target)
    (ROOT / "docs" / "demo" / "last_run.txt").write_text(run + "\n\n$ python main.py --review\n" + review)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
