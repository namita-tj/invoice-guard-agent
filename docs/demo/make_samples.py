"""
make_samples.py - Write two invoices from the same vendor for the demo (docs/demo/SCRIPT.md).

The second one carries a different IBAN, which the agent must flag.

Usage::

    python docs/demo/make_samples.py [OUT_DIR]     # default: demo_inbox
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.generate import iban_de, make_invoice, render  # noqa: E402

VENDOR = "Nordlicht Bürobedarf GmbH"


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_inbox")
    trusted = out / "trusted"
    for folder in (out, trusted):
        folder.mkdir(parents=True, exist_ok=True)
    first = make_invoice(random.Random(11), 0, "en", "pdf", None, vendor=VENDOR)
    first.file = "nordlicht_march.pdf"
    render(first, trusted)
    second = make_invoice(random.Random(12), 1, "en", "pdf", None, vendor=VENDOR, iban=iban_de(random.Random(99)))
    second.file = "nordlicht_april.pdf"
    render(second, out)
    print(f"trusted: {trusted / first.file}  (IBAN {first.truth['iban']})")
    print(f"new:     {out / second.file}  (IBAN {second.truth['iban']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
