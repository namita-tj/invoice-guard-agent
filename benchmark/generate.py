"""
generate.py — A labelled synthetic corpus for the extraction benchmark.

Every document is written together with its ground truth (``labels.json``): the document
type, every field value as printed, the number of line items, whether an error was
deliberately injected, and whether the pipeline should send it to human review.

The corpus varies what real documents vary:

* **types**: invoice, receipt, bank statement, payslip
* **language and number format**: English (1,234.56) and German (1.234,56)
* **layout**: key/value tables, header-style tables, metadata only in running text,
  totals inside the item table or in a separate table, extra columns, other header names
* **file format**: PDF (ruled tables), PDF with borderless tables (table-rag's known
  limit), DOCX invoices, XLSX and CSV bank exports
* **injected errors**: wrong totals, a wrong line amount, a broken running balance,
  a wrong net pay, an IBAN with a bad checksum, a missing invoice number
* **duplicates**: an invoice saved twice, an invoice re-sent as a new PDF, a bank
  statement downloaded twice
* **changed bank details**: a vendor's later invoice asks for payment into a new IBAN
  (the vendor memory must flag it)

Usage::

    python -m benchmark.generate --out /tmp/corpus --n 20 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ── formatting helpers ─────────────────────────────────────────────────────────


def money(value: float, lang: str) -> str:
    text = f"{value:,.2f}"
    if lang == "de":
        text = text.replace(",", "_").replace(".", ",").replace("_", ".")
    return text


def iban_de(rng: random.Random, valid: bool = True) -> str:
    bban = "".join(str(rng.randint(0, 9)) for _ in range(18))
    digits = "".join(str(int(ch, 36)) for ch in bban + "DE00")
    check = 98 - int(digits) % 97
    if not valid:
        check = (check + rng.randint(1, 50)) % 97 or 11
    raw = f"DE{check:02d}{bban}"
    return " ".join(raw[i:i + 4] for i in range(0, len(raw), 4))


def date(day: int, month: int, year: int, lang: str) -> str:
    return f"{day:02d}/{month:02d}/{year}" if lang == "en" else f"{day:02d}.{month:02d}.{year}"


@dataclass
class Doc:
    """One document to render, plus its ground truth."""

    file: str
    doc_type: str
    lang: str
    fmt: str  # pdf | pdf_borderless | docx | xlsx | csv
    layout: str
    title: str
    blocks: list = field(default_factory=list)  # ("p", text) | ("table", rows)
    truth: dict = field(default_factory=dict)
    line_items: int = 0
    injected_error: str | None = None
    expect_review: bool = False
    notes: str = ""

    def label(self) -> dict:
        data = asdict(self)
        data.pop("blocks")
        return data


# ── invoices ───────────────────────────────────────────────────────────────────

VENDORS = ["Nordlicht GmbH", "Acme Tools AG", "Bergmann Consulting", "Blue Harbor Ltd", "Schwarz & Partner KG",
           "Helix Software GmbH"]
SERVICES = {"en": ["Consulting hours", "Software licence", "Support plan", "Training day", "Hardware setup",
                   "Cloud hosting"],
            "de": ["Beratungsleistung", "Softwarelizenz", "Wartungsvertrag", "Schulungstag", "Einrichtung",
                   "Cloud-Hosting"]}
INVOICE_HEADERS = {"en": [["Description", "Qty", "Unit Price", "Amount"], ["Item", "Quantity", "Rate", "Line Total"]],
                   "de": [["Bezeichnung", "Menge", "Einzelpreis", "Gesamt"], ["Pos", "Artikel", "Anzahl", "Preis",
                                                                               "Betrag"]]}
INVOICE_SUMMARY = {"en": [("Subtotal", "VAT {r}%", "Total Due"), ("Net amount", "Tax ({r}%)", "Grand Total")],
                   "de": [("Zwischensumme", "MwSt. {r}%", "Gesamtbetrag"),
                          ("Nettobetrag", "zzgl. USt {r}%", "Rechnungsbetrag")]}
INVOICE_META = {"en": ("Invoice No", "Due Date", "Vendor"), "de": ("Rechnungsnummer", "Fällig am", "Lieferant")}


def vendor_iban(vendor: str) -> str:
    """Each vendor has one bank account, as in real life (stable across runs)."""
    import hashlib

    return iban_de(random.Random(int(hashlib.sha256(vendor.encode()).hexdigest(), 16)))


def vendor_currency(vendor: str, lang: str) -> str:  # noqa: ARG001 - a vendor bills in one currency
    import hashlib

    return "EUR" if int(hashlib.sha256(vendor.encode()).hexdigest(), 16) % 3 else "USD"


def make_invoice(rng: random.Random, index: int, lang: str, fmt: str, error: str | None,
                 vendor: str | None = None, iban: str | None = None) -> Doc:
    layout = rng.choice(["kv", "header", "text"]) if fmt != "docx" else "kv"
    totals_inside = rng.random() < 0.6
    vendor = vendor or rng.choice(VENDORS)
    currency = vendor_currency(vendor, lang)
    iban = iban or vendor_iban(vendor)
    invoice_no = f"{'INV' if lang == 'en' else 'RE'}-2026-{rng.randint(100, 999)}"
    due = date(rng.randint(1, 28), rng.randint(1, 12), 2027, lang)
    rate = rng.choice([0.19, 0.07])

    items = []
    for name in rng.sample(SERVICES[lang], rng.randint(2, 5)):
        qty = rng.randint(1, 20)
        price = round(rng.uniform(10, 400), 2)
        items.append([name, qty, price, round(qty * price, 2)])
    net = round(sum(i[3] for i in items), 2)
    vat = round(net * rate, 2)
    total = round(net + vat, 2)
    printed_total = total
    if error == "wrong_total":
        printed_total = round(total + rng.choice([10, 25, 90, 100]), 2)
    if error == "wrong_line":
        items[0][3] = round(items[0][3] + rng.choice([5, 20, 50]), 2)  # net stays the true sum

    headers = rng.choice(INVOICE_HEADERS[lang])
    extra_pos = headers[0] == "Pos"
    net_l, vat_l, total_l = rng.choice(INVOICE_SUMMARY[lang])
    vat_l = vat_l.format(r=int(rate * 100))
    width = len(headers)

    def row(cells: list[str]) -> list[str]:
        return ([""] if extra_pos else []) + cells

    item_rows = [headers]
    for n, (name, qty, price, amount) in enumerate(items, start=1):
        cells = [name, str(qty), money(price, lang), money(amount, lang)]
        item_rows.append([str(n)] + cells if extra_pos else cells)
    summary = [(net_l, net), (vat_l, vat), (total_l, printed_total)]
    blocks: list = []
    id_l, due_l, vendor_l = INVOICE_META[lang]
    show_id = error != "missing_id"
    title = "Invoice" if lang == "en" else "Rechnung"
    blocks.append(("p", title))
    blocks.append(("p", f"{vendor}, Hauptstraße {rng.randint(1, 90)}, Stuttgart"))
    if layout == "kv":
        meta = ([[id_l, invoice_no]] if show_id else []) + [[due_l, due], [vendor_l, vendor], ["IBAN", iban]]
        blocks.append(("table", meta))
    elif layout == "header":
        heads = ([id_l] if show_id else []) + [due_l, vendor_l, "IBAN"]
        vals = ([invoice_no] if show_id else []) + [due, vendor, iban]
        blocks.append(("table", [heads, vals]))
    else:
        lines = ([f"{id_l}: {invoice_no}"] if show_id else []) + [f"{due_l}: {due}", f"{vendor_l}: {vendor}",
                                                                 f"IBAN: {iban}"]
        blocks.append(("p", "<br/>".join(lines)))
    if totals_inside:
        for label, value in summary:
            item_rows.append(row([label] + [""] * (width - 2 - (1 if extra_pos else 0)) + [money(value, lang)]))
        blocks.append(("table", item_rows))
    else:
        blocks.append(("table", item_rows))
        blocks.append(("table", [[label, money(value, lang)] for label, value in summary]))
    blocks.append(("p", f"All amounts in {currency}." if lang == "en" else f"Alle Beträge in {currency}."))
    if lang == "en":
        blocks.append(("p", "Payment terms: 30 days. Thank you for your business."))

    truth = {"vendor": vendor, "invoice_id": invoice_no if show_id else None, "total_amount": printed_total,
             "vat_rate": rate, "due_date": due, "currency": currency, "net_amount": net, "vat_amount": vat,
             "iban": iban}
    return Doc(f"invoice_{index:03d}.{'docx' if fmt == 'docx' else 'pdf'}", "invoice", lang, fmt,
               f"{layout}/{'totals-in-table' if totals_inside else 'totals-separate'}", title, blocks, truth,
               len(items), error, expect_review=error is not None)


# ── receipts ───────────────────────────────────────────────────────────────────

SHOPS = ["Markthalle Süd", "City Grocer", "Bäckerei Sonnenschein", "Corner Market", "Drogerie Kranz"]
GOODS = {"en": ["Milk 1L", "Bread", "Coffee beans", "Apples 1kg", "Pasta", "Olive oil", "Eggs x10", "Cheese"],
         "de": ["Vollmilch 1L", "Brot", "Kaffeebohnen", "Äpfel 1kg", "Nudeln", "Olivenöl", "Eier 10er",
                "Käse"]}


def make_receipt(rng: random.Random, index: int, lang: str, fmt: str, error: str | None) -> Doc:
    with_qty = rng.random() < 0.6
    shop = rng.choice(SHOPS)
    receipt_no = str(rng.randint(10000, 99999))
    when = date(rng.randint(1, 28), rng.randint(1, 12), 2026, lang)
    pay = rng.choice(["Card", "Cash"] if lang == "en" else ["Karte", "Bar"])
    items = []
    for name in rng.sample(GOODS[lang], rng.randint(2, 6)):
        qty = rng.randint(1, 3) if with_qty else 1
        price = round(rng.uniform(0.5, 15), 2)
        items.append((name, qty, price, round(qty * price, 2)))
    total = round(sum(i[3] for i in items), 2)
    printed_total = round(total + rng.choice([1, 2.5, 5]), 2) if error == "wrong_total" else total
    vat = round(printed_total - printed_total / 1.19, 2)

    if lang == "en":
        meta = [["Store", shop], ["Receipt No", receipt_no], ["Date", when]]
        head = ["Item", "Qty", "Price", "Amount"] if with_qty else ["Item", "Price"]
        tot = [["Total", money(printed_total, lang)], ["incl. VAT 19%", money(vat, lang)], ["Payment", pay]]
        title, footer = "Receipt", "Thank you for your purchase!"
    else:
        meta = [["Filiale", shop], ["Bon-Nr.", receipt_no], ["Datum", when]]
        head = ["Artikel", "Menge", "Einzelpreis", "Betrag"] if with_qty else ["Artikel", "Preis"]
        tot = [["Summe", money(printed_total, lang)], ["inkl. MwSt. 19%", money(vat, lang)], ["Zahlart", pay]]
        title, footer = "Kassenbon", "Vielen Dank für Ihren Einkauf! Kassenbon aufbewahren."
    rows = [head]
    for name, qty, price, amount in items:
        rows.append([name, str(qty), money(price, lang), money(amount, lang)] if with_qty
                    else [name, money(amount, lang)])
    blocks = [("p", title), ("table", meta), ("table", rows), ("table", tot), ("p", footer),
              ("p", "All amounts in EUR." if lang == "en" else "Alle Beträge in EUR.")]
    truth = {"merchant": shop, "receipt_no": receipt_no, "date": when, "total_amount": printed_total,
             "vat_rate": 0.19, "vat_amount": vat, "payment_method": pay, "currency": "EUR"}
    return Doc(f"receipt_{index:03d}.pdf", "receipt", lang, fmt, "qty" if with_qty else "price-only", title,
               blocks, truth, len(items), error, expect_review=error is not None)


# ── bank statements ────────────────────────────────────────────────────────────

HOLDERS = ["Namita Example", "Max Mustermann", "Erika Beispiel", "Jordan Sample"]
TX = {"en": ["Salary", "Rent", "Supermarket", "Electricity bill", "Online shop", "Restaurant", "Refund",
             "Transfer to savings", "Mobile phone", "Insurance"],
      "de": ["Gehalt", "Miete", "Supermarkt", "Stromrechnung", "Onlinehandel", "Restaurant", "Erstattung",
             "Umbuchung Sparkonto", "Mobilfunk", "Versicherung"]}
BANK_HEADERS = {"en": [["Date", "Description", "Debit", "Credit", "Balance"], ["Date", "Details", "Amount", "Balance"]],
                "de": [["Buchungstag", "Verwendungszweck", "Soll", "Haben", "Saldo"],
                       ["Datum", "Buchungstext", "Betrag", "Kontostand"]]}
BANK_LABELS = {"en": ("Account holder", "IBAN", "Statement period", "Opening balance", "Closing balance",
                      "Total credits", "Total debits"),
               "de": ("Kontoinhaber", "IBAN", "Zeitraum", "Anfangssaldo", "Endsaldo", "Summe Haben", "Summe Soll")}


def make_bank_statement(rng: random.Random, index: int, lang: str, fmt: str, error: str | None) -> Doc:
    holder_l, iban_l, period_l, open_l, close_l, cred_l, deb_l = BANK_LABELS[lang]
    holder = rng.choice(HOLDERS)
    iban = iban_de(rng, valid=error != "bad_iban")
    month = rng.randint(1, 12)
    period = f"{date(1, month, 2026, lang)} - {date(28, month, 2026, lang)}"
    opening = round(rng.uniform(300, 4000), 2)
    headers = rng.choice(BANK_HEADERS[lang])
    signed = len(headers) == 4
    balances_inside = rng.random() < 0.5 or fmt in ("csv", "xlsx")

    tx, balance = [], opening
    for day in sorted(rng.sample(range(1, 28), rng.randint(4, 10))):
        is_credit = rng.random() < 0.3
        amount = round(rng.uniform(1500, 3500) if is_credit and rng.random() < 0.5 else rng.uniform(5, 600), 2)
        balance = round(balance + (amount if is_credit else -amount), 2)
        tx.append([date(day, month, 2026, lang), rng.choice(TX[lang]), is_credit, amount, balance])
    closing = tx[-1][4]
    credits = round(sum(t[3] for t in tx if t[2]), 2)
    debits = round(sum(t[3] for t in tx if not t[2]), 2)
    printed_closing = closing
    if error == "wrong_closing":
        printed_closing = round(closing + rng.choice([10, 50, 100]), 2)
    if error == "broken_running":
        i = rng.randrange(1, len(tx))
        tx[i][4] = round(tx[i][4] + rng.choice([20, 75, 120]), 2)  # one printed balance is wrong

    rows = [headers]
    blank = [""] * (len(headers) - 3)
    if balances_inside:
        rows.append(["", open_l] + blank + [money(opening, lang)])
    for when, text, is_credit, amount, bal in tx:
        if signed:
            rows.append([when, text, money(amount if is_credit else -amount, lang), money(bal, lang)])
        else:
            rows.append([when, text, "" if is_credit else money(amount, lang), money(amount, lang) if is_credit else "",
                         money(bal, lang)])
    if balances_inside:
        rows.append(["", close_l] + blank + [money(printed_closing, lang)])
    title = "Bank statement" if lang == "en" else "Kontoauszug"
    meta = [[holder_l, holder], [iban_l, iban], [period_l, period]]
    show_totals = not balances_inside and rng.random() < 0.5
    summary = [[open_l, money(opening, lang)]]
    if show_totals:
        summary += [[cred_l, money(credits, lang)], [deb_l, money(debits, lang)]]
    summary += [[close_l, money(printed_closing, lang)]]
    blocks = [("p", title), ("table", meta), ("table", rows)]
    if not balances_inside:
        blocks.append(("table", summary))
    blocks.append(("p", "All amounts in EUR." if lang == "en" else "Alle Beträge in EUR."))

    truth = {"account_holder": holder, "iban": iban, "statement_period": period, "opening_balance": opening,
             "closing_balance": printed_closing, "total_credits": credits if show_totals else None,
             "total_debits": debits if show_totals else None, "currency": "EUR"}
    if fmt == "csv":  # a bank CSV export carries only the transactions table
        truth.update(account_holder=None, iban=None, statement_period=None, currency=None)
    if fmt == "xlsx":  # the workbook has the tables but not the "amounts in EUR" line
        truth.update(currency=None)
    ext = {"csv": "csv", "xlsx": "xlsx"}.get(fmt, "pdf")
    layout = f"{'signed-amount' if signed else 'debit-credit'}/{'balances-in-table' if balances_inside else 'summary'}"
    return Doc(f"statement_{index:03d}.{ext}", "bank_statement", lang, fmt, layout, title, blocks, truth, len(tx),
               error, expect_review=error is not None)


# ── payslips ───────────────────────────────────────────────────────────────────

EMPLOYERS = ["Helix Software GmbH", "Nordlicht GmbH", "Bergmann Consulting", "Stadtwerke Beispielstadt"]
PAY_LABELS = {
    "en": {"title": "Payslip", "employee": "Employee", "employer": "Employer", "period": "Pay period",
           "base": "Base salary", "bonus": "Bonus", "gross": "Gross pay", "deductions": "Total deductions",
           "net": "Net pay", "head": ["Description", "Amount"],
           "items": ["Income tax", "Health insurance", "Pension insurance", "Unemployment insurance", "Care insurance"]},
    "de": {"title": "Gehaltsabrechnung", "employee": "Mitarbeiter", "employer": "Arbeitgeber",
           "period": "Abrechnungszeitraum", "base": "Grundgehalt", "bonus": "Bonus", "gross": "Gesamtbrutto",
           "deductions": "Summe Abzüge", "net": "Auszahlungsbetrag", "head": ["Lohnart", "Betrag"],
           "items": ["Lohnsteuer", "Krankenversicherung", "Rentenversicherung", "Arbeitslosenversicherung",
                     "Pflegeversicherung"]},
}
MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"],
          "de": ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
                 "November", "Dezember"]}


def make_payslip(rng: random.Random, index: int, lang: str, fmt: str, error: str | None) -> Doc:
    L = PAY_LABELS[lang]
    base = round(rng.uniform(2500, 6500), 2)
    bonus = round(rng.uniform(100, 900), 2) if rng.random() < 0.4 else None
    gross = round(base + (bonus or 0), 2)
    shares = [rng.uniform(0.12, 0.22), 0.081, 0.093, 0.013, 0.017]
    deductions = [(name, round(gross * share, 2)) for name, share in zip(L["items"], shares, strict=False)]
    total_ded = round(sum(d for _, d in deductions), 2)
    net = round(gross - total_ded, 2)
    printed_net = round(net + rng.choice([25, 50, 120]), 2) if error == "wrong_net" else net
    show_total_ded = rng.random() < 0.6
    period = f"{rng.choice(MONTHS[lang])} 2026"

    earnings = [L["head"], [L["base"], money(base, lang)]]
    if bonus:
        earnings.append([L["bonus"], money(bonus, lang)])
    earnings.append([L["gross"], money(gross, lang)])
    ded_rows = [L["head"]] + [[name, money(value, lang)] for name, value in deductions]
    if show_total_ded:
        ded_rows.append([L["deductions"], money(total_ded, lang)])
    employee, employer = rng.choice(HOLDERS), rng.choice(EMPLOYERS)
    blocks = [("p", L["title"]),
              ("table", [[L["employee"], employee], [L["employer"], employer], [L["period"], period]]),
              ("table", earnings), ("table", ded_rows), ("table", [[L["net"], money(printed_net, lang)]]),
              ("p", "All amounts in EUR." if lang == "en" else "Alle Beträge in EUR.")]
    truth = {"employee": employee, "employer": employer, "pay_period": period, "gross_pay": gross,
             "total_deductions": total_ded if show_total_ded else None, "net_pay": printed_net, "currency": "EUR"}
    return Doc(f"payslip_{index:03d}.pdf", "payslip", lang, fmt,
               "with-total-deductions" if show_total_ded else "deductions-summed", L["title"], blocks, truth,
               len(deductions) + 1 + (1 if bonus else 0), error, expect_review=error is not None)


# ── rendering ──────────────────────────────────────────────────────────────────

def _render_pdf(doc: Doc, path: Path, ruled: bool = True) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    grid = TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)])
    story: list[Any] = []
    for i, block in enumerate(doc.blocks):
        if block[0] == "p":
            story.append(Paragraph(block[1], styles["Title"] if i == 0 else styles["Normal"]))
        else:
            table = Table(block[1])
            if ruled:
                table.setStyle(grid)
            story.append(table)
        story.append(Spacer(1, 10))
    SimpleDocTemplate(str(path), pagesize=A4, title=doc.title).build(story)


def _render_docx(doc: Doc, path: Path) -> None:
    from docx import Document

    document = Document()
    for block in doc.blocks:
        if block[0] == "p":
            for line in block[1].split("<br/>"):
                document.add_paragraph(line)
        else:
            rows = block[1]
            width = max(len(r) for r in rows)
            table = document.add_table(rows=len(rows), cols=width)
            for r, cells in enumerate(rows):
                for c, value in enumerate(cells):
                    table.cell(r, c).text = str(value)
    document.save(path)


def _transactions(doc: Doc) -> list:
    return next(block[1] for block in doc.blocks if block[0] == "table" and len(block[1][0]) >= 4)


def _render_csv(doc: Doc, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, delimiter=",").writerows(_transactions(doc))


def _render_xlsx(doc: Doc, path: Path) -> None:
    import openpyxl

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Transactions"
    for row in _transactions(doc):
        sheet.append(row)
    info = workbook.create_sheet("Info")
    info.append(["Field", "Value"])
    for block in doc.blocks:
        if block[0] == "table" and len(block[1][0]) == 2:
            for row in block[1]:
                info.append(row)
    workbook.save(path)


def render(doc: Doc, out: Path) -> Path:
    path = out / doc.file
    if doc.fmt == "pdf":
        _render_pdf(doc, path)
    elif doc.fmt == "pdf_borderless":
        _render_pdf(doc, path, ruled=False)
    elif doc.fmt == "docx":
        _render_docx(doc, path)
    elif doc.fmt == "csv":
        _render_csv(doc, path)
    elif doc.fmt == "xlsx":
        _render_xlsx(doc, path)
    return path


# ── the corpus ─────────────────────────────────────────────────────────────────

ERRORS = {"invoice": ["wrong_total", "wrong_line", "missing_id"], "receipt": ["wrong_total"],
          "bank_statement": ["wrong_closing", "broken_running", "bad_iban"], "payslip": ["wrong_net"]}
MAKERS = {"invoice": make_invoice, "receipt": make_receipt, "bank_statement": make_bank_statement,
          "payslip": make_payslip}
FORMATS = {"invoice": ["pdf"] * 6 + ["docx", "pdf_borderless"], "receipt": ["pdf"] * 7 + ["pdf_borderless"],
           "bank_statement": ["pdf"] * 5 + ["csv", "xlsx", "pdf_borderless"], "payslip": ["pdf"] * 7 + ["pdf_borderless"]}


def _duplicate_keys() -> dict[str, list[list[str]]]:
    from extractors.engine import load_schemas

    return {name: schema.duplicate_keys for name, schema in load_schemas().items()}


def _keys_of(doc: Doc, keys: dict[str, list[list[str]]]) -> set[tuple]:
    out = set()
    for key in keys.get(doc.doc_type, []):
        values = tuple(str(doc.truth.get(name)).casefold() for name in key)
        if "none" not in values:
            out.add((doc.doc_type, tuple(key), values))
    return out


def build_corpus(out: Path | str, n: int = 20, seed: int = 7, error_rate: float = 0.25,
                 duplicates: bool = True) -> list[dict]:
    """Write ``n`` documents per type into ``out`` and return their labels (also saved as labels.json).

    Legitimate documents never share a duplicate key by chance. With ``duplicates`` on, some
    invoices are added again as an exact file copy or re-sent as a newly generated PDF with the
    same content, and one bank statement is downloaded twice; these must be sent to review.
    """
    import shutil

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    keys = _duplicate_keys()
    used: set[tuple] = set()
    labels, docs = [], []
    for doc_type, maker in MAKERS.items():
        for i in range(n):
            lang = "en" if i % 2 == 0 else "de"
            fmt = FORMATS[doc_type][i % len(FORMATS[doc_type])]
            error = rng.choice(ERRORS[doc_type]) if rng.random() < error_rate else None
            for _ in range(50):  # redraw until no accidental duplicate of an earlier document
                doc = maker(rng, i, lang, fmt, error)
                if not _keys_of(doc, keys) & used:
                    break
            used |= _keys_of(doc, keys)
            if fmt == "pdf_borderless":
                doc.notes = "borderless tables: table-rag reads ruled tables only"
            render(doc, out)
            labels.append(doc.label())
            docs.append(doc)

    if duplicates:
        ruled = [d for d in docs if d.fmt == "pdf" and d.doc_type == "invoice"]
        statements = [d for d in docs if d.fmt == "pdf" and d.doc_type == "bank_statement"]
        count = max(1, n // 8)
        for k, original in enumerate(rng.sample(ruled, min(len(ruled), 2 * count))):
            stem, suffix = original.file.rsplit(".", 1)
            if k % 2 == 0:  # the same file saved twice
                copy_name, kind = f"{stem}_copy.{suffix}", "duplicate_copy"
                shutil.copy(out / original.file, out / copy_name)
            else:  # the same invoice sent again: regenerated, so the bytes differ
                copy_name, kind = f"{stem}_resent.{suffix}", "duplicate_resent"
                render(Doc(**{**original.__dict__, "file": copy_name}), out)
            label = {**original.label(), "file": copy_name, "injected_error": kind, "expect_review": True,
                     "notes": f"duplicate of {original.file}"}
            labels.append(label)
        # the same vendor asks to be paid into a different account: memory must notice
        clean = [d for d in ruled if not d.injected_error]  # memory only knows vendors it has verified
        for k, original in enumerate(rng.sample(clean, min(len(clean), count))):
            new_iban = iban_de(rng)
            doc = make_invoice(rng, 900 + k, original.lang, "pdf", None, vendor=original.truth["vendor"],
                               iban=new_iban)
            doc.file = f"{original.file.rsplit('.', 1)[0]}_new_bank.pdf"
            doc.injected_error, doc.expect_review = "changed_iban", True
            doc.notes = f"same vendor as {original.file}, different IBAN"
            render(doc, out)
            labels.append(doc.label())
        for original in statements[:1]:
            stem, suffix = original.file.rsplit(".", 1)
            shutil.copy(out / original.file, out / f"{stem}_download2.{suffix}")
            labels.append({**original.label(), "file": f"{stem}_download2.{suffix}", "injected_error": "duplicate_copy",
                           "expect_review": True, "notes": f"duplicate of {original.file}"})

    (out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=20, help="documents per type (default 20)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    labels = build_corpus(args.out, args.n, args.seed)
    print(f"wrote {len(labels)} documents and labels.json to {args.out}")


if __name__ == "__main__":
    main()
