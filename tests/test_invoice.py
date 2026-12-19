from pydantic import ValidationError

from extractors.invoice import InvoiceOutput, extract_invoice_fields


def test_invoice_normal():
    text = """
    Invoice No INV-1001
    Vendor: Siemens AG
    Total Due: 1200.50
    VAT: 19%
    Due Date: 12/05/2026
    """
    result = extract_invoice_fields(text)
    assert result["vendor"] == "Siemens AG"
    assert result["invoice_id"] == "INV-1001"
    assert result["total_amount"] == 1200.50
    assert result["vat_rate"] == 0.19
    assert result["due_date"] == "12/05/2026"


def test_invoice_missing_fields():
    text = """
    Invoice No INV-2002
    Vendor: Amazon EU
    """
    result = extract_invoice_fields(text)
    assert result["vendor"] == "Amazon EU"
    assert result["invoice_id"] == "INV-2002"
    assert result["total_amount"] is None
    assert result["vat_rate"] is None


def test_invoice_ocr_noise():
    text = """
    INVOlCE n0 INV-9999
    V€ndor:: Siem3ns AG
    T0tal Due ::: € 1,500.75
    VAT:: 19 %
    """
    result = extract_invoice_fields(text)
    assert result["invoice_id"] is not None
    assert result["total_amount"] is not None


def test_invoice_currency_detection():
    text = """
    Invoice No INV-3001
    Vendor: Apple Inc
    Total Due: $999.99
    """
    result = extract_invoice_fields(text)
    assert result["currency"] == "USD"


def test_invoice_euro_format():
    text = """
    Invoice No INV-3002
    Vendor: BMW AG
    Total Due: €1200.00
    """
    result = extract_invoice_fields(text)
    assert result["currency"] == "EUR"
    assert result["total_amount"] == 1200.00


def test_invoice_empty_text():
    result = extract_invoice_fields("")
    assert result["vendor"] is None
    assert result["invoice_id"] is None
    assert result["total_amount"] is None


def test_invoice_irrelevant_text():
    result = extract_invoice_fields("Hello this is just a random email. No invoice data here.")
    assert all(v is None for v in result.values())


def test_invoice_multiple_ids():
    text = """
    Invoice No INV-1111
    Another reference INV-2222
    Vendor: Tesla
    """
    result = extract_invoice_fields(text)
    assert result["invoice_id"] == "INV-1111"


def test_invoice_malformed_numbers():
    text = """
    Invoice No INV-7777
    Vendor: OpenAI
    Total Due: twelve hundred euros
    VAT: nineteen percent
    """
    result = extract_invoice_fields(text)
    assert result["total_amount"] is None
    assert result["vat_rate"] is None


def test_invoice_pydantic_rejects_bad_values():
    try:
        InvoiceOutput(total_amount=-1, vat_rate=1.5)
        raise AssertionError("Invalid invoice values should be rejected")
    except ValidationError:
        pass


def test_invoice_result_always_has_schema_shape():
    result = extract_invoice_fields("irrelevant text")
    assert set(result) == {
        "vendor", "invoice_id", "total_amount", "vat_rate", "due_date", "currency"
    }


def test_invoice_due_date_after_ocr_label_normalization():
    assert extract_invoice_fields("Invoice No INV-8001 Due Date :: 30/04/2026")["due_date"] == "30/04/2026"
