"""What the person sees and answers: printed results, field review and category feedback."""

from extractors import engine
from extractors.invoice_tables import apply_corrections
from src.cli.extraction import merge_invoice_fields
from src.idp_memory import Memory, learn_labels_from_corrections
from src.idp_store import append_review
from src.memory import add_custom_category, get_all_categories, save_correction
from src.tables import extract_tables


def _print_agent(record: dict) -> None:
    outcome = record.get("agent")
    if not outcome:
        return
    if outcome.get("fixed"):
        values = ", ".join(f"{k}={v}" for k, v in outcome.get("values", {}).items())
        print(f"    🤖 Repair agent fixed it ({values}), verified by the checks: {outcome['explanation']}")
    elif outcome.get("explanation"):
        print(f"    🤖 Repair agent: {outcome['explanation']}")


def print_invoice(record: dict) -> None:
    fields = record["fields"]
    status = record["reconciliation"]["status"]
    marks = {"ok": "✓ numbers add up", "mismatch": "✗ numbers do NOT add up",
             "insufficient_data": "· not enough table data to check"}
    total = fields.get("total_amount")
    print(f"    Invoice:    {fields.get('invoice_id') or '?'} from {fields.get('vendor') or '?'}, "
          f"total {total if total is not None else '?'} {fields.get('currency') or ''}".rstrip())
    print(f"    Line items: {len(record['line_items'])}   Check: {marks.get(status, status)}   "
          f"Confidence: {record['confidence']}")
    if record["needs_review"]:
        print("    ⚠  NEEDS REVIEW:")
        for reason in record["review_reasons"]:
            print(f"       - {reason}")
    for alert in record.get("memory_alerts", []):
        if alert["severity"] == "note":
            print(f"    🧠 Note: {alert['message']}")
    _print_agent(record)


def print_document(record: dict) -> None:
    schema = engine.require_schema(record["doc_type"])
    marks = {"ok": "✓ numbers add up", "mismatch": "✗ numbers do NOT add up",
             "insufficient_data": "· not enough table data to check"}
    shown = [f"{name}={value}" for name, value in record["fields"].items()
             if value is not None and schema.fields[name].required]
    print(f"    {schema.title}: " + (", ".join(shown) or "no required fields found"))
    print(f"    Line items: {len(record['line_items'])}   Check: {marks.get(record['status'], record['status'])}   "
          f"Confidence: {record['confidence']}")
    if record["needs_review"]:
        print("    ⚠  NEEDS REVIEW:")
        for reason in record["review_reasons"]:
            print(f"       - {reason}")
    for alert in record.get("memory_alerts", []):
        if alert["severity"] == "note":
            print(f"    🧠 Note: {alert['message']}")
    _print_agent(record)


def review_document(file_obs: dict, classification: dict, memory: Memory | None = None) -> None:
    """Accept or correct a non-invoice document the pipeline is unsure about."""
    record = classification["document_extraction"]
    schema = engine.require_schema(record["doc_type"])
    print(f"\n  🧾 Review {schema.title.lower()} fields for {file_obs['name']}")
    for name, value in record["fields"].items():
        source = record["field_sources"].get(name, {}).get("method", "-")
        print(f"     {name:17s} {str(value):30s} ({source})")
    print("     [a] Accept as is  [e] Edit fields  [s] Skip (keep in review queue)")
    answer = input("     Your choice: ").strip().lower()
    if answer not in {"a", "e"}:
        return
    corrections = {}
    if answer == "e":
        print("     Press Enter to keep a value.")
        for name in record["fields"]:
            typed = input(f"     {name} [{record['fields'].get(name)}]: ").strip()
            if typed:
                corrections[name] = typed
    updated = engine.apply_corrections(schema, record, corrections)
    learn_labels(file_obs, record["doc_type"], corrections, memory)
    classification["document_extraction"] = updated
    append_review({"name": file_obs["name"], "path": file_obs.get("path"), "doc_type": record["doc_type"],
                   "status": "corrected" if corrections else "accepted", "corrections": corrections,
                   "reasons": updated["resolved_reasons"]})
    print("     ✓ Saved — marked as human-verified")


def learn_labels(file_obs: dict, doc_type: str, corrections: dict, memory: Memory | None) -> None:
    if not corrections or not file_obs.get("path"):
        return
    memory = memory or Memory()
    learned = learn_labels_from_corrections(memory, doc_type, extract_tables(file_obs["path"]), corrections,
                                            file_obs["name"])
    if learned:
        memory.save()
        for label, field in learned:
            print(f"     🧠 Noted: '{label}' was printed next to the {field.replace('_', ' ')}")


def review_invoice(file_obs: dict, classification: dict, memory: Memory | None = None) -> None:
    """Ask a human to accept or correct an invoice the pipeline is unsure about."""
    record = classification["invoice_extraction"]
    print(f"\n  🧾 Review invoice fields for {file_obs['name']}")
    for field, value in record["fields"].items():
        source = record["field_sources"].get(field, {}).get("method", "-")
        print(f"     {field:13s} {str(value):30s} ({source})")
    print("     [a] Accept as is  [e] Edit fields  [s] Skip (keep in review queue)")
    answer = input("     Your choice: ").strip().lower()
    if answer not in {"a", "e"}:
        return

    corrections = {}
    if answer == "e":
        print("     Press Enter to keep a value.")
        for field in ("invoice_id", "vendor", "total_amount", "vat_rate", "due_date", "currency"):
            typed = input(f"     {field} [{record['fields'].get(field)}]: ").strip()
            if typed:
                corrections[field] = typed

    updated = apply_corrections(record, corrections)
    learn_labels(file_obs, "invoice", corrections, memory)
    classification["invoice_extraction"] = updated
    classification["invoice_fields"] = merge_invoice_fields(classification["invoice_fields"], updated["fields"])
    append_review({"name": file_obs["name"], "path": file_obs.get("path"),
                   "status": "corrected" if corrections else "accepted",
                   "corrections": corrections, "reasons": updated["resolved_reasons"]})
    print("     ✓ Saved — marked as human-verified")


def ask_for_feedback(file_obs: dict, result: dict) -> None:
    print(f"\n  ❓ Was this correct?  {file_obs['name']} → {result['category']}")
    print("     [y] Yes  [n] No, correct it  [s] Skip")
    answer = input("     Your choice: ").strip().lower()

    if answer == "n":
        all_categories = get_all_categories()
        print(f"     Categories: {', '.join(all_categories)}")
        print("     (You can type a new category to create it)")
        correct = input("     Correct category: ").strip().capitalize()

        if not correct:
            print("     Empty input — skipping")
            return

        if correct in all_categories:
            save_correction(file_obs, correct)
            print(f"     ✓ Saved — next time I'll classify {file_obs['extension']} as {correct}")
        else:
            confirm = input(f"     '{correct}' doesn't exist yet. Create it? [y/N]: ").strip().lower()
            if confirm == "y":
                add_custom_category(correct)
                save_correction(file_obs, correct)
                print(f"     ✓ Created '{correct}' and saved correction")
            else:
                print("     Cancelled")

    elif answer == "y":
        print("     ✓ Got it")

