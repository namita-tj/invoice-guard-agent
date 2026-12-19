"""
classifier.py — LLM-powered file classifier using local Ollama (llama3.2).

Falls back to rule-based classification if Ollama is unavailable,
so the agent always produces a result.
"""

import json

from pydantic import BaseModel, Field

from src.entities import extract_entities
from src.extractor import extract_text
from src.logger import get_logger
from src.memory import lookup
from src.tables import extract_tables, table_signals

log = get_logger(__name__)
CATEGORIES = {
    "Documents": {"extensions": [".pdf", ".docx", ".txt", ".pptx", ".xlsx"], "keywords": ["resume", "invoice", "notes", "report", "assignment"]},
    "Images": {"extensions": [".jpg", ".jpeg", ".png", ".svg", ".webp", ".gif"], "keywords": ["img", "image", "photo", "screenshot"]},
    "Code": {"extensions": [".py", ".js", ".java", ".cpp", ".ts", ".rs", ".go", ".html", ".json", ".yaml", ".yml", ".toml"], "keywords": ["src", "code", "script", "main", "app"]},
    "Archives": {"extensions": [".zip", ".rar", ".7z", ".tar", ".gz"], "keywords": ["archive", "backup"]},
    "Installers": {"extensions": [".exe", ".msi", ".dmg", ".pkg"], "keywords": ["setup", "installer"]},
    "Videos": {"extensions": [".mp4", ".mov", ".avi", ".mkv"], "keywords": ["video", "clip", "recording"]},
    "Audio": {"extensions": [".mp3", ".wav", ".flac", ".aac"], "keywords": ["audio", "music", "sound", "podcast"]},
}

VALID_CATEGORIES = list(CATEGORIES.keys()) + ["Unknown"]


class ClassificationOutput(BaseModel):
    category: str
    subcategory: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning: str = ""
    suggested_filename: str = ""


def _rule_based_classify(file_obs: dict) -> dict:
    name = file_obs["name"].lower()
    extension = file_obs["extension"].lower()
    best_match = {"category": "Unknown", "confidence": 0.0, "signals": []}

    for category, rules in CATEGORIES.items():
        score = 0.0
        signals = []
        if extension in rules["extensions"]:
            score += 0.6
            signals.append(f"extension:{extension}")
        for keyword in rules["keywords"]:
            if keyword in name:
                score += 0.2
                signals.append(f"keyword:{keyword}")
        if score > best_match["confidence"]:
            best_match = {"category": category, "confidence": min(score, 1.0), "signals": signals}

    result = {
        "name": file_obs["name"],
        "category": best_match["category"],
        "confidence": round(best_match["confidence"], 2),
        "signals": best_match["signals"],
        "method": "rule-based",
    }
    log.debug("Rule-based: %s → %s (%.2f)", file_obs["name"], result["category"], result["confidence"])
    return result


OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"

PROMPT_TEMPLATE = """You are an enterprise document classifier.
Classify this document based on its filename AND content.

Categories: {categories}

Document metadata:
Filename:   {name}
Extension:  {extension}
Size:       {size_kb} KB

Content preview (first 2000 chars):
{content}

Extracted entities:
{entities}

Table structure:
{tables}

Respond ONLY with valid JSON:
{{
  "category": "<category>",
  "subcategory": "<specific type e.g. invoice, nda, lab_result>",
  "confidence": <0.0-1.0>,
  "reasoning": "<one sentence>",
  "suggested_filename": "<structured name e.g. 2026-04-12_Siemens_Invoice_4521.pdf>"
}}"""


def _escape_prompt_template(template: str) -> str:
    escaped = template.replace("{", "{{").replace("}", "}}")
    for variable in ("categories", "name", "extension", "size_kb", "content", "entities", "tables",
                     "format_instructions"):
        escaped = escaped.replace("{{" + variable + "}}", "{" + variable + "}")
    return escaped


def _call_llm(file_obs: dict) -> dict | None:
    try:
        from langchain_core.output_parsers import PydanticOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_ollama import ChatOllama

        parser = PydanticOutputParser(pydantic_object=ClassificationOutput)
        size_kb = round(file_obs.get("size_bytes", 0) / 1024, 1)
        prompt = PromptTemplate(
            template=_escape_prompt_template(PROMPT_TEMPLATE + "\n\n{format_instructions}"),
            input_variables=["categories", "name", "extension", "size_kb", "content", "entities", "tables",
                             "format_instructions"],
        )
        llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0.1, format="json", client_kwargs={"timeout": 30})
        chain = prompt | llm | parser
        parsed_output = chain.invoke({
            "name": file_obs["name"],
            "extension": file_obs["extension"],
            "size_kb": size_kb,
            "content": file_obs.get("content", ""),
            "entities": json.dumps(file_obs.get("entities", {}), indent=2),
            "tables": describe_tables(file_obs.get("table_signals") or {}),
            "categories": ", ".join(VALID_CATEGORIES),
            "format_instructions": parser.get_format_instructions(),
        })
        parsed = parsed_output.model_dump()

        if parsed.get("category") not in VALID_CATEGORIES:
            log.warning("LLM returned invalid category '%s' for %s - correcting to Unknown", parsed.get("category"), file_obs["name"])
            parsed["category"] = "Unknown"

        log.debug("LLM: %s -> %s (%.2f)", file_obs["name"], parsed["category"], parsed.get("confidence", 0))
        return parsed
    except Exception as exc:
        log.warning("Ollama LangChain call failed for %s: %s", file_obs["name"], exc)
        return None


def describe_tables(signals: dict) -> str:
    """One short paragraph about the document's tables for the LLM prompt."""
    if not signals.get("table_count"):
        return "No tables found."
    lines = [f"{signals['table_count']} table(s)."]
    if signals.get("headers"):
        lines.append("Column headers: " + ", ".join(signals["headers"][:20]))
    if signals.get("titles"):
        lines.append("Table titles: " + ", ".join(signals["titles"][:5]))
    if signals.get("doc_type_hint"):
        lines.append(f"The table layout looks like a {signals['doc_type_hint']} "
                     f"({', '.join(signals['hint_evidence'])}).")
    return "\n".join(lines)


def classify_file(file_obs: dict) -> dict:
    print(f"  Classifying: {file_obs['name']}")

    content = ""
    entities = {}
    tables_info = table_signals([])
    if "path" in file_obs:
        content = extract_text(file_obs)
        entities = extract_entities(content) if content else {}
        tables_info = table_signals(extract_tables(file_obs["path"]))
        # Table headers such as Qty / Unit price / Amount are stronger evidence of the
        # document type than keywords, so they fill in what the text could not tell.
        hint = tables_info.get("doc_type_hint")
        if hint and entities.get("document_type", "unknown") == "unknown":
            entities["document_type"] = hint

    enriched_obs = dict(file_obs)
    enriched_obs["content"] = content
    enriched_obs["entities"] = entities
    enriched_obs["table_signals"] = tables_info

    rule_result = _rule_based_classify(file_obs)
    filename_signals = rule_result.get("signals", [])
    content_signals = {
        "content_extracted": bool(content),
        "document_type": entities.get("document_type", "unknown") if entities else "unknown",
        "references": entities.get("references", []) if entities else [],
        "is_sensitive": entities.get("is_sensitive", False) if entities else False,
        "tables": {
            "table_count": tables_info["table_count"],
            "doc_type_hint": tables_info["doc_type_hint"],
            "hint_evidence": tables_info["hint_evidence"],
        },
    }

    candidates = [{"method": "rule-based", "category": rule_result["category"], "confidence": rule_result["confidence"]}]
    evidence = {
        "filename_signals": filename_signals,
        "content_signals": content_signals,
        "memory_rule": None,
        "candidates": candidates,
    }

    memory_result = lookup(enriched_obs)
    if memory_result:
        memory_result["entities"] = entities
        memory_result["is_sensitive"] = content_signals["is_sensitive"]
        evidence["memory_rule"] = memory_result.get("matched_rule")
        evidence["candidates"] = [
            {"method": "memory", "category": memory_result["category"], "confidence": memory_result["confidence"]},
            *candidates,
        ]
        memory_result["evidence"] = evidence
        return memory_result

    llm_result = _call_llm(enriched_obs)
    if llm_result:
        category = llm_result.get("category", "Unknown")
        if category not in VALID_CATEGORIES:
            log.warning("Correcting invalid LLM category '%s' → Unknown", category)
            category = "Unknown"
        try:
            confidence = round(float(llm_result.get("confidence", 0.8)), 2)
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.8

        evidence["candidates"] = [
            {"method": "llm", "category": category, "confidence": confidence},
            *candidates,
        ]
        return {
            "name": file_obs["name"],
            "category": category,
            "subcategory": llm_result.get("subcategory") or content_signals["document_type"],
            "confidence": confidence,
            "reasoning": llm_result.get("reasoning", ""),
            "suggested_filename": llm_result.get("suggested_filename", ""),
            "entities": entities,
            "is_sensitive": content_signals["is_sensitive"],
            "method": "llm",
            "evidence": evidence,
        }

    rule_result["entities"] = entities
    if content_signals["document_type"] != "unknown":
        rule_result["subcategory"] = content_signals["document_type"]
        if rule_result["category"] == "Unknown":
            # e.g. a bank's CSV export: the extension says nothing, the content says statement
            rule_result["category"] = "Documents"
            rule_result["confidence"] = 0.7
            rule_result["signals"] = rule_result.get("signals", []) + [f"content:{content_signals['document_type']}"]
            evidence["candidates"][0].update(category="Documents", confidence=0.7)
    rule_result["is_sensitive"] = content_signals["is_sensitive"]
    rule_result["evidence"] = evidence
    return rule_result


if __name__ == "__main__":
    samples = [
        {"name": "resume_final_v3.pdf", "extension": ".pdf", "size_bytes": 204800},
        {"name": "screenshot_2024.png", "extension": ".png", "size_bytes": 512000},
        {"name": "data_pipeline.py", "extension": ".py", "size_bytes": 8192},
        {"name": "project_backup.zip", "extension": ".zip", "size_bytes": 1048576},
        {"name": "random_thing_xyz123.blob", "extension": ".blob", "size_bytes": 1024},
    ]
    for sample in samples:
        result = classify_file(sample)
        print(f"  -> {result['category']} ({result['confidence']}) [{result['method']}]")
        if result.get("reasoning"):
            print(f"     Reason: {result['reasoning']}")
