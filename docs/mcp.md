# MCP server

Part of the [Invoice Guard Agent](../README.md) documentation.

## MCP server

`idp-mcp` exposes the agent to any [MCP](https://modelcontextprotocol.io) client such as Claude Desktop or Claude Code, over stdio, built on the official Python SDK (`MCPServer`, the former FastMCP). It is **read-only by default** and follows the same privacy rules as the CLI.

| Tool | What it does |
|---|---|
| `process_document(path)` | Classifies one document and extracts, checks and duplicate-checks it. Moves nothing. |
| `list_needs_review()` | Documents waiting for a human, with reasons. |
| `ask_documents(question)` | Corpus agent question across processed documents. |
| `get_report(name)` | `documents`, `invoices`, `spend-by-vendor`, `vat-summary`, `review` or `payments`. |

Resources: `idp://vendors` (vendor profiles, IBANs masked) and `idp://audit` (recent audit log entries).

**Permissions.** Documents are read only from folders given with `--root` (default: the current folder); other paths and `..` tricks are refused. `--allow-write` additionally lets `process_document` record its extraction and queue the document for review, as a CLI run does. Files are never moved. A hosted model never sees sensitive documents, and `ask_documents` is refused on one, unless you pass `--allow-cloud-sensitive`.

```powershell
pip install -e .
idp-mcp --root C:\Users\you\Documents\invoices      # or: python -m src.mcp_server --root ...
```

**Claude Desktop (Windows).** Edit `%APPDATA%\Claude\claude_desktop_config.json` (Settings, Developer, Edit Config) and restart Claude Desktop. Use the full path to the Python of the environment where you installed the project:

```json
{
  "mcpServers": {
    "invoice-guard-agent": {
      "command": "C:\\Users\\you\\invoice-guard-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server", "--root", "C:\\Users\\you\\Documents\\invoices"],
      "cwd": "C:\\Users\\you\\invoice-guard-agent",
      "env": { "IDP_LLM_PROVIDER": "ollama" }
    }
  }
}
```

For a free hosted provider add `"IDP_LLM_PROVIDER": "groq"` and `"GROQ_API_KEY": "..."` to `env`, and use test documents only. On macOS the file is `~/Library/Application Support/Claude/claude_desktop_config.json`.
