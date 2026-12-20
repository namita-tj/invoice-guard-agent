# Demo script: a changed IBAN gets caught (about 30 seconds)

Story: an invoice arrives from a known vendor, but the bank details have changed. The agent flags it, a person reviews it, and it is filed.
Record on Windows with Win+G (Xbox Game Bar), ScreenToGif or OBS. Use a dark terminal, a large font (18 pt or more), and run `cls` before recording.
Everything is synthetic, so nothing private appears on screen. The agent runs on rules and memory only, so no model or API key is needed.

## Before recording (not on camera)

```powershell
cd C:\Users\namit\local-idp-agent        # or invoice-guard-agent after the rename
py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -e .
python docs\demo\make_samples.py demo_inbox
python main.py --clear-memory
python main.py --path demo_inbox\trusted --move --no-index    # teaches the agent the vendor's IBAN
cls
```

Sample files created by `make_samples.py`:

| File | What it is |
|---|---|
| `demo_inbox\trusted\nordlicht_march.pdf` | Earlier invoice from Nordlicht Bürobedarf GmbH, already processed (vendor memory knows its IBAN) |
| `demo_inbox\nordlicht_april.pdf` | New invoice from the same vendor, a different IBAN |

## Storyboard

| Time | On screen | Say or caption |
|---|---|---|
| 0-4 s | `dir demo_inbox` shows `nordlicht_april.pdf` | "A new invoice arrives from a vendor I know." |
| 4-10 s | `python main.py --path demo_inbox --move --feedback --no-index` runs. The output shows `NEEDS REVIEW: vendor memory: IBAN changed ...` | "The numbers add up, but the bank details changed. Classic invoice fraud." |
| 10-18 s | The prompt `[a] Accept as is  [e] Edit fields  [s] Skip` appears. Press `s` first to keep it queued. | "The agent will not file it on its own: the file stays in `demo_inbox` and the audit log says HELD." |
| 18-23 s | `python main.py --review` lists the document with the reason | "It waits in the review queue." |
| 23-28 s | Phone a vendor (or just say so), then run the same command from step 2 again and press `a`; now it is filed | "I confirmed the new IBAN with the vendor, so I accept it." |
| 28-30 s | `python main.py --audit --audit-lines 3` shows HELD, then MOVED | "Every decision is in the audit log." |

If the second run files nothing, check that `demo_inbox\nordlicht_april.pdf` is still there (a held file never moves) and that `--move` is present. `python main.py --undo` reverses a run, and `python main.py --clear-memory` (answer `y` to both questions, the second clears the duplicate history) plus the "before recording" steps reset the demo.

## Screenshots to take

1. **Langfuse trace.** Set `IDP_LANGFUSE=1`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` (see [docs/tracing.md](../tracing.md)), run the demo command once, and open the trace for `nordlicht_april.pdf` showing the classify, extract and check spans. Save as `docs\images\langfuse-trace.png`.
2. **Claude Desktop calling the MCP tool.** Add the server as in the README (`python -m src.mcp_server --root C:\...\demo_inbox`), then ask Claude Desktop: "Process nordlicht_april.pdf and tell me if anything looks wrong." Capture the tool call (`process_document`) and the reply that mentions the changed IBAN. Save as `docs\images\mcp-claude-desktop.png`.

Crop to the relevant part and make sure no API keys or personal folders are visible.
