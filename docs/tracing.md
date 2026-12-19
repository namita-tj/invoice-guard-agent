# Tracing with Langfuse

Tracing is **off by default**. When on, each document becomes one trace:

```
document
├─ classify   (model call: provider, model, tokens, latency, cost)
├─ extract    (model calls, if the extractor asks the model)
└─ agents     (repair / schema agent steps and their model calls)
```

Model calls are captured by Langfuse's LangChain callback handler. Provider, model, tokens,
latency and estimated cost (the same numbers as `logs/llm_calls.jsonl`) are also set as
metadata on the span that made the call, so free-tier and local models show a cost of 0.
Runs are grouped as sessions, one per `idp` run.

## Option A: self-hosted (Docker, nothing leaves your machine)

```powershell
git clone https://github.com/langfuse/langfuse.git
cd langfuse
docker compose up
```

Open http://localhost:3000, create an account, a project and API keys.

## Option B: Langfuse Cloud free tier

Sign up at https://cloud.langfuse.com, create a project and keys. Prompts, which contain document
text, are sent there, so use it with public datasets only.

## Turn it on

```powershell
pip install -e ".[tracing]"
$env:IDP_LANGFUSE = "1"
$env:LANGFUSE_PUBLIC_KEY = "pk-lf-..."
$env:LANGFUSE_SECRET_KEY = "sk-lf-..."
$env:LANGFUSE_HOST = "http://localhost:3000"   # or https://cloud.langfuse.com
python main.py --path .\samples --provider groq
```

If the package is missing or the keys are absent, the run continues untraced.

> Screenshot: add `docs/images/langfuse-trace.png` after a first run (needs your Langfuse keys).
