# HTTP API and Docker

Part of the [Invoice Guard Agent](../README.md) documentation.

## HTTP API

```
pip install -e ".[api]"
uvicorn src.api:app
```

`POST /documents` (multipart `file`) returns the extracted fields, duplicate flag and guardrail findings;
`GET /documents/{id}` returns a stored result; `GET /healthz` is the health check; interactive docs are at `/docs`.
The model is chosen with the same `IDP_LLM_PROVIDER` / `IDP_LLM_MODEL` variables as the CLI (default: local Ollama).

### Docker

```powershell
copy .env.example .env                       # edit provider/model; .env is git-ignored
docker compose up --build                    # API on http://localhost:8000 (uses Ollama on the host)
docker compose --profile ollama up --build   # also starts an Ollama container (set OLLAMA_URL=http://ollama:11434)
docker compose exec ollama ollama pull llama3.2
curl.exe http://localhost:8000/healthz
curl.exe -F "file=@invoice.pdf" http://localhost:8000/documents
```

The image runs as a non-root user with Tesseract installed. Uploads, memory and logs live on the `idp-data` volume;
model files on `ollama-models`. For a hosted provider set `IDP_LLM_PROVIDER` and its API key in `.env`.
