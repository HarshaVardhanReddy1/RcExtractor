# RC Extraction Service

Production-grade FastAPI backend that extracts structured data from **Indian
Vehicle Registration Certificates (RC)**. A single API endpoint runs one of two
interchangeable AI pipelines, selected purely through configuration:

| Mode      | Flow                                              | Model (OpenRouter)              |
| --------- | ------------------------------------------------- | ------------------------------- |
| `OCR_LLM` | images → OCR → merged text → LLM → structured JSON | `openai/gpt-oss-120b`           |
| `VLM`     | images → vision-language model → structured JSON   | `qwen/qwen2.5-vl-72b-instruct`  |

The HTTP contract is **identical** regardless of mode.

---

## Architecture

Clean Architecture with a strictly inward dependency flow:

```
app/
├── api/              # FastAPI routes, middleware, DI wiring (HTTP only)
├── application/      # use cases, strategies, validation service
├── domain/           # entities, interfaces (ABCs), models, exceptions  ← no deps
├── infrastructure/   # OpenRouter clients, OCR engines, logging, storage
├── core/             # config, constants, security, DI container + factories
├── prompts/          # versioned prompt templates
├── schemas/          # Pydantic v2 transport models
└── main.py           # app factory + entrypoint
```

**Design patterns:** Strategy (interchangeable pipelines), Factory (strategy &
OCR selection), Dependency Injection (composition root in
`core/dependency_container`), Service Layer, Template Method (OCR base).

**SOLID highlights:**
- *SRP* — OCR, LLM, VLM, validation, and orchestration each live in their own unit.
- *OCP* — add a pipeline/engine by registering it in a factory; callers unchanged.
- *LSP* — every strategy satisfies `RCExtractionStrategy` and is swappable.
- *ISP* — small, focused provider interfaces.
- *DIP* — all layers depend on abstractions; concretes are wired only in the container.

---

## Quickstart (local)

```bash
python -m venv myenv
myenv\Scripts\activate            # Windows
# source myenv/bin/activate       # Linux/macOS

pip install -r requirements-dev.txt
# For OCR_LLM mode you also need an OCR engine:
# pip install -r requirements-ocr.txt

copy .env.example .env            # then set OPENROUTER_API_KEY
uvicorn app.main:app --reload
```

Open the interactive docs at <http://localhost:8000/docs>.

---

## Configuration

All settings are environment variables (see `.env.example`). Key ones:

| Variable                  | Default                              | Purpose                          |
| ------------------------- | ------------------------------------ | -------------------------------- |
| `EXTRACTION_MODE`         | `OCR_LLM`                             | `OCR_LLM` or `VLM`               |
| `OCR_ENGINE`              | `PADDLE`                             | `PADDLE` or `TESSERACT`          |
| `OPENROUTER_API_KEY`      | *(required for live calls)*          | OpenRouter credential            |
| `CHAT_MODEL`              | `openai/gpt-oss-120b`                | LLM used in `OCR_LLM` mode       |
| `VLM_MODEL`               | `qwen/qwen2.5-vl-72b-instruct`       | VLM used in `VLM` mode           |
| `REQUEST_TIMEOUT`         | `60`                                 | Per-request timeout (s)          |
| `API_KEY`                 | *(empty = auth disabled)*            | Require `X-API-Key` header       |
| `LOG_LEVEL` / `JSON_LOGS` | `INFO` / `true`                      | Structured logging               |

---

## API

### `POST /api/v1/rc/extract`

`multipart/form-data` with `front_image` and `back_image`.

```bash
curl -X POST http://localhost:8000/api/v1/rc/extract \
  -F "front_image=@front.jpg" \
  -F "back_image=@back.jpg"
```

Response:

```json
{
  "request_id": "…",
  "strategy_used": "VLM",
  "extraction_result": {
    "registration_number": "MH12AB1234",
    "owner_name": "…",
    "...": "...",
    "confidence_score": 0.92
  },
  "processing_time": 3.21,
  "timestamp": "…"
}
```

### Health

- `GET /health` — liveness.
- `GET /ready` — readiness with per-dependency checks.

---

## Docker

```bash
docker compose up --build            # VLM mode by default
# OCR_LLM image (heavier): build with INSTALL_OCR=true and set EXTRACTION_MODE=OCR_LLM
```

---

## Testing

```bash
pytest                               # run the suite
pytest --cov=app --cov-report=term-missing
```

Tests mock the OpenRouter HTTP boundary (`respx`) and use fake OCR/VLM
providers, so no GPU, OCR binary, or live API key is required.
