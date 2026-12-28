# LLM Gateway with Smart Fallbacks

A FastAPI gateway that routes chat requests by task, applies per-team rate and
budget controls, stores conversation history in PostgreSQL, and falls back
between hosted and local LLM providers. Long conversations are compacted into
rolling summaries by Ollama.

## Technology stack

| Component | Technology |
| --- | --- |
| API | FastAPI |
| Rate limits and team budgets | Redis |
| Canonical conversations and summaries | PostgreSQL, SQLAlchemy async |
| LLM providers | OpenAI, Gemini, Ollama |
| Tracing | OpenTelemetry |
| Metrics and scraping | Prometheus |
| Dashboards | Grafana |

## Architecture and request flow

1. `POST /v1/chat` checks the team's Redis token bucket and USD budget.
2. The gateway loads the prior summary and unsummarized messages from
   PostgreSQL, then adds the current request messages.
3. The task router selects a provider and model. Retryable provider failures
   invoke the configured fallback.
4. Successful usage is priced and deducted from the team's Redis budget. The
   current user and assistant messages are persisted in PostgreSQL.
5. When active context exceeds `SUMMARIZATION_TOKEN_THRESHOLD`, a background
   task summarizes older messages with Ollama and keeps the latest four raw
   messages.
6. OpenTelemetry exports request/provider spans to the gateway console.
   Prometheus scrapes `/metrics`; Grafana provisions the Prometheus datasource
   and LLM Gateway dashboard automatically.

## Quickstart

From the project root, create the local environment file and start the stack:

```powershell
Copy-Item .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:1b
```

Fill in any hosted provider API keys in `.env` if you plan to use those
providers. The gateway can use Ollama without cloud keys.

## Example requests

Check service health:

```powershell
curl.exe http://localhost:8000/health
```

Send a local Ollama chat request:

```powershell
curl.exe -X POST "http://localhost:8000/v1/chat" -H "Content-Type: application/json" --data-raw '{"team_id":"demo-team","conversation_id":"demo-conversation","task_type":"summarize","provider_override":"ollama","messages":[{"role":"user","content":"Summarize the purpose of an LLM gateway."}]}'
```

Inspect a team's remaining budget:

```powershell
curl.exe http://localhost:8000/v1/teams/demo-team/budget
```

Inspect the rolling summary and unsummarized message count:

```powershell
curl.exe http://localhost:8000/v1/conversations/demo-conversation/context
```

Read Prometheus metrics:

```powershell
curl.exe http://localhost:8000/metrics
```

## Local dashboards and API docs

- FastAPI docs: <http://localhost:8000/docs>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000>

Grafana provisions the dashboard in the **LLM Gateway** folder. The default
Grafana credentials are `admin` / `admin` unless changed in Grafana.

## Tests

Install the application and test dependencies, then run the unit suite:

```powershell
python -m pip install -r requirements.txt
python -m pip install pytest pytest-asyncio
python -m pytest -v
```

The unit tests use fakes/mocks and do not require live Redis, PostgreSQL, or
provider API keys.

## Load test

With the stack running and the Ollama model pulled, run:

```powershell
python scripts/load_test.py --requests 20 --concurrency 10
```

The script targets Ollama, reuses the default load-test team for rate limiting,
and reports successful, rate-limited, and failed requests plus average and P95
latency. Override the endpoint, team, or load with `--url`, `--team-id`,
`--requests`, and `--concurrency`.
