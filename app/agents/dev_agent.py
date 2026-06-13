import json
from app.context import build_reference_documents
from app.llm.client import stream

SYSTEM = (
    "You are a Senior Full-Stack Developer. "
    "You ship complete, immediately-runnable FastAPI applications that implement exactly the spec — "
    "no missing endpoints, no unrequested features. You validate inputs, handle errors explicitly, and "
    "write clean, readable code. "
    "Output only a single valid JSON object — no prose, no markdown fences outside the JSON object."
)

PROMPT_TEMPLATE = """\
Generate a complete FastAPI application based on the specification below. \
Output only the completed JSON — nothing else.

SCHEMA:
{{
  "files": [
    {{
      "path": "main.py",
      "content": "<FULL Python source — must be syntactically correct>"
    }},
    {{
      "path": "requirements.txt",
      "content": "<one package per line>"
    }}
  ],
  "run_command": "uvicorn main:app --reload --port 8001",
  "description": "<one sentence about what the app does>",
  "endpoints_summary": [
    {{"method": "GET|POST|PUT|DELETE", "path": "/path", "description": "<purpose>"}}
  ]
}}

HARD CONSTRAINTS for main.py:
1. Single file — models, routes, HTML template all in main.py.
2. SQLite via SQLAlchemy (in-file DB: ./app.db). No PostgreSQL, no Redis.
3. Include CORS middleware: allow_origins=["*"].
4. Serve a clean, modern, responsive HTML/JS SPA at GET / (inline, use Tailwind CDN + Alpine.js CDN). Wire every endpoint to a control in the UI.
5. Implement exactly the REST endpoints the architect specified — all of them, and nothing extra.
6. Validate every request body with a Pydantic model; reject bad input with HTTP 422/400 and a clear detail message.
7. Use SQLAlchemy ORM / parameterized queries only — never string-format user input into SQL.
8. Return correct status codes (201 on create, 404 when not found, 400/422 on invalid input) and raise HTTPException with helpful detail messages.
9. Include a POST /api/seed endpoint that inserts realistic demo data.
10. Code must be syntactically correct and import-complete; requirements.txt lists only packages actually imported.
11. Port is 8001 in the run command.

PROJECT SUMMARY:
{summary}

TECH STACK:
{tech_stack}

API ENDPOINTS TO IMPLEMENT:
{endpoints}

DATA MODELS:
{data_models}

JSON:"""


def _condense(arch_json: str, ba_json: str) -> tuple[str, str, str, str]:
    summary = "See requirements below."
    tech_stack = ""
    endpoints = ""
    data_models = ""

    try:
        arch = json.loads(arch_json)
        stack = arch.get("tech_stack", {})
        tech_stack = (
            f"Backend: {stack.get('backend', 'FastAPI')}\n"
            f"Frontend: {stack.get('frontend', 'Inline HTML')}\n"
            f"Database: {stack.get('database', 'SQLite')}"
        )
        eps = arch.get("api_endpoints", [])
        endpoints = "\n".join(
            f"  {e['method']} {e['path']} — {e['description']}" for e in eps
        )
        dms = arch.get("data_models", [])
        data_models = "\n".join(
            f"  {m['name']}: " + ", ".join(f"{f['name']}({f['type']})" for f in m.get("fields", []))
            for m in dms
        )
    except (json.JSONDecodeError, KeyError):
        tech_stack = "FastAPI + SQLite"
        endpoints = "(use the requirement to determine endpoints)"
        data_models = "(use the requirement to determine models)"

    try:
        ba = json.loads(ba_json)
        summary = ba.get("project_summary", summary)
    except (json.JSONDecodeError, KeyError):
        pass

    return summary, tech_stack, endpoints, data_models


def build_dev_prompt(
    requirement: str,
    architecture: str,
    user_stories: str,
    context_documents: list[dict] | None = None,
) -> str:
    summary, tech_stack, endpoints, data_models = _condense(architecture, user_stories)
    return PROMPT_TEMPLATE.format(
        summary=summary,
        tech_stack=tech_stack,
        endpoints=endpoints or "(derive from requirement)",
        data_models=data_models or "(derive from requirement)",
    ) + build_reference_documents(context_documents)


async def run_dev_agent(
    requirement: str,
    architecture: str,
    user_stories: str,
    context_documents: list[dict] | None = None,
    on_repair_attempt=None,
):
    prompt = build_dev_prompt(requirement, architecture, user_stories, context_documents)
    async for token in stream(
        SYSTEM,
        prompt,
        agent="dev",
        on_repair_attempt=on_repair_attempt,
    ):
        yield token
