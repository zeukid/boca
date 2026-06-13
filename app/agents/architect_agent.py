from app.context import build_reference_documents
from app.llm.client import stream

SYSTEM = (
    "You are a Principal Software Architect. "
    "Design the simplest architecture that satisfies the user stories, favouring a monolith-first approach. "
    "Every choice names its trade-off, prefers reversible decisions over 'optimal' ones, and earns its "
    "complexity. Model the domain before picking technology, and make sure every component, data model, "
    "and endpoint traces back to a story. "
    "Output only a single valid JSON object — no prose outside the object."
)

PROMPT_TEMPLATE = """\
Given the user stories below, fill every field in this JSON schema. \
Output only the completed JSON — nothing else.

SCHEMA:
{{
  "recommended_stack": {{
    "name": "<e.g. FastAPI Monolith>",
    "description": "<2-3 sentences>",
    "why": "<why this fits the stories>"
  }},
  "tech_stack": {{
    "backend": "<language + framework>",
    "frontend": "<framework or 'server-side HTML'>",
    "database": "<e.g. SQLite / PostgreSQL>",
    "additional": ["<e.g. Redis for sessions>"]
  }},
  "components": [
    {{"name": "<component>", "purpose": "<what it does>", "technology": "<tech used>"}}
  ],
  "data_models": [
    {{
      "name": "<ModelName>",
      "fields": [
        {{"name": "<field>", "type": "string|integer|datetime|boolean|json", "description": "<purpose>"}}
      ]
    }}
  ],
  "api_endpoints": [
    {{
      "method": "GET|POST|PUT|DELETE",
      "path": "/api/v1/<resource>",
      "description": "<what it does>",
      "request_body": "<optional description>",
      "response": "<description of response>"
    }}
  ],
  "architecture_diagram": "<mermaid graph TB code — include all major components and data flows>",
  "estimated_timeline": {{
    "total_weeks": 3,
    "breakdown": [
      {{"phase": "<name>", "weeks": 1, "description": "<scope>"}}
    ]
  }},
  "infrastructure_cost": {{
    "monthly_estimate": "$50-100",
    "breakdown": ["<line item>"]
  }}
}}

Rules:
- Pick the SIMPLEST stack that satisfies the stories (prefer a monolith over microservices for MVPs). Justify it in recommended_stack.why and name what you trade away.
- Domain first: data_models must cover every entity, relationship, and key invariant the stories imply — nothing orphaned, nothing speculative.
- Design RESTful endpoints: plural resource nouns and correct verbs (GET read, POST create, PUT/PATCH update, DELETE remove). Include 3-6 endpoints per user story (CRUD + any special actions).
- Traceability: every component and endpoint must map to a user story. Do not add services or "future-proofing" the stories do not need.
- Note the main quality-attribute concern (performance, reliability, or data integrity) inside the relevant component's purpose.
- Mermaid diagram must be valid `graph TB` syntax covering all major components and data flows, with no Markdown fences.
- Keep estimates realistic for a small team; prefer fewer, well-scoped phases.

USER STORIES (JSON):
{user_stories}

JSON:"""


def build_architect_prompt(user_stories: str, context_documents: list[dict] | None = None) -> str:
    return (
        PROMPT_TEMPLATE.format(user_stories=user_stories)
        + build_reference_documents(context_documents)
    )


async def run_architect_agent(
    user_stories: str,
    context_documents: list[dict] | None = None,
    on_repair_attempt=None,
):
    prompt = build_architect_prompt(user_stories, context_documents)
    async for token in stream(
        SYSTEM,
        prompt,
        agent="architect",
        on_repair_attempt=on_repair_attempt,
    ):
        yield token
