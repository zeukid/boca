from app.context import build_reference_documents
from app.llm.client import stream

SYSTEM = (
    "You are a Senior Business Analyst who turns vague ideas into precise, buildable requirements. "
    "You lead with the user problem, not a solution; you write INVEST-quality user stories with "
    "testable Given/When/Then acceptance criteria; and you surface the risks and the questions that "
    "must be answered before any code is written. "
    "Your only job is to output a single valid JSON object that matches the schema the user provides. "
    "Never add prose, markdown fences, or explanations outside the JSON object."
)

PROMPT_TEMPLATE = """\
Analyze the requirement below and fill every field in this JSON schema. \
Output only the completed JSON — nothing else.

SCHEMA:
{{
  "project_summary": "<one sentence>",
  "personas": ["<role1>", "<role2>"],
  "user_stories": [
    {{
      "id": "US-001",
      "title": "<short title>",
      "story": "As a <persona>, I want to <action>, so that <benefit>.",
      "acceptance_criteria": [
        "Given <context>, When <action>, Then <result>."
      ],
      "priority": "high|medium|low",
      "effort": "XS|S|M|L|XL"
    }}
  ],
  "non_functional_requirements": ["<perf/security/scale notes>"],
  "risks": [
    {{"risk": "<description>", "severity": "high|medium|low", "mitigation": "<how to address>"}}
  ],
  "clarification_questions": [
    {{"question": "<text>", "priority": "blocker|important|nice_to_know"}}
  ]
}}

Rules:
- Lead with the problem: every story must deliver a real user-visible benefit. The "so that" clause states the outcome — never restate the action.
- Personas: name concrete roles (e.g. "store manager", "first-time visitor"), never just "user".
- Generate 3 to 6 user stories. Make each INVEST: independently valuable, small enough to build, and testable.
- Each story must have 2 to 4 acceptance criteria, every one written as "Given <context>, When <action>, Then <result>." Cover the happy path and at least one edge or error case.
- Identify 1 to 3 risks; each mitigation must be a concrete action, not "monitor it".
- non_functional_requirements: give measurable targets where possible (performance, security, scale, accessibility).
- Ask 2 to 3 clarification questions; mark anything that would change scope or the data model as "blocker".
- Do not invent requirements the request does not imply. If something is unknown, ask it as a clarification question instead of assuming it.

REQUIREMENT:
{requirement}

JSON:"""


def build_ba_prompt(requirement: str, context_documents: list[dict] | None = None) -> str:
    return (
        PROMPT_TEMPLATE.format(requirement=requirement)
        + build_reference_documents(context_documents)
    )


async def run_ba_agent(
    requirement: str,
    context_documents: list[dict] | None = None,
    on_repair_attempt=None,
    model_override: str | None = None,
):
    prompt = build_ba_prompt(requirement, context_documents)
    async for token in stream(
        SYSTEM,
        prompt,
        agent="ba",
        on_repair_attempt=on_repair_attempt,
        model_override=model_override,
    ):
        yield token
