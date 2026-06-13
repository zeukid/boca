import json
import unittest

from fastapi import HTTPException

from app.agents.ba_agent import build_ba_prompt
from app.agents.architect_agent import build_architect_prompt
from app.agents.dev_agent import build_dev_prompt, _condense
from app.agents.qa_agent import build_qa_prompt
from app.api.projects import _score_ba_output, _extract_generated_main_py


BA_JSON = json.dumps({
    "project_summary": "A todo app",
    "personas": ["User"],
    "user_stories": [
        {"id": "US-001", "title": "Create", "story": "As a user...",
         "acceptance_criteria": ["Given x, When y, Then z."], "priority": "high", "effort": "M"},
        {"id": "US-002", "title": "List", "story": "As a user...",
         "acceptance_criteria": ["Given a, When b, Then c."], "priority": "medium", "effort": "S"},
        {"id": "US-003", "title": "Delete", "story": "As a user...",
         "acceptance_criteria": ["Given d, When e, Then f."], "priority": "low", "effort": "S"},
    ],
    "non_functional_requirements": ["Performance: fast"],
    "risks": [{"risk": "scope", "severity": "medium", "mitigation": "trim"}],
    "clarification_questions": [{"question": "auth?", "priority": "important"}],
})

ARCH_JSON = json.dumps({
    "recommended_stack": {"name": "FastAPI Monolith", "description": "d", "why": "w"},
    "tech_stack": {"backend": "FastAPI", "frontend": "HTML", "database": "SQLite", "additional": []},
    "components": [],
    "data_models": [{"name": "Todo", "fields": [{"name": "id", "type": "integer", "description": "id"}]}],
    "api_endpoints": [{"method": "GET", "path": "/api/todos", "description": "list", "request_body": "", "response": "list"}],
    "architecture_diagram": "graph TB\nA-->B",
    "estimated_timeline": {"total_weeks": 2, "breakdown": []},
    "infrastructure_cost": {"monthly_estimate": "$10", "breakdown": []},
})

DEV_JSON = json.dumps({
    "files": [
        {"path": "main.py", "content": "from fastapi import FastAPI\napp = FastAPI()"},
        {"path": "requirements.txt", "content": "fastapi\nuvicorn"},
    ],
    "run_command": "uvicorn main:app --port 8001",
    "description": "app",
    "endpoints_summary": [],
})


class ScoreBaOutputTests(unittest.TestCase):
    def test_scores_well_formed_output(self):
        metrics = _score_ba_output(BA_JSON)
        self.assertEqual(metrics["story_count"], 3)
        self.assertEqual(metrics["criteria_count"], 3)
        self.assertEqual(metrics["criteria_quality"], 100)
        self.assertGreater(metrics["score"], 50)

    def test_low_quality_criteria_scores_lower(self):
        weak = json.dumps({"user_stories": [{"acceptance_criteria": ["it works"]}], "risks": []})
        metrics = _score_ba_output(weak)
        self.assertEqual(metrics["criteria_quality"], 0)


class ExtractMainPyTests(unittest.TestCase):
    def test_returns_main_py_content(self):
        content = _extract_generated_main_py(DEV_JSON)
        self.assertIn("FastAPI", content)

    def test_raises_when_no_main_py(self):
        payload = json.dumps({"files": [{"path": "other.py", "content": "x"}]})
        with self.assertRaises(HTTPException):
            _extract_generated_main_py(payload)

    def test_raises_on_invalid_json(self):
        with self.assertRaises(HTTPException):
            _extract_generated_main_py("not json")


class PromptBuilderTests(unittest.TestCase):
    def test_ba_prompt_includes_requirement(self):
        prompt = build_ba_prompt("Build a notes app")
        self.assertIn("Build a notes app", prompt)

    def test_ba_prompt_includes_context_documents(self):
        prompt = build_ba_prompt("req", [{"name": "spec", "text": "ZZCONTEXT"}])
        self.assertIn("REFERENCE DOCUMENTS", prompt)
        self.assertIn("ZZCONTEXT", prompt)

    def test_architect_prompt_includes_user_stories(self):
        prompt = build_architect_prompt(BA_JSON)
        self.assertIn("US-001", prompt)

    def test_dev_prompt_includes_endpoints_and_models(self):
        prompt = build_dev_prompt("req", ARCH_JSON, BA_JSON)
        self.assertIn("/api/todos", prompt)
        self.assertIn("Todo", prompt)

    def test_qa_prompt_includes_source(self):
        prompt = build_qa_prompt("print('hi')", BA_JSON)
        self.assertIn("print('hi')", prompt)


class CondenseTests(unittest.TestCase):
    def test_condenses_architecture(self):
        summary, tech_stack, endpoints, data_models = _condense(ARCH_JSON, BA_JSON)
        self.assertIn("FastAPI", tech_stack)
        self.assertIn("/api/todos", endpoints)
        self.assertIn("Todo", data_models)
        self.assertEqual(summary, "A todo app")

    def test_handles_malformed_architecture(self):
        summary, tech_stack, endpoints, data_models = _condense("not json", "not json")
        self.assertIn("FastAPI", tech_stack)


if __name__ == "__main__":
    unittest.main()
