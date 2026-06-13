import io
import json
import unittest
import zipfile
from unittest.mock import patch

import httpx
from httpx import ASGITransport
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from main import app
from app.database import Base, Project, get_db


CANNED = {
    "ba": json.dumps({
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
        "non_functional_requirements": ["Performance"],
        "risks": [{"risk": "scope", "severity": "medium", "mitigation": "trim"}],
        "clarification_questions": [{"question": "auth?", "priority": "important"}],
    }),
    "architect": json.dumps({
        "recommended_stack": {"name": "FastAPI Monolith", "description": "d", "why": "w"},
        "tech_stack": {"backend": "FastAPI", "frontend": "HTML", "database": "SQLite", "additional": []},
        "components": [],
        "data_models": [{"name": "Todo", "fields": [{"name": "id", "type": "integer", "description": "id"}]}],
        "api_endpoints": [{"method": "GET", "path": "/api/todos", "description": "list"}],
        "architecture_diagram": "graph TB\nA-->B",
        "estimated_timeline": {"total_weeks": 2, "breakdown": []},
        "infrastructure_cost": {"monthly_estimate": "$10", "breakdown": []},
    }),
    "dev": json.dumps({
        "files": [
            {"path": "main.py", "content": "from fastapi import FastAPI\napp = FastAPI()"},
            {"path": "requirements.txt", "content": "fastapi"},
        ],
        "run_command": "uvicorn main:app --port 8001",
        "description": "app",
        "endpoints_summary": [],
    }),
    "qa": json.dumps({
        "syntax_valid": True,
        "issues": [],
        "missing_features": [],
        "security_flags": [],
        "test_cases": [{"name": "root", "endpoint": "/", "method": "GET", "expected_status": 200}],
        "overall_score": 8,
        "score_rationale": "good",
    }),
}


async def fake_raw_stream(system, user, agent, model_override=None):
    yield CANNED.get(agent, "{}")


class ApiFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

        def override_get_db():
            db = self.Session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()

    def client(self):
        return httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://t")

    async def _create(self, c, name="P", requirement="Build a todo app"):
        res = await c.post("/api/projects", json={"name": name, "requirement": requirement})
        return res.json()

    async def test_project_crud_and_context_field(self):
        async with self.client() as c:
            project = await self._create(c)
            self.assertEqual(project["status"], "draft")
            self.assertEqual(project["context_documents"], [])

            listed = (await c.get("/api/projects")).json()
            self.assertEqual(len(listed), 1)

            got = (await c.get(f"/api/projects/{project['id']}")).json()
            self.assertEqual(got["id"], project["id"])

            self.assertEqual((await c.delete(f"/api/projects/{project['id']}")).json(), {"ok": True})
            self.assertEqual((await c.get("/api/projects")).json(), [])

    async def test_full_pipeline_completes(self):
        with patch("app.llm.client._raw_stream", fake_raw_stream):
            async with self.client() as c:
                project = await self._create(c)
                pid = project["id"]

                resp = await c.post(f"/api/projects/{pid}/run-pipeline")
                body = resp.text
                self.assertEqual(resp.status_code, 200)
                for marker in ("event: ba_chunk", "event: architect_chunk",
                               "event: dev_chunk", "event: qa_chunk", "event: complete"):
                    self.assertIn(marker, body)

                final = (await c.get(f"/api/projects/{pid}")).json()
                self.assertEqual(final["status"], "completed")
                json.loads(final["user_stories"])
                json.loads(final["architecture"])
                json.loads(final["generated_code"])
                json.loads(final["qa_review"])

    async def test_context_injected_into_agent_prompts(self):
        captured = {}

        async def spy(system, user, agent, model_override=None):
            captured[agent] = user
            yield CANNED.get(agent, "{}")

        with patch("app.llm.client._raw_stream", spy):
            async with self.client() as c:
                project = await self._create(c)
                pid = project["id"]

                files = {"file": ("spec.txt", b"ZZUNIQUECONTEXT tags and full text search", "text/plain")}
                up = await c.post(f"/api/projects/{pid}/context", files=files)
                self.assertEqual(up.json(), {"documents": ["spec.txt"]})

                await c.post(f"/api/projects/{pid}/run-pipeline")

                self.assertIn("ZZUNIQUECONTEXT", captured["ba"])
                self.assertIn("ZZUNIQUECONTEXT", captured["architect"])
                self.assertIn("ZZUNIQUECONTEXT", captured["dev"])
                self.assertNotIn("ZZUNIQUECONTEXT", captured["qa"])

    async def test_context_upload_list_delete(self):
        async with self.client() as c:
            project = await self._create(c)
            pid = project["id"]
            await c.post(f"/api/projects/{pid}/context",
                         files={"file": ("a.txt", b"alpha context", "text/plain")})
            listed = (await c.get(f"/api/projects/{pid}/context")).json()
            self.assertEqual(listed["documents"][0]["name"], "a.txt")
            self.assertGreater(listed["documents"][0]["chars"], 0)

            deleted = await c.delete(f"/api/projects/{pid}/context/0")
            self.assertEqual(deleted.json(), {"documents": []})

    async def test_compare_rejects_invalid_models(self):
        async with self.client() as c:
            project = await self._create(c)
            pid = project["id"]
            same = await c.post(f"/api/projects/{pid}/compare", json={"models": ["m1", "m1"]})
            self.assertEqual(same.status_code, 400)
            one = await c.post(f"/api/projects/{pid}/compare", json={"models": ["m1"]})
            self.assertEqual(one.status_code, 400)

    async def test_compare_returns_two_scored_results(self):
        with patch("app.llm.client._raw_stream", fake_raw_stream):
            async with self.client() as c:
                project = await self._create(c)
                pid = project["id"]
                res = await c.post(f"/api/projects/{pid}/compare", json={"models": ["m1", "m2"]})
                self.assertEqual(res.status_code, 200)
                comparisons = res.json()["comparisons"]
                self.assertEqual(len(comparisons), 2)
                self.assertEqual({c["model"] for c in comparisons}, {"m1", "m2"})
                for comp in comparisons:
                    self.assertIn("score", comp)
                    self.assertEqual(comp["metrics"]["story_count"], 3)

    async def test_feedback_capture_and_dataset_export(self):
        async with self.client() as c:
            project = await self._create(c)
            pid = project["id"]

            db = self.Session()
            proj = db.query(Project).filter(Project.id == pid).first()
            proj.user_stories = CANNED["ba"]
            proj.architecture = CANNED["architect"]
            proj.generated_code = CANNED["dev"]
            db.commit()
            db.close()

            self.assertEqual(
                (await c.post("/api/feedback", json={"project_id": pid, "agent": "ba", "rating": "good"})).status_code, 200)
            self.assertEqual(
                (await c.post("/api/feedback", json={"project_id": pid, "agent": "dev",
                                                     "rating": "bad", "corrected_output": "FIXED CODE"})).status_code, 200)

            count = (await c.get("/api/feedback/count")).json()
            self.assertEqual(count["total"], 2)
            self.assertEqual(count["good"], 1)
            self.assertEqual(count["corrected"], 1)

            export = await c.get("/api/admin/export-dataset")
            self.assertEqual(export.status_code, 200)
            archive = zipfile.ZipFile(io.BytesIO(export.content))
            dev_lines = archive.read("dataset_dev.jsonl").decode("utf-8").strip()
            record = json.loads(dev_lines)
            self.assertEqual(record["messages"][2]["content"], "FIXED CODE")

    async def test_feedback_rejected_without_output(self):
        async with self.client() as c:
            project = await self._create(c)
            res = await c.post("/api/feedback", json={"project_id": project["id"], "agent": "ba", "rating": "good"})
            self.assertEqual(res.status_code, 400)

    async def test_preview_requires_generated_code(self):
        async with self.client() as c:
            project = await self._create(c)
            res = await c.post(f"/api/projects/{project['id']}/preview")
            self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
