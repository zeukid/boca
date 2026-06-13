import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db, AgentFeedback, Project
from app.agents.ba_agent import SYSTEM as BA_SYSTEM, build_ba_prompt
from app.agents.architect_agent import SYSTEM as ARCH_SYSTEM, build_architect_prompt
from app.agents.dev_agent import SYSTEM as DEV_SYSTEM, build_dev_prompt
from app.agents.qa_agent import SYSTEM as QA_SYSTEM, build_qa_prompt

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


class FeedbackRequest(BaseModel):
    project_id: str
    agent: str
    rating: Optional[str] = None
    corrected_output: Optional[str] = None


def _main_py(generated_code: Optional[str]) -> str:
    if not generated_code:
        return ""
    try:
        data = json.loads(generated_code)
    except json.JSONDecodeError:
        return ""
    for file_info in data.get("files", []):
        path = str(file_info.get("path", "")).replace("\\", "/")
        if path == "main.py" or path.endswith("/main.py"):
            return file_info.get("content", "") or ""
    return ""


def _reconstruct(agent: str, project: Project) -> tuple[str, str, str]:
    context_docs = json.loads(project.context_documents or "[]")
    if agent == "ba":
        return BA_SYSTEM, build_ba_prompt(project.requirement, context_docs), project.user_stories or ""
    if agent == "architect":
        return ARCH_SYSTEM, build_architect_prompt(project.user_stories or "", context_docs), project.architecture or ""
    if agent == "dev":
        return (
            DEV_SYSTEM,
            build_dev_prompt(project.requirement, project.architecture or "", project.user_stories or "", context_docs),
            project.generated_code or "",
        )
    if agent == "qa":
        return QA_SYSTEM, build_qa_prompt(_main_py(project.generated_code), project.user_stories or ""), project.qa_review or ""
    raise HTTPException(400, f"Unknown agent: {agent!r}")


@router.post("")
def create_feedback(req: FeedbackRequest, db: Session = Depends(get_db)):
    if req.rating not in (None, "good", "bad"):
        raise HTTPException(400, "rating must be 'good' or 'bad'.")

    project = db.query(Project).filter(Project.id == req.project_id).first()
    if not project:
        raise HTTPException(404, f"Project {req.project_id} not found")

    system_prompt, input_prompt, output = _reconstruct(req.agent, project)
    if not output:
        raise HTTPException(400, f"No {req.agent} output to rate yet.")

    feedback = AgentFeedback(
        id=str(uuid.uuid4()),
        agent=req.agent,
        system_prompt=system_prompt,
        input_prompt=input_prompt,
        output=output,
        rating=req.rating,
        corrected_output=req.corrected_output,
        created_at=datetime.now(timezone.utc),
    )
    db.add(feedback)
    db.commit()
    return {"id": feedback.id}


@router.get("/count")
def feedback_count(db: Session = Depends(get_db)):
    total = db.query(AgentFeedback).count()
    good = db.query(AgentFeedback).filter(AgentFeedback.rating == "good").count()
    corrected = db.query(AgentFeedback).filter(AgentFeedback.corrected_output.is_not(None)).count()
    return {"total": total, "good": good, "corrected": corrected}
