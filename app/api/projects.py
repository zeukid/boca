import json
import uuid
import asyncio
import subprocess
import sys
import os
import shutil
import socket
import time
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db, Comparison, Project, ProjectStatus
from app.agents.ba_agent import run_ba_agent
from app.agents.architect_agent import run_architect_agent
from app.agents.dev_agent import run_dev_agent
from app.agents.qa_agent import run_qa_agent
from app.context import extract_document_text
from app.llm.repair import JsonRepairError

router = APIRouter(prefix="/api/projects", tags=["projects"])

PREVIEWS_DIR = Path(__file__).resolve().parents[2] / "previews"

_preview_processes: dict[str, subprocess.Popen] = {}
_preview_ports: dict[str, int] = {}
_preview_log_handles: dict[str, object] = {}
_port_counter = 9000
PREVIEW_START_TIMEOUT = 15
PREVIEW_POLL_INTERVAL = 0.5


def next_port() -> int:
    global _port_counter
    _port_counter += 1
    return _port_counter


class CreateProjectRequest(BaseModel):
    name: str
    requirement: str


class CompareModelsRequest(BaseModel):
    models: list[str]


class ProjectResponse(BaseModel):
    id: str
    name: str
    requirement: str
    status: str
    user_stories: Optional[str] = None
    architecture: Optional[str] = None
    generated_code: Optional[str] = None
    qa_review: Optional[str] = None
    preview_port: Optional[str] = None
    repair_attempts: int = 0
    error_details: Optional[dict] = None
    context_documents: list[str] = []
    created_at: str

    model_config = {"from_attributes": True}


@router.post("", response_model=ProjectResponse)
def create_project(req: CreateProjectRequest, db: Session = Depends(get_db)):
    project = Project(
        id=str(uuid.uuid4()),
        name=req.name,
        requirement=req.requirement,
        status=ProjectStatus.draft,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return _to_response(project)


@router.get("", response_model=list[ProjectResponse])
def list_projects(db: Session = Depends(get_db)):
    projects = db.query(Project).order_by(Project.created_at.desc()).all()
    return [_to_response(p) for p in projects]


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    return _to_response(project)


@router.delete("/{project_id}")
def delete_project(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    _stop_preview(project_id)
    db.query(Comparison).filter(Comparison.project_id == project_id).delete()
    db.delete(project)
    db.commit()
    return {"ok": True}


@router.post("/{project_id}/compare")
async def compare_models(
    project_id: str,
    req: CompareModelsRequest,
    db: Session = Depends(get_db),
):
    project = _get_or_404(project_id, db)
    models = [model.strip() for model in req.models if model.strip()]
    if len(models) != 2 or len(set(models)) != 2:
        raise HTTPException(400, "Provide exactly two distinct model names.")

    results = []
    for model in models:
        output = ""
        try:
            async for chunk in run_ba_agent(
                project.requirement,
                model_override=model,
            ):
                output += chunk
        except JsonRepairError as exc:
            raise HTTPException(
                502,
                detail={
                    "message": f"{model} failed to produce valid BA JSON.",
                    "model": model,
                    "error": exc.to_dict(),
                },
            ) from exc

        metrics = _score_ba_output(output)
        comparison = Comparison(
            id=str(uuid.uuid4()),
            project_id=project_id,
            model=model,
            agent="ba",
            output=output,
            score=metrics["score"],
            created_at=datetime.now(timezone.utc),
        )
        db.add(comparison)
        db.commit()
        db.refresh(comparison)
        results.append(_comparison_response(comparison, metrics))

    return {"project_id": project_id, "comparisons": results}


@router.get("/{project_id}/context")
def list_context(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    docs = json.loads(project.context_documents or "[]")
    return {"documents": [{"name": d.get("name", "document"), "chars": len(d.get("text", ""))} for d in docs]}


@router.post("/{project_id}/context")
async def add_context(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    project = _get_or_404(project_id, db)
    content = await file.read()
    text = extract_document_text(file.filename, content)
    docs = json.loads(project.context_documents or "[]")
    docs.append({"name": file.filename, "text": text})
    project.context_documents = json.dumps(docs)
    db.commit()
    return {"documents": [d["name"] for d in docs]}


@router.delete("/{project_id}/context/{index}")
def delete_context(project_id: str, index: int, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    docs = json.loads(project.context_documents or "[]")
    if index < 0 or index >= len(docs):
        raise HTTPException(404, "Context document not found.")
    docs.pop(index)
    project.context_documents = json.dumps(docs)
    db.commit()
    return {"documents": [d["name"] for d in docs]}


@router.api_route("/{project_id}/run-pipeline", methods=["GET", "POST"])
async def run_full_pipeline(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    context_docs = json.loads(project.context_documents or "[]")

    def record_repair_attempt(_attempt: int):
        project.repair_attempts += 1
        db.commit()

    async def pipeline_events():
        yield _sse("stage", {"stage": "ba", "message": "Business Analyst analyzing requirements..."})

        ba_output = ""
        async for chunk in run_ba_agent(
            project.requirement,
            context_documents=context_docs,
            on_repair_attempt=record_repair_attempt,
        ):
            ba_output += chunk
            yield _sse("ba_chunk", {"text": chunk})

        project.user_stories = ba_output
        project.status = ProjectStatus.awaiting_approval
        db.commit()
        yield _sse("stage", {"stage": "ba_done", "message": "User stories generated!"})

        await asyncio.sleep(0.5)
        project.status = ProjectStatus.running_architect
        db.commit()
        yield _sse("stage", {"stage": "architect", "message": "Architect designing system..."})

        arch_output = ""
        async for chunk in run_architect_agent(
            ba_output,
            context_documents=context_docs,
            on_repair_attempt=record_repair_attempt,
        ):
            arch_output += chunk
            yield _sse("architect_chunk", {"text": chunk})

        project.architecture = arch_output
        project.status = ProjectStatus.awaiting_architecture
        db.commit()
        yield _sse("stage", {"stage": "architect_done", "message": "Architecture designed!"})

        await asyncio.sleep(0.5)
        project.status = ProjectStatus.running_dev
        db.commit()
        yield _sse("stage", {"stage": "dev", "message": "Developer generating code..."})

        dev_output = ""
        async for chunk in run_dev_agent(
            project.requirement,
            arch_output,
            ba_output,
            context_documents=context_docs,
            on_repair_attempt=record_repair_attempt,
        ):
            dev_output += chunk
            yield _sse("dev_chunk", {"text": chunk})

        project.generated_code = dev_output
        db.commit()
        yield _sse("stage", {"stage": "dev_done", "message": "Code generated!"})

        await asyncio.sleep(0.5)
        project.status = ProjectStatus.running_qa
        db.commit()
        yield _sse("stage", {"stage": "qa", "message": "QA reviewing generated code..."})

        qa_output = ""
        main_py = _extract_generated_main_py(dev_output)
        async for chunk in run_qa_agent(
            main_py,
            ba_output,
            on_repair_attempt=record_repair_attempt,
        ):
            qa_output += chunk
            yield _sse("qa_chunk", {"text": chunk})

        project.qa_review = qa_output
        project.status = ProjectStatus.completed
        db.commit()
        yield _sse(
            "stage",
            {"stage": "qa_done", "message": "QA review complete! Ready to preview."},
        )
        yield _sse(
            "complete",
            {
                "project_id": project_id,
                "repair_attempts": project.repair_attempts,
            },
        )

    async def event_stream():
        project.repair_attempts = 0
        project.error_details = None
        project.status = ProjectStatus.running_ba
        db.commit()
        try:
            async for event in pipeline_events():
                yield event
        except JsonRepairError as exc:
            error_details = exc.to_dict()
            error_details["total_repair_attempts"] = project.repair_attempts
            project.status = ProjectStatus.failed
            project.error_details = json.dumps(error_details)
            db.commit()
            yield _sse("pipeline_error", error_details)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/{project_id}/run-qa")
async def run_qa(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    if not project.generated_code:
        raise HTTPException(400, "No generated code yet. Run the pipeline first.")

    project.status = ProjectStatus.running_qa
    project.error_details = None
    db.commit()

    def record_repair_attempt(_attempt: int):
        project.repair_attempts += 1
        db.commit()

    try:
        qa_output = ""
        main_py = _extract_generated_main_py(project.generated_code)
        async for chunk in run_qa_agent(
            main_py,
            project.user_stories or "",
            on_repair_attempt=record_repair_attempt,
        ):
            qa_output += chunk

        project.qa_review = qa_output
        project.status = ProjectStatus.completed
        db.commit()
        return json.loads(qa_output)
    except JsonRepairError as exc:
        error_details = exc.to_dict()
        error_details["total_repair_attempts"] = project.repair_attempts
        project.status = ProjectStatus.failed
        project.error_details = json.dumps(error_details)
        db.commit()
        raise HTTPException(502, detail=error_details)


@router.post("/{project_id}/preview")
def start_preview(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)

    if not project.generated_code:
        raise HTTPException(400, "No generated code yet. Run the pipeline first.")

    _stop_preview(project_id)

    try:
        code_data = json.loads(project.generated_code)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', project.generated_code, re.DOTALL)
        if match:
            code_data = json.loads(match.group())
        else:
            raise HTTPException(400, "Generated code is not valid JSON")

    preview_dir = PREVIEWS_DIR / project_id
    if preview_dir.exists():
        shutil.rmtree(preview_dir)
    preview_dir.mkdir(parents=True)
    log_path = preview_dir / "preview.log"

    files = code_data.get("files", [])
    for file_info in files:
        file_path = preview_dir / file_info["path"]
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(file_info["content"], encoding="utf-8")

    port = next_port()
    _preview_ports[project_id] = port

    req_file = preview_dir / "requirements.txt"
    if req_file.exists():
        try:
            install_result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-r",
                    str(req_file.resolve()),
                ],
                cwd=str(preview_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired as exc:
            output = _decode_subprocess_output(exc.stdout)
            _write_preview_log(log_path, output)
            raise _preview_error(
                project_id,
                "dependency_install_timeout",
                "Dependency installation timed out after 60 seconds.",
                output,
            )

        _write_preview_log(log_path, install_result.stdout)
        if install_result.returncode != 0:
            raise _preview_error(
                project_id,
                "dependency_install_failed",
                "Could not install generated requirements.txt dependencies.",
                install_result.stdout,
                returncode=install_result.returncode,
            )

    run_cmd = code_data.get("run_command", "uvicorn main:app --reload")
    run_cmd = run_cmd.replace("8001", str(port)).replace("8000", str(port))

    cmd_parts = run_cmd.split()
    cmd_parts = [sys.executable, "-m"] + cmd_parts if cmd_parts[0] == "uvicorn" else cmd_parts

    log_handle = log_path.open("a", encoding="utf-8", buffering=1)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--host", "0.0.0.0"],
            cwd=str(preview_dir),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        log_handle.close()
        _write_preview_log(log_path, f"{type(exc).__name__}: {exc}\n")
        raise _preview_error(
            project_id,
            "preview_launch_failed",
            "Could not launch the preview process.",
            _read_preview_log(log_path),
        )

    _preview_processes[project_id] = proc
    _preview_log_handles[project_id] = log_handle

    if not _wait_for_port(port, proc):
        _stop_preview(project_id)
        project.preview_port = None
        db.commit()
        raise _preview_error(
            project_id,
            "preview_start_failed",
            f"Preview server did not open port {port} within {PREVIEW_START_TIMEOUT} seconds.",
            _read_preview_log(log_path),
            returncode=proc.poll(),
        )

    project.preview_port = str(port)
    db.commit()
    return {"port": port, "url": f"http://localhost:{port}", "pid": proc.pid}


@router.get("/{project_id}/preview/logs")
async def stream_preview_logs(project_id: str, db: Session = Depends(get_db)):
    _get_or_404(project_id, db)
    log_path = _preview_log_path(project_id)
    if not log_path.exists():
        raise HTTPException(404, "No preview logs are available for this project.")

    async def log_stream():
        with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
            while True:
                chunk = log_file.read(4096)
                if chunk:
                    yield chunk
                    continue

                proc = _preview_processes.get(project_id)
                if not proc or proc.poll() is not None:
                    final_chunk = log_file.read()
                    if final_chunk:
                        yield final_chunk
                    break
                await asyncio.sleep(PREVIEW_POLL_INTERVAL)

    return StreamingResponse(log_stream(), media_type="text/plain; charset=utf-8")


@router.delete("/{project_id}/preview")
def stop_preview(project_id: str, db: Session = Depends(get_db)):
    project = _get_or_404(project_id, db)
    _stop_preview(project_id)
    project.preview_port = None
    db.commit()
    return {"ok": True}


def _stop_preview(project_id: str):
    proc = _preview_processes.pop(project_id, None)
    if proc:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log_handle = _preview_log_handles.pop(project_id, None)
    if log_handle:
        log_handle.close()
    _preview_ports.pop(project_id, None)


def _wait_for_port(port: int, proc: subprocess.Popen) -> bool:
    deadline = time.monotonic() + PREVIEW_START_TIMEOUT
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(PREVIEW_POLL_INTERVAL)
    return False


def _preview_log_path(project_id: str) -> Path:
    return PREVIEWS_DIR / project_id / "preview.log"


def _write_preview_log(log_path: Path, output: str):
    if not output:
        return
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(output)
        if not output.endswith("\n"):
            log_file.write("\n")


def _read_preview_log(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    return log_path.read_text(encoding="utf-8", errors="replace")[-12000:]


def _decode_subprocess_output(output) -> str:
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output or ""


def _preview_error(
    project_id: str,
    error_type: str,
    message: str,
    logs: str,
    returncode: int | None = None,
) -> HTTPException:
    return HTTPException(
        status_code=500,
        detail={
            "type": error_type,
            "message": message,
            "returncode": returncode,
            "logs": logs[-12000:],
            "logs_url": f"/api/projects/{project_id}/preview/logs",
        },
    )


def _get_or_404(project_id: str, db: Session) -> Project:
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(404, f"Project {project_id} not found")
    return project


def _extract_generated_main_py(generated_code: str) -> str:
    try:
        code_data = json.loads(generated_code)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Generated code is not valid JSON") from exc

    for file_info in code_data.get("files", []):
        path = str(file_info.get("path", "")).replace("\\", "/")
        if path == "main.py" or path.endswith("/main.py"):
            content = file_info.get("content")
            if isinstance(content, str) and content.strip():
                return content

    raise HTTPException(400, "Generated code does not contain main.py")


def _to_response(project: Project) -> dict:
    return {
        "id": project.id,
        "name": project.name,
        "requirement": project.requirement,
        "status": project.status,
        "user_stories": project.user_stories,
        "architecture": project.architecture,
        "generated_code": project.generated_code,
        "qa_review": project.qa_review,
        "preview_port": project.preview_port,
        "repair_attempts": project.repair_attempts or 0,
        "error_details": (
            json.loads(project.error_details)
            if project.error_details
            else None
        ),
        "context_documents": [
            doc.get("name", "document")
            for doc in json.loads(project.context_documents or "[]")
        ],
        "created_at": project.created_at.isoformat() if project.created_at else "",
    }


def _score_ba_output(output: str) -> dict:
    data = json.loads(output)
    stories = data.get("user_stories") or []
    risks = data.get("risks") or []
    criteria = [
        criterion
        for story in stories
        for criterion in (story.get("acceptance_criteria") or [])
    ]
    quality_criteria = sum(
        1
        for criterion in criteria
        if all(word in criterion.lower() for word in ("given", "when", "then"))
    )
    criteria_quality = (
        round(quality_criteria / len(criteria) * 100)
        if criteria
        else 0
    )

    story_score = min(len(stories) / 3, 1) * 30
    risk_score = min(len(risks), 3) / 3 * 20
    criteria_score = criteria_quality / 100 * 40
    completeness_score = min(
        sum(bool(data.get(field)) for field in (
            "project_summary",
            "personas",
            "non_functional_requirements",
            "clarification_questions",
        )) / 4,
        1,
    ) * 10

    return {
        "score": round(
            story_score + risk_score + criteria_score + completeness_score,
            1,
        ),
        "story_count": len(stories),
        "risk_count": len(risks),
        "criteria_count": len(criteria),
        "criteria_quality": criteria_quality,
    }


def _comparison_response(comparison: Comparison, metrics: dict) -> dict:
    return {
        "id": comparison.id,
        "project_id": comparison.project_id,
        "model": comparison.model,
        "agent": comparison.agent,
        "output": comparison.output,
        "score": comparison.score,
        "metrics": metrics,
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
