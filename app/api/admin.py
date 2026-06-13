import io
import json
import zipfile

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.database import AgentFeedback, get_db

router = APIRouter(prefix="/api/admin", tags=["admin"])

DATASET_FILES = {
    "ba": "dataset_ba.jsonl",
    "architect": "dataset_architect.jsonl",
    "dev": "dataset_dev.jsonl",
}


@router.get("/export-dataset")
def export_dataset(db: Session = Depends(get_db)):
    rows = (
        db.query(AgentFeedback)
        .filter(
            AgentFeedback.agent.in_(DATASET_FILES),
            or_(
                AgentFeedback.rating == "good",
                AgentFeedback.corrected_output.is_not(None),
            ),
        )
        .order_by(AgentFeedback.created_at, AgentFeedback.id)
        .all()
    )

    records_by_agent = {agent: [] for agent in DATASET_FILES}
    for row in rows:
        assistant_content = (
            row.corrected_output
            if row.corrected_output is not None
            else row.output
        )
        records_by_agent[row.agent].append(
            {
                "messages": [
                    {"role": "system", "content": row.system_prompt},
                    {"role": "user", "content": row.input_prompt},
                    {"role": "assistant", "content": assistant_content},
                ]
            }
        )

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for agent, filename in DATASET_FILES.items():
            jsonl = "".join(
                json.dumps(record, ensure_ascii=False) + "\n"
                for record in records_by_agent[agent]
            )
            zip_file.writestr(filename, jsonl.encode("utf-8"))
    archive.seek(0)

    return StreamingResponse(
        archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="boca_dataset.zip"',
        },
    )
