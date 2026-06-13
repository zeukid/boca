from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
import httpx

from app.llm.config import load as load_cfg, save as save_cfg

router = APIRouter(prefix="/api/settings", tags=["settings"])


class LLMConfig(BaseModel):
    backend: Optional[str] = None
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    hf_model: Optional[str] = None
    hf_token: Optional[str] = None
    hf_use_local: Optional[bool] = None
    base_model: Optional[str] = None
    adapter_path: Optional[str] = None
    ba_model: Optional[str] = None
    architect_model: Optional[str] = None
    dev_model: Optional[str] = None
    qa_model: Optional[str] = None


@router.get("")
def get_settings():
    cfg = load_cfg()
    masked = dict(cfg)
    if masked.get("hf_token"):
        masked["hf_token"] = masked["hf_token"][:8] + "..." if len(masked["hf_token"]) > 8 else "***"
    return masked


@router.patch("")
def update_settings(body: LLMConfig):
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    return save_cfg(updates)


@router.get("/ollama/models")
async def list_ollama_models():
    cfg = load_cfg()
    base_url = cfg["ollama_base_url"]
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return {"models": [m["name"] for m in data.get("models", [])]}
    except Exception as e:
        return {"models": [], "error": str(e)}


@router.get("/ollama/status")
async def ollama_status():
    cfg = load_cfg()
    base_url = cfg["ollama_base_url"]
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{base_url}/api/tags")
            return {"running": resp.status_code == 200}
    except Exception:
        return {"running": False}
