"""/api/default-model — the fleet default: who owns the LiteLLM model name ``default``, the candidates to
replace it with, and setting a new one (the operations the ``dgxmm-default`` CLI and the UI share).

    GET  /api/default-model   {"name", "owner": view | null, "candidates": [...], "missing": bool}
    POST /api/default-model   {"deployment_id": int} -> moves the alias; {"owner", "cleared", "previous"}

Admin-only both ways (setting the default changes LiteLLM's model list; the candidates are the deployment
list, which is admin-only here on purpose — the CLI mints an admin session for it).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, StrictInt

from dgxmm.api.errors import api_error
from dgxmm.audit import audit
from dgxmm.auth.deps import Principal, get_ctx, require_admin
from dgxmm.context import AppContext
from dgxmm.default_model import DEFAULT_MODEL_NAME
from dgxmm.deployer.service import DeployError

router = APIRouter(prefix="/api/default-model", tags=["default-model"])

VIEW_FIELDS = ("id", "name", "engine", "model_ref", "state", "mode", "alias", "model_name", "context_window")


def _out(v: dict) -> dict:
    return {k: v.get(k) for k in VIEW_FIELDS}


def _tracker(ctx: AppContext):
    tracker = getattr(ctx, "default_model", None)
    if tracker is None:
        raise api_error(503, "default_model_unavailable", "the default-model tracker is not running")
    return tracker


class SetIn(BaseModel):
    deployment_id: StrictInt = Field(ge=1)


@router.get("")
def default_model_state(ctx: AppContext = Depends(get_ctx), p: Principal = Depends(require_admin)):
    tracker = _tracker(ctx)
    owner = tracker.owner()
    return {"name": DEFAULT_MODEL_NAME, "owner": _out(owner) if owner else None,
            "candidates": [_out(v) for v in tracker.candidates()], "missing": owner is None}


@router.post("")
def set_default(body: SetIn, ctx: AppContext = Depends(get_ctx), p: Principal = Depends(require_admin)):
    tracker = _tracker(ctx)
    try:
        out = tracker.set_default(body.deployment_id)
    except DeployError as e:
        raise api_error(e.status, e.code, e.message, **(dict(getattr(e, "extra", {}) or {})))
    audit(ctx.db, p.user.id, "default_model_set", out["owner"]["name"],
          {"previous": out["previous"], "cleared": out["cleared"]})
    if ctx.litellm is not None:
        ctx.litellm.trigger()  # register the new owner, drop the old entry
    return {"name": DEFAULT_MODEL_NAME, "owner": _out(out["owner"]), "cleared": out["cleared"],
            "previous": out["previous"]}