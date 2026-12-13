"""The fleet default: the LiteLLM model name ``default`` that fleet consumers and coding tools call.

A deployment owns the alias like any other (its ``alias`` column; the rename API sets it), and the LiteLLM sync
registers it like any other. This module adds the tracking around that name:

- ``owner()``: the deployment that owns ``default`` right now (remembered in the settings store so a restart —
  or the owner's removal — still knows it was there and whose name to mention);
- when the owner is renamed away or removed, its LiteLLM entry goes with it and requests for ``default`` fail
  at the gateway: ``check()`` (run after every LiteLLM sync) warns — log line plus one persistent insight,
  cleared when a new owner appears — and lists candidates (``candidates()``: largest context window first);
- ``set_default()``: move the alias to another deployment in one step (clearing the old owner first) — the
  single operation the admin API and the ``dgxmm-default`` CLI share.

DGXMM never picks a default by itself: with no owner it asks (the insight, the CLI prompt) and waits.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select

from dgxmm.db import Deployment
from dgxmm.deployer.service import DeployError

log = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "default"
MISSING_INSIGHT_KIND = "default_model_missing"
MISSING_DEDUPE_KEY = "default_model:missing"
MISSING_SUBJECT = "fleet:default-model"
OWNER_ID_KEY = "default_model.owner_id"
OWNER_NAME_KEY = "default_model.owner_name"


def candidate_key(v: dict) -> tuple:
    """Sort key of a candidate: context window (largest first, unknown last), then name for a stable order."""
    window = v.get("context_window")
    return (0 if isinstance(window, int) and window > 0 else 1, -(window if isinstance(window, int) else 0),
            str(v.get("name") or ""))


class DefaultTracker:
    def __init__(self, deployer, db, store, insights=None):
        self.deployer, self.db, self.store = deployer, db, store
        self.insights = insights  # InsightService: the missing-default warning (None: log only)
        deployer.before_removal_hooks.append(self._before_removal)
        deployer.removal_hooks.append(self._after_removal)

    # ---------- who owns the alias ----------
    def owner(self) -> dict | None:
        """The deployment that owns the ``default`` alias right now, else None. The remembered owner is checked
        first; a deployment that owns the alias without being remembered (set before this feature) is found by
        scanning. A removed owner is not returned (its row is gone)."""
        dep_id = self.store.get(OWNER_ID_KEY)
        if dep_id:
            try:
                view = self.deployer.view(int(dep_id))
            except (DeployError, ValueError, TypeError):
                view = None
            if view is not None and view.get("alias") == DEFAULT_MODEL_NAME:
                return view
        with self.db.session() as s:
            for d in s.scalars(select(Deployment).order_by(Deployment.id)):
                if not d.system and d.alias == DEFAULT_MODEL_NAME:
                    return self.deployer.view(d.id)
        return None

    def _remember(self, view: dict | None, *, keep_last: bool = False) -> None:
        """Record the owner. ``keep_last`` (the missing check): the owner id is cleared — nothing owns
        the alias — but the last owner's name is kept, so the warning can say whose it was."""
        self.store.set(OWNER_ID_KEY, str(view["id"]) if view else None)
        if view is not None or not keep_last:
            self.store.set(OWNER_NAME_KEY, view["name"] if view else None)

    # ---------- replacement ----------
    def candidates(self) -> list[dict]:
        """Deployments the fleet default may be set on: not system ones, not the current owner. On-demand
        deployments are fine (the first request wakes them). Largest context window first."""
        owner = self.owner()
        out = [v for v in self.deployer.list_views()
               if not v.get("system") and (owner is None or v["id"] != owner["id"])]
        return sorted(out, key=candidate_key)

    def set_default(self, dep_id: int) -> dict[str, Any]:
        """Move the ``default`` alias to deployment ``dep_id`` (clearing it from the current owner first) and
        remember the new owner. ``{"owner": view, "cleared": old owner's name | None, "previous": name | None}``."""
        target = self.deployer.view(dep_id)
        if target.get("system"):
            raise DeployError("system_deployment", f"{target['name']} is a system deployment and is never a model", 409)
        owner = self.owner()
        previous = owner["name"] if owner else self.store.get(OWNER_NAME_KEY)
        cleared = None
        if owner is not None and owner["id"] != dep_id:
            self.deployer.set_alias(owner["id"], None)  # frees the name; the sync drops the old LiteLLM entry
            cleared = owner["name"]
        if target.get("alias") != DEFAULT_MODEL_NAME:
            self.deployer.set_alias(dep_id, DEFAULT_MODEL_NAME)
        view = self.deployer.view(dep_id)
        self._remember(view)
        self.resolve_missing()
        log.info("the fleet default is now deployment %s (LiteLLM model name %r)", view["name"], DEFAULT_MODEL_NAME)
        return {"owner": view, "cleared": cleared, "previous": previous}

    # ---------- missing tracking ----------
    def _before_removal(self, dep_id: int) -> None:
        """Just before the deployment row is deleted: when it owns the alias, remember it (the row — and with it
        any scan for the owner — is gone afterwards), so the check still reports the default as missing by name."""
        try:
            with self.db.session() as s:
                dep = s.get(Deployment, dep_id)
            if dep is not None and not dep.system and dep.alias == DEFAULT_MODEL_NAME:
                self.store.set(OWNER_ID_KEY, str(dep_id))
                self.store.set(OWNER_NAME_KEY, dep.name)
                self.store.refresh()  # _after_removal's check reads it back from the database
        except Exception:
            log.exception("default-model: could not record the removal of the default deployment")

    def _after_removal(self, dep_id: int) -> None:
        self.check()

    def check(self) -> None:
        """After every LiteLLM sync (and a removal): warn while no deployment owns the alias, clear the warning
        once one does. Never raises: the sync loop must not break over the warning."""
        try:
            self._check()
        except Exception:
            log.exception("default-model: could not check the fleet default")

    def _check(self) -> None:
        owner = self.owner()
        gone = self.store.get(OWNER_NAME_KEY)  # the owner as of the last check: the removed one, or one renamed away
        self._remember(owner, keep_last=owner is None)
        if owner is not None:
            self.resolve_missing()
            return
        names = [v["name"] for v in self.candidates() if v["name"] != gone][:6]
        if names:
            hint = (f"Set one with: dgxmm-default set <name> (or give a deployment the model name \"default\"). "
                    f"Candidates, largest context first: {', '.join(names)}.")
        else:
            hint = "No other deployment exists: deploy one first, then set it as the default."
        body = ("No deployment is registered in LiteLLM under the model name \"default\" — the name every fleet "
                "consumer and coding tool calls. Until one is set, requests for \"default\" fail at the gateway."
                + (f" The last one was {gone}." if gone else "") + f" {hint}")
        if self.insights is None:
            log.warning("the fleet default is missing: %s", body)
            return
        self.insights.upsert(
            MISSING_INSIGHT_KIND, "default_model", MISSING_SUBJECT, "warning",
            "LiteLLM has no model named default" + (f" ({gone} was removed)" if gone else ""),
            body[:4000], dedupe_key=MISSING_DEDUPE_KEY, source="rules",
            action={"type": "copy", "text": "dgxmm-default list"})

    def resolve_missing(self) -> None:
        if self.insights is None:
            return
        try:
            self.insights.resolve(MISSING_DEDUPE_KEY)
        except Exception:
            log.exception("default-model: could not resolve the missing-default insight")