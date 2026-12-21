"""LiteLLM integration: keep LiteLLM's DB-backed model list in sync with the deployments (one entry per
deployment, under its model name = alias or served name) and proxy the admin API (models, virtual keys).

Always-on deployments are registered while ready, pointing at the engine container. On-demand deployments are
registered in every state except failed, pointing at DGXMM's gateway (dgxmm/ondemand/gateway.py), which starts the
engine on the first request; their entry carries the on-demand key, which is never logged, returned or published.

The URL and master key are resolved at call time from the runtime settings store, so changes made in the UI
apply without a restart. The master key is never logged, returned or put into error messages.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx
from sqlalchemy import select

from dgxmm.config import LOCAL_NODE_ID, load_ondemand_key
from dgxmm.db import Database, Deployment
from dgxmm.ondemand import HEALTH_HEADER
from dgxmm.settings_store import LiteLLMConfig

log = logging.getLogger(__name__)

NO_DB_MESSAGE = ("LiteLLM is running without a database, so virtual keys are not available. Configure DATABASE_URL "
                 "for LiteLLM (with store_model_in_db: true) and restart it.")
_NO_DB_RE = re.compile(r"no (connected )?(db|database)|(db|database) (is )?not connected|not connected to (a |the )?(db|database)",
                       re.I)
_SK_RE = re.compile(r"sk-[A-Za-z0-9_.\-]{2,}")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{40,}\b")
NOT_CONFIGURED_MESSAGE = "no LiteLLM master key is set; add one in the LiteLLM settings or the secret file"
UNRESTRICTED = "all-proxy-models"
_HOST_RE = re.compile(r"[^A-Za-z0-9._\-]")
# on-demand entries' timeout/stream_timeout: a request may wait ondemand_queue_timeout_s for memory plus the start-up
ONDEMAND_MIN_TIMEOUT_S = 1200
ONDEMAND_START_MARGIN_S = 600
ONDEMAND_NOT_CONFIGURED = "ondemand_not_configured"


def ondemand_params(settings) -> dict:
    """litellm_params of on-demand entries: LiteLLM must not give up before the gateway's queue limit plus a start
    (max(ONDEMAND_MIN_TIMEOUT_S, ondemand_queue_timeout_s + ONDEMAND_START_MARGIN_S)), and must neither retry nor fail
    over a held request."""
    t = max(ONDEMAND_MIN_TIMEOUT_S, settings.ondemand_queue_timeout_s + ONDEMAND_START_MARGIN_S)
    return {"timeout": t, "stream_timeout": t, "num_retries": 0}


def ondemand_info() -> dict:
    """Extra model_info of on-demand entries. LiteLLM's health checks (``/health``, background checks) send a real
    completion; ``health_check_params`` is merged into that probe only, so it carries HEALTH_HEADER and the gateway
    answers it without waking the model (dgxmm/ondemand/gateway.py)."""
    return {"health_check_params": {"extra_headers": {HEALTH_HEADER: "1"}}}


def params_fingerprint(params: dict, info: dict | None = None) -> str:
    """Fingerprint of an entry's extra litellm_params and model_info (model_info.dgxmm_params_fp): a sync replaces an
    on-demand entry whose timeouts or health-check settings no longer match, and leaves it alone otherwise."""
    payload = {**params, "model_info": info} if info else params
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def window_info(v: dict) -> dict:
    """model_info telling clients a deployment's context window (``max_input_tokens``: the tokens one request may
    use, from the engine config; coding tools size their compaction from it). Empty when unknown."""
    window = v.get("context_window")
    return {"max_input_tokens": int(window)} if isinstance(window, int) and window > 0 else {}


_PRICE_FIELDS = (("input", "input_cost_per_token"), ("output", "output_cost_per_token"))


def _price_values(v: dict) -> dict[str, float]:
    """The deployment's price as {field: per-token rate}, from ``pricing`` (USD per million tokens, OpenRouter's
    units; LiteLLM bills per token, so each side is divided by 1e6). A side that is not set (or not a positive
    number) is left out."""
    p = v.get("pricing")
    if not isinstance(p, dict):
        return {}
    out: dict[str, float] = {}
    for side, field in _PRICE_FIELDS:
        val = p.get(side)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            out[field] = float(val) / 1_000_000
    return out


def pricing_params(v: dict) -> dict:
    """Extra litellm_params telling LiteLLM what a token of this deployment costs, so it computes a real spend
    instead of 0. These are self-hosted models with no entry in LiteLLM's built-in cost map, so without a price
    every request is billed 0. The deployment's ``pricing`` is in OpenRouter's units (USD per million tokens);
    LiteLLM bills per token, so each side is divided by 1e6.

    The price rides on **litellm_params**, not model_info: LiteLLM's /model/new and /model/update strip
    server-derived pricing fields (input/output_cost_per_token) from an incoming model_info — they are "display"
    values the Admin UI echoes back — but mirror them from litellm_params onto model_info and register them under
    the deployment's id in its cost map, which is what the spend log bills at. Returns {} when no price is set."""
    return _price_values(v)


def _params_match(fp: str | None, litellm_params: dict, params: dict | None, info: dict | None = None,
                  model_info: dict | None = None) -> bool:
    if not params:  # an always-on entry: no params fingerprint; its model_info (context window) field by field
        return all((model_info or {}).get(k) == v for k, v in (info or {}).items())
    if fp is not None:
        return fp == params_fingerprint(params, info)
    if any((model_info or {}).get(k) != v for k, v in (info or {}).items()):
        return False
    try:  # registered before params fingerprints: compare what /model/info shows
        return all(litellm_params.get(k) is not None and float(litellm_params[k]) == float(v)
                   for k, v in params.items())
    except (TypeError, ValueError):
        return False


def _stale_pricing(params: dict | None, want_params: dict | None) -> bool:
    """True when the registered entry's price (litellm_params) differs from what is wanted: a side present in the
    registered params but absent from the wanted params (the price was cleared or lowered to one side), or a side
    whose rate changed. The price rides on litellm_params (LiteLLM strips pricing fields from an incoming
    model_info), and an always-on entry has no params fingerprint to compare, so without this an entry registered
    with a price would be kept when the price is removed or changed, and LiteLLM would keep billing at the old
    rate."""
    have, want = params or {}, want_params or {}
    for _, field in _PRICE_FIELDS:
        h, w = have.get(field), want.get(field)
        if (h is None) != (w is None) or (h is not None and w is not None and float(h) != float(w)):
            return True
    return False


def key_fingerprint(api_key: str) -> str:
    """Non-reversible fingerprint of an entry's api_key (model_info.dgxmm_key_fp): LiteLLM's /model/info does not
    return the key, so this is how a sync notices that the on-demand key was rotated."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:12]


def registers(state: str, mode: str | None, system: bool) -> bool:
    """Should a deployment in ``state`` have a LiteLLM entry? Always-on (or unset mode): while ready. On-demand:
    in every state except failed (the gateway wakes it). System deployments: never."""
    if system:
        return False
    return state == "ready" or (mode == "on_demand" and state != "failed")


class LiteLLMError(Exception):
    """A failed LiteLLM call, already mapped to an API status/code with a scrubbed, user-facing message."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def scrub(text: str, *secrets: str | None) -> str:
    """Remove anything key-like from text that came from LiteLLM or httpx before it reaches users or logs."""
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    text = _SK_RE.sub("sk-***", text)
    return _HEX_RE.sub("<hash>", text)[:300]


def is_dgxmm_entry(m: dict) -> bool:
    """Did DGXMM register this /model/info entry? (it marks its own with ``model_info.dgxmm_id``)"""
    return bool((m.get("model_info") or {}).get("dgxmm_id"))


def api_base_host(m: dict) -> str | None:
    """The host of an entry's ``api_base`` (a container name or address) for messages: never userinfo, port, path
    or query. None when the entry has no usable URL (e.g. ``os.environ/...`` or a hosted provider)."""
    base = (m.get("litellm_params") or {}).get("api_base")
    if not isinstance(base, str) or "://" not in base:
        return None
    try:
        host = urlsplit(base).hostname or ""
    except ValueError:
        return None
    return _HOST_RE.sub("", host)[:64] or None


def foreign_entries(models: list[dict], model_name: str) -> list[dict]:
    """Entries LiteLLM serves under ``model_name`` that DGXMM did not create (static config.yaml entries, or DB
    entries some other tool added). DGXMM never changes or deletes these."""
    return [m for m in models if m.get("model_name") == model_name and not is_dgxmm_entry(m)]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error_message(r: httpx.Response) -> str:
    try:
        j = r.json()
    except ValueError:
        return r.text[:300]
    if isinstance(j, dict):
        err = j.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if j.get("detail"):
            d = j["detail"]
            return str(d.get("error", d) if isinstance(d, dict) else d)
    return str(j)[:300]


class LiteLLMClient:
    STATUS_TTL_S = 15.0       # cached connection status (GET /integrations/litellm, viewers included)
    DB_TTL_S = 15.0           # cached "does LiteLLM have a DB" answer used before key operations
    MODELS_TTL_S = 15.0       # cached model list for GET /integrations/litellm/models (viewers included)
    VERSION_TTL_S = 600.0
    VERSION_NEG_TTL_S = 30.0  # failed version lookups are retried after this long
    VERSION_FETCH_MAX_S = 30.0  # a version fetch may outlive the probe deadline (it finishes in the background)
    OPENAPI_MAX_BYTES = 4 * 1024 * 1024
    probe_deadline_s = 4.0    # one overall deadline for a status probe

    def __init__(self, http: httpx.AsyncClient, config: Callable[[], LiteLLMConfig],
                 clock: Callable[[], float] = time.monotonic):
        self.http, self._config, self.clock = http, config, clock
        self._versions: dict[str, tuple[float, str | None]] = {}
        self._status: dict[str, tuple[float, dict]] = {}
        self._db: dict[str, tuple[float, Any]] = {}
        self._keys: dict[str, tuple[float, list[dict]]] = {}
        self._models: dict[str, tuple[float, list[dict]]] = {}
        self._status_lock = asyncio.Lock()
        self._version_lock = asyncio.Lock()
        self._version_tasks: dict[str, asyncio.Future] = {}

    @classmethod
    def fixed(cls, base_url: str, key: str | None, http: httpx.AsyncClient) -> "LiteLLMClient":
        cfg = LiteLLMConfig(enabled=True, url=base_url.rstrip("/"), public_url="", master_key=key,
                            master_key_source="settings" if key else "none")
        return cls(http, lambda: cfg)

    def config(self) -> LiteLLMConfig:
        return self._config()

    def _fresh(self, cache: dict, url: str, ttl: float):
        hit = cache.get(url)
        return hit[1] if hit is not None and self.clock() - hit[0] < ttl else None

    # ---------- transport ----------
    async def _request(self, method: str, path: str, *, cfg: LiteLLMConfig | None = None, auth: bool = True,
                       timeout: float = 15, **kw) -> httpx.Response:
        cfg = cfg or self.config()
        if auth and not cfg.master_key:
            raise LiteLLMError(409, "litellm_not_configured", NOT_CONFIGURED_MESSAGE)
        headers = {"Authorization": f"Bearer {cfg.master_key}"} if auth else {}
        try:
            return await self.http.request(method, cfg.url + path, headers=headers, timeout=timeout, **kw)
        except httpx.HTTPError as e:
            detail = scrub(str(e), cfg.master_key)
            raise LiteLLMError(502, "litellm_unreachable",
                               f"could not reach LiteLLM at {cfg.url}: {type(e).__name__}" + (f" ({detail})" if detail else "")
                               ) from None

    def _error(self, r: httpx.Response, cfg: LiteLLMConfig) -> LiteLLMError:
        msg = scrub(_error_message(r), cfg.master_key)
        if _NO_DB_RE.search(msg):
            return LiteLLMError(409, "litellm_no_db", NO_DB_MESSAGE)
        if r.status_code in (401, 403):
            return LiteLLMError(502, "litellm_auth_failed",
                                "LiteLLM rejected the master key; check it in the LiteLLM settings")
        if r.status_code == 404:
            return LiteLLMError(404, "litellm_not_found", msg or "not found in LiteLLM")
        if 400 <= r.status_code < 500:
            return LiteLLMError(400, "litellm_rejected", f"LiteLLM rejected the request: {msg}")
        return LiteLLMError(502, "litellm_error", f"LiteLLM returned HTTP {r.status_code}: {msg}")

    async def _json(self, method: str, path: str, *, cfg: LiteLLMConfig | None = None, **kw) -> dict:
        """Authenticated call that must return a JSON object (anything else is a mapped LiteLLMError). ``cfg``
        defaults to the current settings; pass an explicit one only as resolved by the settings store (its key
        is bound to its URL)."""
        cfg = cfg or self.config()
        r = await self._request(method, path, cfg=cfg, **kw)
        if r.status_code >= 400:
            raise self._error(r, cfg)
        try:
            j = r.json()
        except ValueError:
            j = None
        if not isinstance(j, dict):
            raise LiteLLMError(502, "litellm_error", f"LiteLLM returned an unexpected response for {path}")
        return j

    # ---------- models ----------
    async def list_models(self, max_age: float = 0, *, cfg: LiteLLMConfig | None = None) -> list[dict]:
        """Every model LiteLLM serves. ``max_age`` > 0 allows a cached copy that young (DGXMM's own add/delete
        invalidate it); without it the list is always fetched fresh (sync, connection test)."""
        url = (cfg or self.config()).url
        if max_age and (hit := self._fresh(self._models, url, max_age)) is not None:
            return list(hit)
        data = (await self._json("GET", "/model/info", cfg=cfg, timeout=10)).get("data", [])
        if not isinstance(data, list):
            raise LiteLLMError(502, "litellm_error", "LiteLLM returned an unexpected model list")
        out = [m for m in data if isinstance(m, dict)]
        self._models[url] = (self.clock(), out)
        return list(out)

    async def list_dgxmm(self, *, cfg: LiteLLMConfig | None = None) -> list[dict]:
        return [m for m in await self.list_models(cfg=cfg) if is_dgxmm_entry(m)]

    async def add(self, model_name: str, api_base: str, served: str, dgxmm_id: str, *, api_key: str = "none",
                  params: dict | None = None, extra_info: dict | None = None) -> None:
        """Register one entry. ``api_key`` (sent to ``api_base``), extra ``params`` (litellm_params, e.g.
        timeouts) and ``extra_info`` (model_info, e.g. health-check settings) are optional; the key is scrubbed from
        any error and never logged. An entry with a real key carries its fingerprint (``model_info.dgxmm_key_fp``),
        never the key; ``params`` and ``extra_info`` their fingerprint (``model_info.dgxmm_params_fp``)."""
        info = {**(extra_info or {}), "dgxmm_id": dgxmm_id}
        if api_key != "none":
            info["dgxmm_key_fp"] = key_fingerprint(api_key)
        if params:
            info["dgxmm_params_fp"] = params_fingerprint(params, extra_info)
        body = {"model_name": model_name,
                "litellm_params": {"model": f"openai/{served}", "api_base": api_base, "api_key": api_key,
                                   **(params or {})},
                "model_info": info}
        try:
            await self._json("POST", "/model/new", json=body)
        except LiteLLMError as e:
            if api_key != "none" and api_key in e.message:
                raise LiteLLMError(e.status, e.code, scrub(e.message, api_key)) from None
            raise
        finally:
            self.invalidate_models()

    async def delete(self, model_id: str, *, cfg: LiteLLMConfig | None = None) -> None:
        try:
            await self._json("POST", "/model/delete", cfg=cfg, json={"id": model_id})
        finally:
            self.invalidate_models()

    # ---------- health ----------
    async def _readiness(self, cfg: LiteLLMConfig, timeout: float) -> dict:
        r = await self._request("GET", "/health/readiness", cfg=cfg, auth=False, timeout=timeout)
        try:
            j = r.json()
        except ValueError:
            return {}
        if isinstance(j, dict) and "db" in j:
            self._db[cfg.url] = (self.clock(), j.get("db"))
        return j if isinstance(j, dict) else {}

    async def _openapi_version(self, cfg: LiteLLMConfig, timeout: float) -> str | None:
        """Read info.version from /openapi.json (streamed, capped at OPENAPI_MAX_BYTES)."""
        buf = bytearray()
        try:
            async with self.http.stream("GET", cfg.url + "/openapi.json", timeout=timeout) as r:
                if r.status_code != 200:
                    return None
                async for chunk in r.aiter_bytes():
                    buf += chunk
                    if len(buf) > self.OPENAPI_MAX_BYTES:
                        return None
            v = ((json.loads(bytes(buf)) or {}).get("info") or {}).get("version")
            return str(v) if v else None
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            return None

    async def _version(self, cfg: LiteLLMConfig, readiness: dict, timeout: float) -> str | None:
        if readiness.get("litellm_version"):
            return str(readiness["litellm_version"])

        def cached():
            hit = self._versions.get(cfg.url)
            if hit is None:
                return False, None
            ttl = self.VERSION_TTL_S if hit[1] else self.VERSION_NEG_TTL_S
            return self.clock() - hit[0] < ttl, hit[1]

        ok, v = cached()
        if ok:
            return v
        async with self._version_lock:  # single flight: concurrent lookups share one fetch
            ok, v = cached()
            if ok:
                return v
            task = self._version_tasks.get(cfg.url)
            if task is None or task.done():
                task = asyncio.ensure_future(self._fetch_version(cfg, timeout))
                self._version_tasks[cfg.url] = task
        # Shielded: when the probe deadline cancels this wait the fetch carries on (bounded by
        # VERSION_FETCH_MAX_S) and fills the cache, so the next status read has the version.
        return await asyncio.shield(task)

    async def _fetch_version(self, cfg: LiteLLMConfig, timeout: float) -> str | None:
        # LiteLLM >= 1.7x no longer reports its version in /health/readiness; the OpenAPI document does
        try:
            v = await asyncio.wait_for(self._openapi_version(cfg, timeout), self.VERSION_FETCH_MAX_S)
        except asyncio.TimeoutError:
            v = None
        self._versions[cfg.url] = (self.clock(), v)
        return v

    def _with_version(self, url: str, out: dict) -> dict:
        """A status probed before the version was known gets it once a background fetch has found it."""
        if out.get("reachable") and not out.get("version"):
            hit = self._versions.get(url)
            if hit is not None and hit[1]:
                out["version"] = hit[1]
        return out

    async def _probe_into(self, out: dict, cfg: LiteLLMConfig, timeout: float) -> None:
        live = await self._request("GET", "/health/liveliness", cfg=cfg, auth=False, timeout=timeout)
        if live.status_code != 200 or "alive" not in live.text.lower():
            out["error"] = f"{cfg.url} is not a LiteLLM endpoint (/health/liveliness answered HTTP {live.status_code})"
            return
        out["reachable"] = True
        ready = await self._readiness(cfg, timeout)
        out["db"] = ready.get("db")
        out["version"] = await self._version(cfg, ready, timeout)

    async def probe(self, *, auth: bool = False, timeout: float = 5) -> dict:
        """Connection status. Never raises. With ``auth`` also checks the master key via /model/info."""
        cfg = self.config()
        out: dict[str, Any] = {"reachable": False, "version": None, "db": None, "error": None, "checked_at": _now()}
        if auth:
            out.update(auth_ok=None, models=None)
        try:
            await asyncio.wait_for(self._probe_into(out, cfg, timeout), self.probe_deadline_s)
        except LiteLLMError as e:
            out["error"] = e.message
        except asyncio.TimeoutError:
            if not out["reachable"]:
                out["error"] = f"timed out after {self.probe_deadline_s:g}s waiting for LiteLLM at {cfg.url}"
        if not out["reachable"]:
            return out
        if auth:
            if not cfg.master_key:
                out.update(auth_ok=False, error=cfg.master_key_hint or "no master key is set")
                return out
            try:
                out["models"] = len(await self.list_models())
                out["auth_ok"] = True
            except LiteLLMError as e:
                out.update(auth_ok=False if e.code == "litellm_auth_failed" else None, error=e.message)
        return out

    def cached_status(self) -> dict | None:
        """The status as of the last probe if still fresh (no network call), else None."""
        url = self.config().url
        hit = self._fresh(self._status, url, self.STATUS_TTL_S)
        return self._with_version(url, dict(hit)) if hit is not None else None

    async def status(self, *, force: bool = False) -> dict:
        """Unauthenticated connection status, cached STATUS_TTL_S per URL and fetched single-flight."""
        url = self.config().url
        if not force and (hit := self._fresh(self._status, url, self.STATUS_TTL_S)) is not None:
            return self._with_version(url, dict(hit))
        async with self._status_lock:
            if not force and (hit := self._fresh(self._status, url, self.STATUS_TTL_S)) is not None:
                return self._with_version(url, dict(hit))
            out = await self.probe()
            self._status[url] = (self.clock(), out)
            return dict(out)

    # ---------- virtual keys (need LiteLLM's DB) ----------
    async def require_db(self) -> None:
        cfg = self.config()
        if not cfg.master_key:
            raise LiteLLMError(409, "litellm_not_configured", NOT_CONFIGURED_MESSAGE)
        hit = self._db.get(cfg.url)
        if hit is not None and self.clock() - hit[0] < self.DB_TTL_S:
            db = hit[1]
        else:
            db = (await self._readiness(cfg, 10)).get("db")
        if db is not None and str(db).lower() != "connected":
            raise LiteLLMError(409, "litellm_no_db", NO_DB_MESSAGE)

    def invalidate_keys(self) -> None:
        self._keys.clear()

    def invalidate_models(self) -> None:
        self._models.clear()

    async def key_list(self, max_age: float = 0) -> list[dict]:
        """All keys (every page). ``max_age`` > 0 allows a cached copy that young."""
        url = self.config().url
        if max_age and (hit := self._fresh(self._keys, url, max_age)) is not None:
            return list(hit)
        await self.require_db()
        out: list[dict] = []
        page = 1
        while page <= 100:
            j = await self._json("GET", "/key/list", params={"return_full_object": "true", "size": 100, "page": page})
            keys = j.get("keys", [])
            out += [k for k in keys if isinstance(k, dict)] if isinstance(keys, list) else []
            try:
                pages = int(j.get("total_pages") or 1)
            except (TypeError, ValueError):
                pages = 1
            if page >= pages:
                break
            page += 1
        self._keys[url] = (self.clock(), out)
        return list(out)

    async def key_generate(self, body: dict) -> dict:
        await self.require_db()
        try:
            return await self._json("POST", "/key/generate", json=body)
        finally:
            self.invalidate_keys()

    async def key_update(self, token: str, changes: dict) -> dict:
        await self.require_db()
        try:
            return await self._json("POST", "/key/update", json={**changes, "key": token})
        finally:
            self.invalidate_keys()

    async def key_info(self, token: str) -> dict:
        await self.require_db()
        info = (await self._json("GET", "/key/info", params={"key": token})).get("info")
        return {**(info if isinstance(info, dict) else {}), "token": token}

    async def key_delete(self, token: str) -> None:
        await self.require_db()
        try:
            await self._json("POST", "/key/delete", json={"keys": [token]})
        finally:
            self.invalidate_keys()


_UNKNOWN, _OFF = object(), "off"  # LiteLLMSync._reported: before / after a failed sync; integration off


CONFLICT_INSIGHT_KIND = "litellm_conflict"


def conflict_key(dep_id: int) -> str:
    return f"{CONFLICT_INSIGHT_KIND}:{int(dep_id)}"


class LiteLLMSync:
    FOREIGN_CHECK_TIMEOUT_S = 5.0  # deploy/start/wake/rename wait at most this long for /model/info (then fail open)

    def __init__(self, client: LiteLLMClient | None, deployer, db: Database, events, insights=None):
        self.client, self.deployer, self.db, self.events = client, deployer, db, events
        self.insights = insights  # InsightService: one warning per deployment whose name LiteLLM also has elsewhere
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self.last: dict[str, Any] = {"ok": None, "status": None, "registered": 0, "removed": 0, "error": None,
                                     "code": None, "at": None}
        self.conflicts: dict[int, str] = {}       # deployment id -> why it is not registered (name clash)
        # deployment id -> {model_name, host, registered} when LiteLLM also has an entry under its model name that
        # DGXMM did not create (as of the last successful sync)
        self.name_conflicts: dict[int, dict] = {}
        self.registrations: dict[int, str] = {}   # deployment id -> model name, as of the last successful sync
        # on-demand deployments that should be registered, as of the last desired(): id -> None, or why they are
        # not (no on-demand key: their existing entries are left as they are, nothing is added)
        self.ondemand: dict[int, str | None] = {}
        self._key_error: str | None = None  # last on-demand key problem logged (logged once per change)
        # called (no arguments) after a successful sync that changed what is_registered reports, e.g. routing advice
        self.listeners: list[Callable[[], Any]] = []
        self._reported: object = _UNKNOWN  # what is_registered reported after the previous sync
        if deployer is not None:
            deployer.litellm_error = self.error_for  # deployment views carry the reason (list, detail, SSE)
            deployer.foreign_model_name = self.foreign_model  # deploy/start/wake/rename refuse foreign names

    def active(self) -> bool:
        return self.client is not None and self.client.config().active

    DEREGISTER_TIMEOUT_S = 15.0

    async def foreign_model(self, model_name: str | None) -> dict | None:
        """``{"host", "static"}`` of an entry LiteLLM already serves under ``model_name`` that DGXMM did not create,
        else None. Fails open: integration off, LiteLLM unreachable or an unexpected answer is None (not taken)."""
        if not model_name or not self.active():
            return None
        try:
            models = await asyncio.wait_for(self.client.list_models(), self.FOREIGN_CHECK_TIMEOUT_S)
        except (LiteLLMError, httpx.HTTPError, asyncio.TimeoutError, KeyError, ValueError, TypeError) as e:
            log.info("LiteLLM: could not check model name %s against LiteLLM (%s); not blocking", model_name,
                     e.message if isinstance(e, LiteLLMError) else type(e).__name__)
            return None
        found = foreign_entries(models, model_name)
        if not found:
            return None
        return {"host": api_base_host(found[0]), "static": not (found[0].get("model_info") or {}).get("db_model")}

    async def leave(self, cfg: LiteLLMConfig, apply: Callable[[], Any]) -> dict:
        """Remove every DGXMM-owned model (``model_info.dgxmm_id``) from the LiteLLM described by ``cfg`` — the
        settings in effect BEFORE a disable or URL change, so its key is the one bound to that URL and is sent
        nowhere else — then run ``apply`` (which persists the new settings). Both happen under the sync lock, so
        the sync loop cannot re-register in between. Best effort: ``apply`` runs even if LiteLLM is unreachable;
        the result says what was removed and what may remain."""
        async with self._lock:
            removed, listed, error = 0, None, None
            if self.client is not None and cfg.active:
                async def run():
                    nonlocal removed, listed
                    mine = await self.client.list_dgxmm(cfg=cfg)
                    listed = len(mine)
                    for m in mine:
                        await self.client.delete(m["model_info"]["id"], cfg=cfg)
                        removed += 1
                try:
                    await asyncio.wait_for(run(), self.DEREGISTER_TIMEOUT_S)
                except LiteLLMError as e:
                    error = e.message
                except asyncio.TimeoutError:
                    error = f"timed out after {self.DEREGISTER_TIMEOUT_S:g}s talking to LiteLLM at {cfg.url}"
                except (httpx.HTTPError, KeyError, ValueError, TypeError) as e:
                    error = f"unexpected response from LiteLLM at {cfg.url} ({type(e).__name__})"
            warning = None
            if error is not None:
                left = listed - removed if listed is not None else (
                    len(self.registrations) if self.last.get("ok") and self.registrations else None)
                what = f"{left} DGXMM model{'' if left == 1 else 's'}" if left else "DGXMM models"
                warning = (f"{what} may remain registered in {cfg.url}; remove them there, or re-enable the "
                           "integration with that URL to clean up")
                log.warning("LiteLLM: could not remove DGXMM models from %s: %s", cfg.url, error)
            else:
                self.registrations = {}
            apply()
            return {"deregistered": removed, "deregister_error": error, "warning": warning}

    def _ondemand_key(self) -> tuple[str | None, str | None]:
        """(key, None) or (None, why not). Read on every sync, so a key installed later needs no restart."""
        try:
            key, err = load_ondemand_key(self.deployer.settings), None
        except RuntimeError as e:
            key, err = None, f"on-demand models are not registered in LiteLLM: {e}"
        if err != self._key_error:
            self._key_error = err
            if err:
                log.warning("LiteLLM: %s", err)
        return key, err

    def desired(self) -> dict[tuple[str, str], tuple[str, str, str, dict | None]]:
        """(deployment id, model name) -> (api_base, served name, api_key, extra litellm_params). One entry per
        deployment that ``registers``: always-on ones point at the engine, on-demand ones at the gateway. Never two
        backends under one model name: the Deployer prevents that, but if it happens anyway the oldest deployment
        keeps the name and the others are recorded in ``self.conflicts``. On-demand deployments are left out while
        the on-demand key is missing (``self.ondemand`` says why); ``_sync`` leaves their entries untouched."""
        want: dict[tuple[str, str], tuple[str, str, str, dict | None]] = {}
        owner: dict[str, dict] = {}
        conflicts: dict[int, str] = {}
        ondemand: dict[int, str | None] = {}
        key: str | None = None
        key_err: str | None = None
        key_read = False
        settings = self.deployer.settings
        node_of = self.deployer.nodes_by_id()
        for v in sorted(self.deployer.list_views(), key=lambda v: v["id"]):
            on_demand = v.get("mode") == "on_demand"
            if not registers(v["state"], v.get("mode"), bool(v.get("system"))) or not v["served_name"]:
                continue  # system deployments (the decision model) are never LiteLLM models
            if not self.deployer.node_configured(node_of.get(v["id"], LOCAL_NODE_ID)):
                continue  # its node is no longer configured: nothing to point LiteLLM at (engine or gateway)
            if not on_demand and not v["port"]:
                continue
            name = v["alias"] or v["served_name"]
            if name in owner:
                conflicts[v["id"]] = (f"model name {name} is already registered for deployment {owner[name]['name']}; "
                                      "give this deployment a different model name")
                continue
            owner[name] = v
            if on_demand:
                if not key_read:
                    key, key_err = self._ondemand_key()
                    key_read = True
                ondemand[v["id"]] = key_err
                if key is None:
                    continue
                api_base = f"{settings.dgxmm_internal_url}/ondemand/{v['id']}/v1"
                want[(str(v["id"]), name)] = (api_base, v["served_name"], key,
                                                {**ondemand_params(settings), **pricing_params(v)},
                                                {**ondemand_info(), **window_info(v)})
            else:
                api_base = self.deployer.base_url_for(v) + "/v1"
                # the engine's own key (none for a deployment from before engine keys); a key that appears or
                # changes is a new fingerprint, so _sync replaces the entry
                engine_key = self.deployer.api_key_for(v) or "none"
                # the price rides on litellm_params (LiteLLM strips pricing fields from an incoming model_info);
                # it is part of the params, so a changed or cleared price re-registers the entry
                price = pricing_params(v)
                params = price or None
                want[(str(v["id"]), name)] = (api_base, v["served_name"], engine_key, params, window_info(v) or None)
        self.conflicts = conflicts
        self.ondemand = ondemand
        if conflicts:
            log.warning("LiteLLM: %d deployment(s) not registered because of a model name clash", len(conflicts))
        return want

    def _set_status(self, ready_status: str) -> None:
        changed = []
        with self.db.session() as s:
            for d in s.scalars(select(Deployment)):
                reg = registers(d.state, d.mode, bool(d.system))
                status = ready_status if reg else ("disabled" if ready_status == "disabled" else "none")
                if d.system:
                    status = "none"
                if reg and ready_status == "synced" and (d.id in self.conflicts or self.ondemand.get(d.id)):
                    status = "error"
                if reg and ready_status == "synced" and d.id in self.name_conflicts:
                    status = "conflict"
                if d.litellm_status != status:
                    d.litellm_status = status
                    changed.append(d.id)
        for dep_id in changed:
            self.events.publish("deployment", self.deployer.view(dep_id))

    async def sync(self) -> bool:
        async with self._lock:
            return await self._sync()

    async def _sync(self) -> bool:
        if not self.active():
            self.name_conflicts = {}
            self._set_status("disabled")
            self._conflict_insights()
            self.last = {"ok": True, "status": "disabled", "registered": 0, "removed": 0, "error": None,
                         "code": None, "at": _now()}
            self._report(_OFF)
            return True
        added = removed = 0
        try:
            have: dict[tuple[str, str], list[tuple[str, str, str, str | None, str | None, dict, dict]]] = {}
            foreign: dict[str, dict] = {}  # model name -> first entry under it that DGXMM did not create
            for m in await self.client.list_models():
                if not is_dgxmm_entry(m):
                    if isinstance(m.get("model_name"), str):
                        foreign.setdefault(m["model_name"], m)
                    continue
                key = (str(m["model_info"]["dgxmm_id"]), m["model_name"])
                lp = m.get("litellm_params") or {}
                have.setdefault(key, []).append((m["model_info"]["id"], lp.get("api_base", ""), lp.get("model", ""),
                                                m["model_info"].get("dgxmm_key_fp"),
                                                m["model_info"].get("dgxmm_params_fp"), lp, m["model_info"]))
            want = self.desired()
            held = {i for i, why in self.ondemand.items() if why}  # no on-demand key: leave their entries alone
            # Anything marked as ours that is not wanted (stopped deployment, old alias, a mode switch's old
            # api_base, or the served-name entry older DGXMM versions registered next to the alias) is deleted;
            # duplicates are collapsed. An entry whose key fingerprint is missing (registered before
            # fingerprints, or before the deployment had an engine key) or differs (key rotated), or whose
            # timeouts or health-check settings differ (ondemand_queue_timeout_s changed, an upgrade), is replaced. Deletes run after the adds, so a deployment whose entry is replaced (mode switch, rename, key
            # rotation, new timeouts) is never without one.
            stale: list[str] = []
            for key, entries in have.items():
                if int(key[0]) in held:
                    continue
                target = want.get(key)
                keep = None
                if target:
                    fp = key_fingerprint(target[2]) if target[2] != "none" else None
                    keep = next((e for e in entries if e[1] == target[0] and e[2] == f"openai/{target[1]}"
                                 and (fp is None or e[3] == fp) and _params_match(e[4], e[5], target[3], target[4], e[6])
                                 and not _stale_pricing(e[5], target[3])), None)
                for model_id, *_ in entries:
                    if keep is None or model_id != keep[0]:
                        stale.append(model_id)
                if target and keep is None:
                    have[key] = []
            # A name LiteLLM also serves from an entry DGXMM did not create (static config.yaml, another tool):
            # LiteLLM would load-balance between them, so DGXMM never adds a second entry, keeps an existing
            # registration as it is, and reports the conflict. Foreign entries are never changed or deleted.
            name_conflicts: dict[int, dict] = {}
            for key in want:
                if key[1] in foreign:
                    name_conflicts[int(key[0])] = {"model_name": key[1], "host": api_base_host(foreign[key[1]]),
                                                   "registered": bool(have.get(key))}
            for key, (api_base, served, api_key, params, extra_info) in want.items():
                if not have.get(key) and int(key[0]) not in name_conflicts:
                    await self.client.add(key[1], api_base, served, key[0], api_key=api_key, params=params,
                                          extra_info=extra_info)
                    added += 1
            for model_id in stale:
                await self.client.delete(model_id)
                removed += 1
        except (httpx.HTTPError, LiteLLMError, KeyError, ValueError, TypeError) as e:
            if isinstance(e, LiteLLMError):
                code, msg = e.code, e.message
            else:
                code, msg = "litellm_error", f"unexpected response from LiteLLM ({type(e).__name__})"
            log.warning("LiteLLM sync failed: %s", msg)
            self._set_status("pending")
            self.last = {"ok": False, "status": "pending", "registered": added, "removed": removed, "error": msg,
                         "code": code, "at": _now()}
            self._reported = _UNKNOWN  # the next good sync notifies
            return False
        self.name_conflicts = name_conflicts
        if name_conflicts:
            log.warning("LiteLLM: %d deployment(s) share their model name with an entry DGXMM did not create",
                        len(name_conflicts))
        self.registrations = {int(k[0]): k[1] for k in want
                              if int(k[0]) not in name_conflicts or name_conflicts[int(k[0])]["registered"]}
        for k, entries in have.items():  # held on-demand deployments keep what they had
            if int(k[0]) in held and entries:
                self.registrations.setdefault(int(k[0]), k[1])
        self._set_status("synced")
        self._conflict_insights()
        self.last = {"ok": True, "status": "synced", "registered": added, "removed": removed, "error": None,
                     "code": None, "at": _now()}
        self._report(dict(self.registrations))
        return True

    @staticmethod
    def _conflict_lead(model_name: str) -> str:
        return f"LiteLLM has another entry named {model_name} that DGXMM didn't create — see the LiteLLM page."

    def _conflict_message(self, c: dict) -> str:
        """Viewer-readable (deployment views, SSE): never the other entry's host; admins get that from
        ``conflict_host`` (the deployment's LiteLLM tab) and the LiteLLM page's model list."""
        tail = "" if c["registered"] else " DGXMM does not register this deployment until the conflict is gone."
        return (f"{self._conflict_lead(c['model_name'])} LiteLLM load-balances between them, so requests can fail "
                "intermittently. Remove the duplicate from LiteLLM's config, or give this deployment a different "
                f"model name.{tail}")

    def conflict_host(self, dep_id: int) -> str | None:
        """The api_base host of the entry a deployment's model name clashes with (admins only), as of the last sync."""
        c = self.name_conflicts.get(dep_id)
        return c["host"] if c else None

    def _conflict_insights(self) -> None:
        """After a successful (or disabled) sync: one deduplicated warning per deployment in ``name_conflicts``;
        every other deployment's is resolved (also one left over from before a restart). Best effort."""
        if self.insights is None:
            return
        from dgxmm.decider.insights import deployment_subject
        try:
            with self.db.session() as s:
                ids = list(s.scalars(select(Deployment.id)))
            for dep_id in ids:
                c = self.name_conflicts.get(dep_id)
                if c is None:
                    self.insights.resolve(conflict_key(dep_id))
                    continue
                # Viewer-visible (feature health): never the other entry's host, which only admins see.
                body = (f"{self._conflict_lead(c['model_name'])} It is a static entry in LiteLLM's config.yaml, or "
                        "one another tool added, and LiteLLM serves this deployment's model name from both. "
                        "LiteLLM load-balances requests between entries with the same name, "
                        "so when that other backend is down, part of the requests fail with \"Connection error\". "
                        "Fix: remove the duplicate from LiteLLM's config (or the tool that added it) and restart "
                        "LiteLLM, or give this deployment a different model name. DGXMM never changes entries it "
                        "did not create; this clears by itself once the names are unique.")
                if not c["registered"]:
                    body += " Until then this deployment is not registered in LiteLLM."
                self.insights.upsert(CONFLICT_INSIGHT_KIND, "health", deployment_subject(dep_id), "warning",
                                     f"LiteLLM model name {c['model_name']} is also used outside DGXMM"[:256],
                                     body[:4000], dedupe_key=conflict_key(dep_id), source="rules")
        except Exception:
            log.exception("LiteLLM: could not update the model-name conflict insights")

    def _report(self, reported) -> None:
        """After a successful sync: run the listeners if what is_registered reports (``OFF`` or the registrations)
        changed since the previous sync, including the first good sync after a failed one. A failing listener is
        logged and does not stop the others."""
        if reported == self._reported:
            return
        self._reported = reported
        for fn in list(self.listeners):
            try:
                fn()
            except Exception:
                log.exception("LiteLLM sync listener failed")

    def error_for(self, dep_id: int, state: str) -> dict | None:
        """``{code, message}`` when a deployment that should be registered (ready, or on demand and not failed) is
        not registered as it should be, as of the last sync: a model-name clash, a missing on-demand key, or the
        sync itself failing (messages are already scrubbed of keys). None otherwise; deployments that are not
        registered anyway don't have a LiteLLM problem."""
        if state == "failed" or (state != "ready" and dep_id not in self.ondemand):
            return None
        if dep_id in self.conflicts:
            return {"code": "model_name_conflict", "message": self.conflicts[dep_id]}
        if self.ondemand.get(dep_id):
            return {"code": ONDEMAND_NOT_CONFIGURED, "message": self.ondemand[dep_id]}
        if self.last["ok"] is False:
            return {"code": self.last["code"] or "litellm_error", "message": self.last["error"]}
        if dep_id in self.name_conflicts:
            return {"code": "litellm_name_conflict", "message": self._conflict_message(self.name_conflicts[dep_id])}
        return None

    def is_registered(self, dep_id: int, model_name: str) -> bool | None:
        """As of the last sync (no LiteLLM call); None (unknown) unless that sync succeeded."""
        if not self.last["ok"] or self.last["status"] != "synced":
            return None
        return self.registrations.get(dep_id) == model_name

    def trigger(self) -> None:
        self._wake.set()

    async def on_state(self, dep_id: int, frm: str, to: str) -> None:
        # ready: always-on entries come and go; failed / a fresh deployment: on-demand entries do
        if {"ready", "failed", "planned"} & {frm, to}:
            self.trigger()

    def on_removed(self, dep_id: int) -> None:
        self.trigger()  # a removed on-demand deployment was registered whatever its state

    async def run(self) -> None:
        failure_delay = 5.0
        while True:
            try:
                ok = await self.sync()
            except Exception as e:
                log.exception("LiteLLM sync unexpected error: %s", type(e).__name__)
                ok = False
            if ok:
                delay, failure_delay = 60.0, 5.0
            else:
                delay, failure_delay = failure_delay, min(failure_delay * 2, 600.0)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
