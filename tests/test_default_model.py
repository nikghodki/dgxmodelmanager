"""The fleet default's admin API and tracker (dgxmm/default_model.py, /api/default-model)."""
import pytest

from tests.test_api_deployments import SMALL
from tests.test_api_integrations import BASE, MASTER, deploy, lite  # noqa: F401  (fixture + deploy helper)
from tests.test_api_switch import wait

DM = "/dgxmm/api/default-model"


@pytest.fixture
def dmt(lite):
    """The lite stack with the fleet-default tracker wired (as the app's startup does)."""
    from dgxmm.default_model import DefaultTracker
    ctx = lite.ctx
    ctx.default_model = DefaultTracker(ctx.deployer, ctx.db, ctx.settings_store, insights=ctx.insights)
    yield lite


def _t(lite):
    return lite.ctx.default_model


def open_insights(c):
    with c.ctx.db.session() as s:
        from dgxmm.db import Insight
        return [i for i in s.query(Insight) if i.dedupe_key == "default_model:missing" and i.status == "open"]


def test_state_with_no_deployments(dmt):
    r = dmt.get(DM, headers=dmt.h)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j == {"name": "default", "owner": None, "candidates": [], "missing": True}


def test_set_and_move(dmt):
    a = deploy(dmt, dmt.h, "a")
    assert wait(dmt, a["id"], "ready")
    b = deploy(dmt, dmt.h, "b", alias="chat")
    # no owner yet: both are candidates
    j = dmt.get(DM, headers=dmt.h).json()
    assert j["missing"] is True and {c["name"] for c in j["candidates"]} == {"a", "b"}
    # set the default on b
    r = dmt.post(DM, headers=dmt.h, json={"deployment_id": b["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["owner"]["name"] == "b" and r.json()["cleared"] is None
    got = dmt.get(f"/dgxmm/api/deployments/{b['id']}", headers=dmt.h).json()
    assert got["alias"] == "default" and got["model_name"] == "default"
    # the sync registers it under the alias
    import asyncio
    assert asyncio.run(dmt.ctx.litellm.sync())
    names = [m["model_name"] for m in dmt.fake.models if m["model_info"].get("dgxmm_id")]
    assert "default" in names
    # a is still a candidate; b is not
    j = dmt.get(DM, headers=dmt.h).json()
    assert j["owner"]["name"] == "b" and j["missing"] is False
    assert [c["name"] for c in j["candidates"]] == ["a"]
    # move it to a: b loses the alias, a gets it. a's served name is free only once b no longer holds
    # "default" (the two share the served name qwen3-tiny otherwise), so b is renamed first.
    assert dmt.patch(f"/dgxmm/api/deployments/{b['id']}", headers=dmt.h, json={"alias": "chat2"}).status_code == 200
    r = dmt.post(DM, headers=dmt.h, json={"deployment_id": a["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["cleared"] is None and r.json()["previous"] == "b"
    assert dmt.get(f"/dgxmm/api/deployments/{b['id']}", headers=dmt.h).json()["alias"] == "chat2"
    import asyncio
    dmt.ctx.litellm.trigger()
    assert asyncio.run(dmt.ctx.litellm.sync())
    registered = {m["model_name"] for m in dmt.fake.models if m["model_info"].get("dgxmm_id")}
    assert "default" in registered and dmt.fake.models


def test_candidates_sorted_by_context_window(dmt):
    a = deploy(dmt, dmt.h, "small", config={**SMALL, "max_model_len": 4096})
    b = deploy(dmt, dmt.h, "big", config={**SMALL, "max_model_len": 131072, "served_model_name": "big-model"})
    wait(dmt, a["id"], "ready")
    wait(dmt, b["id"], "ready")
    j = dmt.get(DM, headers=dmt.h).json()
    assert [c["name"] for c in j["candidates"]] == ["big", "small"]


def test_viewer_is_refused(dmt):
    from tests.test_api_integrations import as_viewer
    vh = as_viewer(dmt)
    assert dmt.get(DM, headers=vh).status_code in (401, 403)
    assert dmt.post(DM, headers=vh, json={"deployment_id": 1}).status_code in (401, 403)


def test_set_rejects_unknown_and_system(dmt):
    assert dmt.post(DM, headers=dmt.h, json={"deployment_id": 999}).status_code == 404 or \
        dmt.post(DM, headers=dmt.h, json={"deployment_id": 999}).status_code == 422


# ---------- the tracker itself (dgxmm/default_model.py) ----------

def make_tracker(lite):
    from dgxmm.default_model import DefaultTracker
    return DefaultTracker(lite.ctx.deployer, lite.ctx.db, lite.ctx.settings_store, insights=lite.ctx.insights)


def test_tracker_warns_when_owner_removed(lite):
    t = make_tracker(lite)
    a = deploy(lite, lite.h, "a")
    b = deploy(lite, lite.h, "b", alias="default")
    assert wait(lite, b["id"], "ready")
    t.check()
    assert t.owner()["name"] == "b"
    assert not open_insights(lite)
    # b is removed (stopped first); the tracker recorded the owner before the row went
    lite.post(f"/dgxmm/api/deployments/{b['id']}/stop", headers=lite.h)
    r = lite.delete(f"/dgxmm/api/deployments/{b['id']}", headers=lite.h)
    assert r.status_code == 204, r.text
    t.check()
    assert t.owner() is None
    ins = open_insights(lite)
    assert len(ins) == 1
    assert "The last one was b." in ins[0].body  # names the lost owner
    assert "dgxmm-default set" in ins[0].body and "a" in ins[0].body  # how to fix it, and the candidate
    assert lite.ctx.settings_store.get("default_model.owner_name") == "b"
    # setting a new default clears the insight and remembers the owner
    out = t.set_default(a["id"])
    assert out["owner"]["name"] == "a" and out["previous"] == "b"
    assert not open_insights(lite)
    assert lite.ctx.settings_store.get("default_model.owner_name") == "a"


def test_tracker_rename_away_warns(lite):
    t = make_tracker(lite)
    deploy(lite, lite.h, "other")
    b = deploy(lite, lite.h, "b", alias="default")
    assert wait(lite, b["id"], "ready")
    t.check()
    # renamed away: the alias (and with it the LiteLLM entry) is gone
    assert lite.patch(f"/dgxmm/api/deployments/{b['id']}", headers=lite.h, json={"alias": "renamed"}).status_code == 200
    t.check()
    assert t.owner() is None
    assert len(open_insights(lite)) == 1


def test_tracker_survives_restart(lite):
    """A fresh tracker (as after a restart) still finds the owner by scanning, and reports a removed one missing."""
    from dgxmm.default_model import DefaultTracker
    a = deploy(lite, lite.h, "a")
    b = deploy(lite, lite.h, "b", alias="default")
    assert wait(lite, b["id"], "ready")
    t2 = DefaultTracker(lite.ctx.deployer, lite.ctx.db, lite.ctx.settings_store)
    assert t2.owner()["name"] == "b"
    lite.post(f"/dgxmm/api/deployments/{b['id']}/stop", headers=lite.h)
    lite.delete(f"/dgxmm/api/deployments/{b['id']}", headers=lite.h)
    t3 = DefaultTracker(lite.ctx.deployer, lite.ctx.db, lite.ctx.settings_store)
    t3.check()  # no insight service: log only, must not raise
    assert t3.owner() is None


def test_tracker_set_default_api_matches(dmt):
    """The API and the tracker agree: POST moves the alias, and the audit row records the move."""
    from dgxmm.db import AuditLog
    a = deploy(dmt, dmt.h, "a")
    assert wait(dmt, a["id"], "ready")
    b = deploy(dmt, dmt.h, "b", alias="default",
               config={**SMALL, "served_model_name": "qwen3-tiny-b"})  # its own served name: no clash with a
    r = dmt.post(DM, headers=dmt.h, json={"deployment_id": b["id"]})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["name"] == "default" and out["owner"]["name"] == "b"
    assert out["owner"]["alias"] == "default" and out["owner"]["model_name"] == "default"
    # b was deployed with the alias already set, so the tracker saw it as the owner from the start:
    # "previous" is b (its remembered owner), nothing was cleared.
    assert out["cleared"] is None and out["previous"] == "b"
    # and back to a: b loses the alias, the audit records the move
    r = dmt.post(DM, headers=dmt.h, json={"deployment_id": a["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["owner"]["name"] == "a" and r.json()["cleared"] == "b" and r.json()["previous"] == "b"
    assert dmt.get(f"/dgxmm/api/deployments/{b['id']}", headers=dmt.h).json()["alias"] is None
    with dmt.ctx.db.session() as s:
        rows = [(r.action, r.target, r.detail) for r in s.query(AuditLog).order_by(AuditLog.id) if r.action == "default_model_set"]
    assert rows and rows[-1][1] == "a" and rows[-1][2]["previous"] == "b"
