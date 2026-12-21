"""Each deployment's price (Deployment.pricing, USD per million tokens — OpenRouter's units) reaches LiteLLM as
model_info.input_cost_per_token / output_cost_per_token (per token = per million / 1e6), so LiteLLM computes a real
spend for these self-hosted models instead of 0. A changed or cleared price re-registers the entry once (adding
before removing); a steady price is never rewritten; no price set means no pricing fields (LiteLLM keeps billing 0)."""
import json

from dgxmm.litellm import pricing_info
from tests.fakes import FakeLiteLLM
from tests.test_litellm_ondemand import SMALL, key, make, mine, ready, writes  # noqa: F401  (key: fixture)


def test_pricing_info_converts_per_million_to_per_token():
    assert pricing_info({"pricing": {"input": 0.6, "output": 2.4}}) == {
        "input_cost_per_token": 0.6 / 1_000_000, "output_cost_per_token": 2.4 / 1_000_000}
    assert pricing_info({"pricing": {"output": 1.0}}) == {"output_cost_per_token": 1e-06}  # one side
    assert pricing_info({}) == {} and pricing_info({"pricing": None}) == {}  # nothing set
    assert pricing_info({"pricing": {"input": 0, "output": 0}}) == {}  # zero is "no price" (LiteLLM bills 0 anyway)


async def test_view_and_both_modes_register_the_price(stack, key):
    fake = FakeLiteLLM()
    sync = make(stack, fake)
    a = await ready(stack, "a", "on_demand", alias="chat")
    b = await ready(stack, "b", "always_on", alias="steady")
    stack.deployer.set_pricing(a["id"], {"input": 0.6, "output": 2.4})
    stack.deployer.set_pricing(b["id"], {"input": 0.1, "output": 0.3})
    assert stack.deployer.view(a["id"])["pricing"] == {"input": 0.6, "output": 2.4}
    assert await sync.sync()
    by_name = {m["model_name"]: m for m in mine(fake)}
    assert by_name["chat"]["model_info"]["input_cost_per_token"] == 0.6 / 1_000_000
    assert by_name["chat"]["model_info"]["output_cost_per_token"] == 2.4 / 1_000_000
    assert by_name["steady"]["model_info"]["input_cost_per_token"] == 0.1 / 1_000_000
    before = writes(fake)
    for _ in range(3):
        assert await sync.sync()
    assert writes(fake) == before  # a steady price is never rewritten


async def test_unpriced_deployment_has_no_pricing_fields(stack, key):
    fake = FakeLiteLLM()
    sync = make(stack, fake)
    await ready(stack, "a", "always_on", alias="chat")
    assert await sync.sync()
    [entry] = mine(fake)
    assert "input_cost_per_token" not in entry["model_info"]
    assert "output_cost_per_token" not in entry["model_info"]


async def test_changed_price_reregisters_once_adding_first(stack, key):
    fake = FakeLiteLLM()
    sync = make(stack, fake)
    a = await ready(stack, "a", "on_demand", alias="chat")
    b = await ready(stack, "b", "always_on", alias="steady")
    stack.deployer.set_pricing(a["id"], {"input": 0.6, "output": 2.4})
    stack.deployer.set_pricing(b["id"], {"input": 0.1, "output": 0.3})
    assert await sync.sync()
    # change both prices
    stack.deployer.set_pricing(a["id"], {"input": 1.0, "output": 3.0})
    stack.deployer.set_pricing(b["id"], {"input": 0.2, "output": 0.5})
    n = len(fake.calls)
    assert await sync.sync()
    adds_and_deletes = [p for _, p in fake.calls[n:] if p in ("/model/new", "/model/delete")]
    assert adds_and_deletes.index("/model/delete") > adds_and_deletes.index("/model/new")  # add before remove
    by_name = {m["model_name"]: m["model_info"] for m in mine(fake)}
    assert by_name["chat"]["input_cost_per_token"] == 1.0 / 1_000_000
    assert by_name["steady"]["output_cost_per_token"] == 0.5 / 1_000_000
    before = writes(fake)
    assert await sync.sync() and writes(fake) == before


async def test_cleared_price_reregisters_without_pricing(stack, key):
    fake = FakeLiteLLM()
    sync = make(stack, fake)
    a = await ready(stack, "a", "always_on", alias="chat")
    stack.deployer.set_pricing(a["id"], {"input": 0.6, "output": 2.4})
    assert await sync.sync()
    assert mine(fake)[0]["model_info"]["input_cost_per_token"] == 0.6 / 1_000_000
    stack.deployer.set_pricing(a["id"], None)  # clear
    n = len(fake.calls)
    assert await sync.sync()
    # the entry is replaced (price gone), not left with the old price
    assert any(p == "/model/new" for _, p in fake.calls[n:])
    assert "input_cost_per_token" not in mine(fake)[0]["model_info"]
    assert "output_cost_per_token" not in mine(fake)[0]["model_info"]


async def test_entry_registered_before_pricing_gets_one_replacement(stack, key):
    """An entry from an older DGXMM (no pricing) is replaced once when a price is set."""
    fake = FakeLiteLLM()
    sync = make(stack, fake)
    a = await ready(stack, "a", "always_on", alias="chat")
    assert await sync.sync()
    stack.deployer.set_pricing(a["id"], {"input": 0.6, "output": 2.4})
    assert await sync.sync()
    assert mine(fake)[0]["model_info"]["input_cost_per_token"] == 0.6 / 1_000_000
    before = writes(fake)
    assert await sync.sync() and writes(fake) == before


async def test_pricing_is_not_in_litellm_params(stack, key):
    """The price rides on model_info (which LiteLLM mirrors and registers), never on litellm_params, so the entry's
    routing params stay exactly what they were."""
    fake = FakeLiteLLM()
    sync = make(stack, fake)
    a = await ready(stack, "a", "always_on", alias="chat")
    stack.deployer.set_pricing(a["id"], {"input": 0.6, "output": 2.4})
    assert await sync.sync()
    [entry] = mine(fake)
    assert "input_cost_per_token" not in entry["litellm_params"]
    assert entry["litellm_params"]["model"] == "openai/qwen3-tiny"


async def test_set_pricing_validates_and_refuses_system(stack, key):
    from dgxmm.deployer.service import DeployError
    a = await ready(stack, "a", "always_on", alias="chat")
    for bad in ({"input": -1}, {"input": "x"}, {"nope": 1}):
        try:
            stack.deployer.set_pricing(a["id"], bad)
            raise AssertionError(f"should have rejected {bad}")
        except DeployError as e:
            assert e.code == "invalid_pricing"
    # strings are accepted (the API sends numbers, but be lenient at the deployer layer)
    assert stack.deployer.set_pricing(a["id"], {"input": "0.6", "output": "2.4"})["pricing"] == {
        "input": 0.6, "output": 2.4}
    # clearing
    assert stack.deployer.set_pricing(a["id"], None)["pricing"] is None


async def test_pricing_persists_on_the_row(stack, key):
    from dgxmm.db import Deployment
    a = await ready(stack, "a", "always_on", alias="chat")
    stack.deployer.set_pricing(a["id"], {"input": 0.6, "output": 2.4})
    with stack.db.session() as s:
        row = s.get(Deployment, a["id"])
        assert row.pricing == {"input": 0.6, "output": 2.4}
        assert json.loads(json.dumps(row.pricing)) == {"input": 0.6, "output": 2.4}  # JSON-round-trippable