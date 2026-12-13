"""Basalt engine (github.com/jesdga95/basalt): a .basalt packed model served by `basalt serve`, with DFlash2 /
speculative decoding. The image (images.basalt, built locally from basalt's Dockerfile) bakes the entrypoint
`basalt serve --config /tmp/basalt_config.json --host 0.0.0.0`; DGXMM writes the config (the model, the engine
flags, the port) and the bearer key into it and starts the server.

A .basalt file is a single packed weights file, not an HF snapshot or a GGUF: it lives in a node's HF cache
(<hf_cache>/basalt/<name>.basalt) so the node's read-only HF mount reaches it, and is discovered by
dgxmm/inventory/basalt_scan.py (a local walk plus a probe of each remote node's HF cache)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dgxmm.config import IMAGE_REF, LOCAL_NODE_ID, Mount, Settings, unsafe_publish_reason
from dgxmm.engines.base import (SERVED_NAME_RE, REMOTE_NETWORK, ContainerSpec, EngineMetrics, LaunchContext, SpecError,
                                container_name, default_served_name, engine_image, managed_labels, openai_health)
from dgxmm.engines.vllm import metrics_from
from dgxmm.inventory.artifact import ModelArtifact
from dgxmm.memory.estimate import MemoryEstimate

# The container paths: /models holds the .basalt packs (the node's HF cache, read-only). The config and the API key
# are written into /tmp (which exists and is world-writable in the image, unlike /data): DGXMM delivers them with
# write_secret_file, whose put_archive fallback (for a remote node over Docker-over-SSH) needs an existing target
# directory, and /tmp is it. The entrypoint waits for both files before exec-ing the server.
MODELS_TARGET = "/models"
CONFIG_PATH = "/tmp/basalt_config.json"
KEY_PATH = "/tmp/basalt_api_key"

# basalt's Prometheus exposition (GET /metrics?format=prometheus), named basalt_* in the standard convention.
# The store reads: running, waiting, kv_usage, prompt_tokens/generation_tokens (-> tps), the ttft/itl/e2e
# histograms, and the prefix-hit / spec-accept rates.
BASALT_METRICS = {
    "gauges": {
        "running": ("basalt_requests_running",),
        "waiting": ("basalt_requests_waiting",),
        "decode_tps": ("basalt_decode_tokens_per_second",),
        "max_context": ("basalt_max_context_tokens",),
    },
    "counters": {
        "prompt_tokens": ("basalt_prompt_tokens",),
        "generation_tokens": ("basalt_generation_tokens",),
        "prefix_hits": ("basalt_prefix_cache_hit_tokens",),
        "prefix_queries": ("basalt_prefix_cache_query_tokens",),
        "spec_draft": ("basalt_draft_tokens",),
        "spec_accepted": ("basalt_draft_tokens_accepted",),
    },
    "histograms": {
        "ttft": ("basalt_time_to_first_token_seconds",),
        "itl": ("basalt_time_per_output_token_seconds",),
        "e2e": ("basalt_request_duration_seconds",),
    },
}

# Measured on a DGX Spark GB10 (dgx2): the NVFP4 Qwen4-35B-A3B pack loads 30.3 GiB onto the GPU; the engine adds
# its runtime, the expert arena and the KV pool on top. A fixed estimate (fixed_estimate): the pack is opaque, so
# there is no GGUF header or HF config to size from, and the numbers below are what was measured, not derived.
GB10_GIB = 1 << 30


class BasaltConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # the engine image; None = images.basalt. Must be on images.basalt_allowed (engines.base.engine_image).
    image: str | None = Field(None, max_length=400, pattern=IMAGE_REF)
    alias: str | None = Field(None, pattern=SERVED_NAME_RE)
    max_context: int = Field(8192, ge=512, le=1_048_576)
    max_running: int = Field(1, ge=1, le=64)
    kv: Literal["fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8"] = "int8"
    ple_io: Literal["direct", "ram"] | None = None
    spec: int | None = Field(None, ge=0, le=16)  # None: the pack's own drafter decides (6 DFlash2/DFly2, 8 MTP)
    drafter: str | None = Field(None, max_length=64)
    expert_profile: str | None = Field(None, max_length=128)
    # basalt's image-input mode: "dynamic" (the encoder borrows expert-cache slots on the main GPU while it reads an
    # image, no standing VRAM), "cpu" (no VRAM, slow) or "off"; None = don't pass --vision (basalt's default = off).
    # The pack must carry the vision tower (Qwen4-35B-A3B does).
    vision: Literal["off", "dynamic", "cpu"] | None = None
    extra_args: list[str] = []

    @field_validator("extra_args")
    @classmethod
    def _extra(cls, v: list[str]) -> list[str]:
        # No allowlisted free-form flags yet: the engine's knobs above cover the deployment surface. A future
        # BASALT_EXTRA_FLAGS allowlist (engines.argguard) plugs in here.
        if v:
            raise ValueError("basalt extra_args are not yet supported; use the typed fields (max_context, kv, spec, ...)")
        return v


class BasaltEngine:
    name = "basalt"
    supports_sleep = False
    config_model = BasaltConfig
    context_key = "max_context"
    seqs_key = "max_running"
    # the pack is opaque: the estimate is measured, not derived, so the calibration pass does not adjust it
    fixed_estimate = True

    def __init__(self, settings: Settings):
        self.settings = settings

    def validate_config(self, raw: dict[str, Any]) -> BasaltConfig:
        return BasaltConfig.model_validate(raw)

    def supports(self, artifact: ModelArtifact, image: str | None = None) -> bool:
        return artifact.source == "basalt" and artifact.kind == "llm"

    def draft_ref(self, cfg: BasaltConfig) -> str | None:
        return None  # DFlash2/MTP drafter is packed inside the .basalt file, not a separate artifact

    def served_name(self, cfg: BasaltConfig, model_ref: str) -> str:
        return cfg.alias or default_served_name(model_ref)

    def sleep_enabled(self, cfg: BasaltConfig) -> bool:
        return False

    def context_window(self, cfg: BasaltConfig) -> int | None:
        return cfg.max_context

    def estimate(self, artifact: ModelArtifact, cfg: BasaltConfig, draft, settings: Settings) -> MemoryEstimate:
        """A measured estimate for a packed model: the weights are whatever the pack holds (size_bytes), the KV pool
        scales with max_context x max_running, and the runtime is what basalt adds on a GB10. fixed_estimate: the
        calibration pass leaves it alone (there is nothing to derive it from)."""
        weights = artifact.size_bytes or artifact.weights_bytes
        # KV pool. Qwen4-35B-A3B is a HYBRID linear-attention MoE: only the full-attention layers (1 of every 4,
        # full_attention_interval=4) carry a growing per-token KV cache; the linear-attention layers hold a fixed-size
        # recurrent state that does not scale with context. So the per-token KV is small: per full-attention layer,
        # 2 KV heads x head_dim(256) x 2 (K and V) x 1 byte (int8) = 1024 B; with 10 full-attention layers that is
        # ~10 KiB/token, ~10 GiB at the 1M-token ceiling for one running request. (The dense-model guess of
        # 0.5 MiB/token is wrong here by ~50x and would reject a 1M-context deploy.) The engine's pool is elastic and
        # grows on demand; this is the reservation the fit gate checks, so size it to the real ceiling, not a guess.
        kv_per_token = 10 * 1024  # bytes: 10 full-attn layers x 1024 B/layer/token (int8), Qwen4-35B-A3B's shape
        kv = int(cfg.max_context * cfg.max_running * kv_per_token)
        runtime = int(2.0 * GB10_GIB)   # engine runtime + expert arena (measured ~2-3 GiB on top of the weights)
        margin = int(1.0 * GB10_GIB)
        return MemoryEstimate(weights=weights, draft_weights=0, kv_cache=kv, state=0, activations=int(1.0 * GB10_GIB),
                              runtime=runtime, margin=margin, confidence="measured",
                              notes=("packed .basalt: weights are the pack size; KV/runtime measured on a GB10",))

    def container_spec(self, artifact: ModelArtifact, cfg: BasaltConfig, draft, launch: LaunchContext,
                       settings: Settings) -> ContainerSpec:
        if draft is not None:
            raise SpecError("invalid_container_spec", "basalt drafters are packed in the model; no separate draft artifact")
        if launch.node == LOCAL_NODE_ID:
            mount, path = self._local_mount(artifact, settings)
            network, publish_bind = settings.docker_network, settings.publish_bind
        else:
            mount, path, publish_bind = self._remote_mount(artifact, settings, launch.node)
            network = REMOTE_NETWORK
        served = self.served_name(cfg, artifact.ref)
        # The config (paths + engine flags, no secret) and the bearer key are both written into the container after
        # it is created (DockerController.write_secret_file, docker exec stdin), so neither is ever in argv, the
        # environment or `docker inspect`. The entrypoint waits for both, then execs `basalt serve --config ...`
        # (basalt reads --api-key-file once at start).
        config = self._build_config(cfg, served, launch.port, path)
        secret_files: dict[str, bytes] = {CONFIG_PATH: json.dumps(config).encode()}
        if launch.api_key:
            secret_files[KEY_PATH] = launch.api_key.encode()
        return ContainerSpec(
            name=container_name(launch.name), image=engine_image(settings, self.name, cfg.image),
            command=[], environment={}, mounts=[mount],
            labels=managed_labels(launch.deployment_id, self.name), network=network, port=launch.port,
            publish_bind=publish_bind, ipc_host=True, entrypoint=self._entrypoint(bool(launch.api_key)),
            secret_files=secret_files, gpus=True)

    # -- helpers --

    def _local_mount(self, artifact: ModelArtifact, settings: Settings) -> tuple[Mount, str]:
        p = Path(artifact.local_path)
        hf_local = Path(settings.hf_cache.local)
        if hf_local in p.parents:
            return (Mount(host=settings.hf_cache.host, target="/root/.cache/huggingface", mode="ro"),
                    "/root/.cache/huggingface/" + str(p.relative_to(hf_local)))
        raise SpecError("not_on_node", f"{artifact.local_path} is not under the local HF cache")

    def _remote_mount(self, artifact: ModelArtifact, settings: Settings, node_id: str) -> tuple[Mount, str, str]:
        node = settings.node(node_id)
        if not node.hf_cache_host:
            raise SpecError("node_hf_cache_missing", f"node {node_id} has no hf_cache_host configured")
        bind = node.engine_address()
        if (why := unsafe_publish_reason(bind)) is not None:
            raise SpecError("unsafe_publish_bind", f"node {node_id}: publish address {bind!r} {why}")
        p = Path(artifact.local_path)
        hf_local = Path(settings.hf_cache.local)  # the local path is recorded in the node's cache namespace
        # The remote node's HF cache is mounted read-only at MODELS_TARGET; the pack sits under basalt/ there.
        mount = Mount(host=node.hf_cache_host, target=MODELS_TARGET, mode="ro")
        name = p.name
        return mount, f"{MODELS_TARGET}/basalt/{name}", bind

    def _build_config(self, cfg: BasaltConfig, served: str, port: int, model_path: str) -> dict:
        engine: dict[str, Any] = {"max-context": cfg.max_context, "kv": cfg.kv, "max_running": cfg.max_running}
        if cfg.ple_io:
            engine["ple-io"] = cfg.ple_io
        if cfg.spec is not None:
            engine["spec"] = cfg.spec
        if cfg.drafter:
            engine["drafter"] = cfg.drafter
        if cfg.expert_profile:
            engine["expert_profile"] = cfg.expert_profile
        if cfg.vision:
            engine["vision"] = cfg.vision
        return {
            "version": 2,
            "server": {"host": "0.0.0.0", "port": port, "health_loading": "503"},
            "engine": engine,
            "models": [{"model": model_path, "alias": served, "max_running": cfg.max_running}],
        }

    def _entrypoint(self, has_key: bool) -> list[str]:
        # Wait for the config (and, with a key, the key file) to be delivered after the container is created, then
        # exec the server. basalt reads --api-key-file once at start, so the wait must finish before it runs.
        waits = f"for i in $(seq 1 150); do [ -s {CONFIG_PATH} ] && break; sleep 0.2; done; "
        if has_key:
            waits += f"for i in $(seq 1 150); do [ -s {KEY_PATH} ] && break; sleep 0.2; done; "
        cmd = f"exec basalt serve --config {CONFIG_PATH} --host 0.0.0.0"
        if has_key:
            cmd += f" --api-key-file {KEY_PATH}"
        return ["/bin/sh", "-c", "set -e; " + waits + cmd]

    async def health(self, http: httpx.AsyncClient, base_url: str, served_name: str,
                     api_key: str | None = None, completion: bool = True) -> bool:
        # basalt's /health answers 200 only when loaded (health_loading=503 while loading), then a test completion.
        return await openai_health(http, base_url, served_name, api_key=api_key, completion=completion)

    def parse_metrics(self, text: str) -> EngineMetrics:
        return metrics_from(text, BASALT_METRICS)

    async def sleep(self, http, base_url, api_key: str | None = None) -> None:
        raise NotImplementedError("basalt has no sleep mode")

    async def wake(self, http, base_url, api_key: str | None = None) -> None:
        raise NotImplementedError("basalt has no sleep mode")

    def kv_patch_options(self, cfg: BasaltConfig) -> list[dict]:
        if cfg.kv == "fp16":
            return [{"kv": "int8"}]
        return []
