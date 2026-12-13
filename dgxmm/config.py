"""Runtime settings: optional YAML file, then DGXMM_<FIELD> environment overrides."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
import ipaddress
import logging

from pydantic import BaseModel, Field, field_validator, model_validator

GIB = 1024**3
ONDEMAND_MIN_QUEUE_TIMEOUT_S = 300  # ondemand_queue_timeout_s below this is raised to it (Settings)


def validate_http_url(v: str, field: str = "URL") -> str:
    """An http(s) base URL with a host and no credentials, query or fragment; returned stripped, without a trailing
    slash. Raises ValueError (message names ``field``). Shared by config.yaml and the LiteLLM settings API."""
    v = v.strip()
    parts = urlsplit(v)
    if parts.scheme not in ("http", "https") or not parts.hostname or any(c.isspace() for c in v) \
            or parts.query or parts.fragment or parts.username or parts.password:
        raise ValueError(f"{field} must be an http:// or https:// URL without credentials, query or fragment")
    try:
        parts.port  # noqa: B018  (raises ValueError on an invalid port)
    except ValueError:
        raise ValueError(f"{field} has an invalid port") from None
    return v.rstrip("/")


def host_home() -> str:
    """Home directory of the host user DGXMM runs as.

    Inside the container this comes from DGXMM_HOST_HOME (set by docker-compose from .env);
    when running directly on the host it falls back to the current user's home.
    """
    return os.environ.get("DGXMM_HOST_HOME") or str(Path.home())


def _expand_host(path: str) -> str:
    """Expand a leading ``~`` against the *host* home (not the container's)."""
    if path == "~":
        return host_home()
    if path.startswith("~/"):
        return host_home().rstrip("/") + path[1:]
    return path


class PathMapping(BaseModel):
    host: str   # path on the DGX host (what engine containers mount)
    local: str  # the same directory as seen inside the dgxmm container

    @field_validator("host")
    @classmethod
    def _expand(cls, v: str) -> str:
        return _expand_host(v)


class Mount(BaseModel):
    host: str
    target: str
    mode: str = "rw"

    @field_validator("host")
    @classmethod
    def _expand(cls, v: str) -> str:
        return _expand_host(v)



LOCAL_NODE_ID = "local"
NODE_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,31}$"  # NodeConfig.id of a remote node ("local" is the local node)


def unsafe_publish_reason(addr: str | None) -> str | None:
    """Why ``addr`` may not be a remote engine's publish address (None = a concrete unicast IP). Engine ports are
    published on the node's cluster link only: never all interfaces, loopback or a group address."""
    try:
        ip = ipaddress.ip_address(str(addr))
    except ValueError:
        return "is not an IP address"
    if ip.is_unspecified:
        return "is the unspecified address (all interfaces)"
    if ip.is_loopback:
        return "is a loopback address"
    if ip.is_multicast:
        return "is a multicast address"
    if ip.version == 4 and str(ip) == "255.255.255.255":
        return "is the broadcast address"
    return None


class NcclConfig(BaseModel):
    """NCCL network configuration of a node in a vLLM cluster."""
    ib_hca: str
    socket_ifname: str


class NodeConfig(BaseModel):
    """Configuration for a compute node (local or remote)."""
    id: str
    label: str
    docker_url: str
    cluster_ip: str | None = None
    publish_bind: str | None = None
    hf_cache_host: str | None = None
    ssh_user: str | None = None
    known_hosts: str | None = None
    nccl: NcclConfig | None = None

    def engine_address(self) -> str | None:
        """The address a remote node's engines publish on and are reached at (one value for the published bind,
        base URLs and the views, so they never disagree): publish_bind (defaults to cluster_ip)."""
        return self.publish_bind or self.cluster_ip


def _default_hf_cache() -> PathMapping:
    return PathMapping(host="~/.cache/huggingface", local="/data/hf")


def _default_gguf_roots() -> list[PathMapping]:
    return [PathMapping(host="~/models", local="/data/gguf/0")]


def _default_vllm_cache_mounts() -> list[Mount]:
    return [
        Mount(host="~/.cache/vllm", target="/root/.cache/vllm"),
        Mount(host="~/.cache/flashinfer", target="/root/.cache/flashinfer"),
        Mount(host="~/.triton", target="/root/.triton"),
    ]


# An image reference as engine configs may name it (``image``): [registry[:port]/]repository[:tag][@sha256:digest].
IMAGE_REF = (r"^(?:[a-z0-9][a-z0-9.-]{0,252}(?::[0-9]{1,5})?/)?[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
             r"(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*){0,8}(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?"
             r"(?:@sha256:[0-9a-f]{64})?$")
# ... and one pinned by digest (the only kind an allowlist accepts)
PINNED_IMAGE = re.compile(IMAGE_REF[:-len(r"(?:@sha256:[0-9a-f]{64})?$")] + r"@sha256:[0-9a-f]{64}$")


class Images(BaseModel):
    vllm: str = "vllm/vllm-openai@sha256:22d3b1217fda569653f32f1e00a2a4e64119c1601c67ff94cc72d7ca5ef352c8"
    # llama.cpp build b11669 (server-cuda-b11669; multi-arch manifest list, arm64 + amd64). To update: see
    # config.example.yaml (images.llamacpp)
    llamacpp: str = "ghcr.io/ggml-org/llama.cpp@sha256:e4cfff28678327b0ae7eda129e700e56a0fa55aa23db2f016256ea155c15c2b5"
    # llama.cpp cluster deployments (ggml-rpc-server workers, llama-server head with --rpc): llama.cpp commit 61dbf49
    # built with GGML_RPC=ON (CUDA, sm_121) from deploy/llamacpp-rpc and loaded on every node (docker save | ssh
    # <node> docker load). A locally built image has no registry digest to pin, so this is its local tag; the
    # Dockerfile pins both bases by digest and the source by commit.
    llamacpp_rpc: str = "dgxmm-llamacpp-rpc:61dbf49-u1"
    probe: str = "busybox@sha256:a7dbc319b1438115a207e11930dc4bb3e643dcb3ec0bdd694bb36cd8fad289ec"
    # built locally from deploy/decider (never pulled). Bump the tag when the image's contract with the app changes
    # (2: non-root, read-only rootfs, key delivered as a file): an older image is then "missing" and gets rebuilt.
    decision: str = "dgxmm-decider:3"
    # basalt serve image, built locally from deploy/basalt (never pulled); a local tag has no registry digest, like
    # llamacpp_rpc. The image bakes the entrypoint `basalt serve --config /data/basalt_config.json --host 0.0.0.0`.
    basalt: str = "basalt:local"
    # Images a single-node deployment may run instead of `vllm` / `llamacpp`: its engine config's `image` must be
    # one of these (docs/security.md, "Engine images"). Choosing an image is choosing the code that runs with the
    # GPU and the HF cache, so the list is config.yaml's (the host owner's), never the API's, and every entry is
    # pinned by digest: a tag can be moved to other code after it was allowed. Empty (the default): every
    # deployment runs the default image.
    vllm_allowed: list[str] = []
    llamacpp_allowed: list[str] = []

    @field_validator("vllm_allowed", "llamacpp_allowed")
    @classmethod
    def _pinned(cls, v: list[str]) -> list[str]:
        for ref in v:
            if not PINNED_IMAGE.fullmatch(ref):
                raise ValueError(f"allowed engine image {ref!r} must be pinned by digest: "
                                 "<repository>[:<tag>]@sha256:<64 hex digits>")
        return list(dict.fromkeys(v))

    def allowed(self, engine: str) -> list[str]:
        """The images a deployment of ``engine`` may choose (none for an engine without an allowlist)."""
        return list(getattr(self, f"{engine}_allowed", None) or [])


OIDC_PATH = re.compile(r"^(/[A-Za-z0-9._~-]+)+$")
OIDC_CLAIM = re.compile(r"^[A-Za-z0-9_:/.-]{1,128}$")


class OidcRoleMapping(BaseModel):
    """Which values of an ID token claim (a list or a single string) map to DGXMM's roles. A user whose claim holds
    none of them is refused; one in both lists is an admin."""
    claim: str = Field("groups", pattern=OIDC_CLAIM.pattern)  # a dotted path reads a nested claim (realm_access.roles)
    admin: list[str] = []
    viewer: list[str] = []


class OidcSettings(BaseModel):
    """OpenID Connect sign-in (dgxmm/auth/oidc.py, docs/user-guide/single-sign-on.md). Off by default."""
    enabled: bool = False
    issuer: str = ""  # exact issuer URL; discovery at <issuer>/.well-known/openid-configuration
    client_id: str = ""
    # read at every code exchange (rotation needs no restart); a missing or empty file = a public client (PKCE only)
    client_secret_file: str = "/run/secrets/oidc_client_secret"
    redirect_path: str = "/api/auth/oidc/callback"  # under base_path: register <public_url><base_path><this>
    # external origin users reach DGXMM at (https://dgx.example.com). Empty: the request's scheme and Host header
    public_url: str = ""
    scopes: list[str] = ["openid", "email", "profile", "groups"]
    ca_bundle: str | None = None  # PEM file that replaces the system CA store for calls to the IdP
    button_label: str = Field("Sign in with SSO", min_length=1, max_length=64)
    role_mapping: OidcRoleMapping = Field(default_factory=OidcRoleMapping)
    auto_provision: bool = True  # create the DGXMM user at the first sign-in (else only users that exist may sign in)
    auto_redirect: bool = False  # the login page goes straight to the IdP (?local=1 shows the password form)
    local_login: bool = True     # password sign-in stays available (break-glass); only off when OIDC is on
    timeout_s: float = Field(10.0, gt=0, le=60)
    # an SSO session ends this long after its sign-in, however active (the role is re-read at every sign-in)
    reauth_after_s: int = Field(12 * 3600, ge=300)

    @field_validator("issuer", "public_url")
    @classmethod
    def _strip(cls, v: str) -> str:
        return (v or "").strip()

    @model_validator(mode="after")
    def _check(self) -> "OidcSettings":
        if not self.enabled:
            return self
        parts = urlsplit(self.issuer)
        if parts.scheme != "https" or not parts.hostname or parts.query or parts.fragment or parts.username:
            raise ValueError("auth.oidc.issuer must be an https:// URL without credentials, query or fragment")
        if not self.client_id.strip():
            raise ValueError("auth.oidc.client_id is required")
        if self.public_url:
            self.public_url = validate_http_url(self.public_url, "auth.oidc.public_url")
            if urlsplit(self.public_url).path not in ("", "/"):
                raise ValueError("auth.oidc.public_url is an origin (scheme and host), without a path")
        if not OIDC_PATH.fullmatch(self.redirect_path) or "/../" in self.redirect_path + "/":
            raise ValueError("auth.oidc.redirect_path must be an absolute path such as /api/auth/oidc/callback")
        if "openid" not in self.scopes:
            raise ValueError("auth.oidc.scopes must include openid")
        if any(not re.fullmatch(r"[\x21\x23-\x5b\x5d-\x7e]+", s) for s in self.scopes):
            raise ValueError("auth.oidc.scopes: invalid scope")
        if not (self.role_mapping.admin or self.role_mapping.viewer):
            raise ValueError("auth.oidc.role_mapping needs at least one admin or viewer value (everyone else is "
                             "refused)")
        return self


class AuthSettings(BaseModel):
    oidc: OidcSettings = Field(default_factory=OidcSettings)

    @property
    def local_login(self) -> bool:
        """Password sign-in is on unless OIDC is on and configured to turn it off (never a lock-out)."""
        return self.oidc.local_login or not self.oidc.enabled


class Settings(BaseModel):
    base_path: str = "/dgxmm"
    # data_dir also holds data/litellm-db, the bundled LiteLLM's live Postgres (owned by Postgres, not
    # DGXMM). DGXMM must never walk, size, clean up or delete anything under it.
    data_dir: str = "/app/data"
    static_dir: str = "/app/static"
    host_proc: str = "/host/proc"
    host_cgroup: str = "/host/sys/fs/cgroup"
    host_passwd: str = "/host/etc/passwd"  # read-only mount; uid → user name in the processes view
    hf_cache: PathMapping = Field(default_factory=_default_hf_cache)
    gguf_roots: list[PathMapping] = Field(default_factory=_default_gguf_roots)
    vllm_cache_mounts: list[Mount] = Field(default_factory=_default_vllm_cache_mounts)
    images: Images = Images()
    docker_network: str = "dgxmm"  # must match DGXMM_NETWORK in .env
    engine_base_host: str | None = None  # None → reach engines by container name
    port_range: tuple[int, int] = (8100, 8199)
    # torch.distributed master ports of cluster deployments (vLLM --master-port), allocated per head node
    cluster_port_range: tuple[int, int] = (29500, 29599)
    publish_bind: str = "127.0.0.1"
    safety_margin_gib: float = 8.0
    os_reserve_gib: float = 4.0
    startup_timeout_s: int = 900
    # Engines starting/loading at the same time (vLLM's start-up memory profile breaks when another engine allocates
    # or frees memory meanwhile). Others wait in state "queued". 0 = no limit.
    max_concurrent_startups: int = Field(1, ge=0)
    startup_queue_timeout_s: float = Field(1800.0, gt=0)  # a queued deployment fails after waiting this long
    wake_queue_timeout_s: float = Field(300.0, gt=0)  # a wake-up gives up after waiting this long for a start-up
    wake_sync_wait_s: float = Field(50.0, ge=0)  # the wake request waits this long, then the wake-up continues async
    monitor_poll_s: float = 3.0
    # On-demand deployments (dgxmm/ondemand): stopped after this long without a request (per-deployment override
    # deployments.idle_timeout_s), and a request waiting for memory gives up after ondemand_queue_timeout_s (503).
    ondemand_idle_timeout_s: int = Field(300, ge=60, le=86400)
    # The queue limit counts from the request's arrival, so it includes the model's start-up (about 2 minutes for a
    # small model): below ONDEMAND_MIN_QUEUE_TIMEOUT_S it is raised to it, with a warning (older configs allowed 60).
    ondemand_queue_timeout_s: int = Field(900, le=3600)
    # At most this many requests wait for on-demand models at a time (queued for memory or waiting for a start), all
    # deployments together; each holds its body (up to 16 MiB) in DGXMM's memory. Beyond it: 503 ondemand_queue_full.
    ondemand_max_queued: int = Field(64, ge=1, le=10000)
    # Bearer key LiteLLM sends to the on-demand gateway (generated by ./install.sh, mode 600; compose secret)
    ondemand_key_file: str = "/run/secrets/dgxmm_ondemand_key"
    # who may call the on-demand gateway: "auto" = the subnets of the docker networks DGXMM's container is attached
    # to (minus each network's gateway address and the decider's network), or a comma-separated list of CIDRs
    ondemand_allowed_cidrs: str = "auto"
    # how LiteLLM reaches DGXMM's on-demand gateway: directly on the Docker network (the gateway refuses requests
    # that come through nginx or another proxy), including the root path DGXMM is served under. Empty = the
    # container on DGXMM's network, "http://dgxmm:8090" + base_path
    dgxmm_internal_url: str = ""
    auto_protect: bool = False
    budget_interval_s: float = 2.0
    scrape_interval_s: float = 5.0
    inventory_interval_s: float = 300.0
    litellm_url: str = "http://litellm-proxy:4000"
    litellm_key_file: str = "/run/secrets/litellm_master_key"
    # Base URL clients use to reach LiteLLM (UI shows <url>/v1). Default for the litellm.public_url runtime
    # setting; a value saved on the LiteLLM page wins. install.sh --with-litellm seeds it on fresh configs.
    litellm_public_url: str = ""
    hf_token_file: str = "/run/secrets/hf_token"
    # Bearer key of the decision model (generated, mode 600, on first use). None -> <data_dir>/secrets/decider_api_key
    # (data/ is the only directory the app can write; compose secrets are read-only and must pre-exist).
    decider_key_file: str | None = None
    decider_build_dir: str | None = None  # docker build context of the decider image; None -> deploy/decider
    # Per-install id (DGXMM_INSTALL_ID from .env, generated by ./install.sh): label dgxmm.install on the containers
    # DGXMM creates and the images it builds, so uninstall --purge removes only this install's.
    install_id: str | None = None
    # IANA time zone of the box (e.g. Europe/Berlin) for wall-clock schedules (daily/weekly insight jobs, sleep/wake
    # schedules). DGXMM_TZ in .env, detected from the host by ./install.sh. None -> $TZ, /etc/localtime, else UTC.
    tz: str | None = Field(None, pattern=r"^[A-Za-z0-9_+-]{1,64}(/[A-Za-z0-9_+-]{1,64}){0,3}$")
    # Docker network of the decider: an *internal* network (no published port, no outbound traffic) that only DGXMM
    # joins (it attaches its own container). Empty -> docker_network (shared with every container on it; the bearer
    # key is then the only protection). See docs/security.md.
    decider_network: str = Field("dgxmm-decider", pattern=r"^$|^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
    # uid:gid the decider runs as (the image's unprivileged user); never root
    decider_user: str = Field("10001:10001", pattern=r"^[1-9][0-9]{0,9}:[1-9][0-9]{0,9}$")
    # cgroup limits of the decider container. GPU memory (cudaMalloc on unified memory) is NOT charged to the
    # container's memory cgroup on GB10: this limit caps the host-side memory (process + page cache of the weights
    # it reads + tmpfs). Measured cgroup peaks 9.3-12.7 GiB (hardened; the page cache varies), steady state ~3 GiB
    # (2.1 GiB anon). The decider's 13 GiB budget reservation is checked against the MemAvailable drop instead:
    # 12.45 GiB measured with the hardened container (GPU + host, including 0.23 GiB used in /tmp).
    decider_memory_limit_gib: float = Field(16.0, ge=2.0)
    decider_pids_limit: int = Field(512, ge=64)  # threads count as pids (measured peaks 82-98)
    # tmpfs /tmp (CUDA JIT + Triton caches; 234 MiB used after warm-up and questions). Capped so that the worst case
    # (12.45 - 0.23 + 0.75 GiB) stays inside the 13 GiB reservation; counts against the memory limit too.
    decider_tmp_gib: float = Field(0.75, gt=0)
    # Back-pressure towards the decider (d3_server runs one request at a time): requests at the server at once, and
    # how long a caller may wait for a slot before its question is answered by rules instead (docs/decider-evaluation.md)
    decider_max_in_flight: int = Field(2, ge=1, le=16)
    decider_queue_timeout_s: float = Field(1.0, ge=0)  # interactive callers; background ones up to half their deadline
    # Decider supervision (dgxmm/decider/supervisor.py): probes, auto-restart after a crash/hang with backoff
    decider_probe_interval_s: float = Field(30.0, gt=0)
    decider_probe_timeout_s: float = Field(10.0, gt=0)
    decider_hang_probes: int = Field(3, ge=1)  # failed probes in a row (container running) = hung -> restart
    decider_restart_backoff_s: float = Field(30.0, gt=0)  # first retry delay; doubles per restart
    decider_restart_backoff_max_s: float = Field(900.0, gt=0)
    decider_max_restarts_per_hour: int = Field(5, ge=1)  # then give up until the decider is enabled again
    decider_stable_s: float = Field(600.0, gt=0)  # healthy this long after a restart -> backoff resets
    # measured memory above the reservation by more than this (2 samples in a row): the watchdog stops the decider
    decider_overuse_margin_gib: float = Field(2.0, ge=0)
    # retention of the decision log (dgxmm/decider/retention.py): rows older than this many days, and beyond the
    # newest decider_max_rows, are deleted once a minute
    decider_retention_days: int = Field(30, ge=1)
    decider_max_rows: int = Field(50_000, ge=1000)
    # rows with feedback (what threshold tuning learns from) are never removed by the row cap, only after this
    decider_feedback_retention_days: int = Field(180, ge=1)
    helper_image: str | None = None  # image for root delete helpers; None → this container's image, else dgxmm:latest
    helper_timeout_s: float = 120.0
    session_ttl_s: int = 12 * 3600
    auth: AuthSettings = Field(default_factory=AuthSettings)  # auth.oidc: single sign-on (OidcSettings)
    secure_cookies: str = "auto"  # auto | always | never
    trusted_proxies: str = "127.0.0.1,::1"  # IPs/CIDRs that may set X-Forwarded-For
    nodes: list[NodeConfig] = []
    remote_probe_interval_s: float = Field(5.0, gt=0)
    # Sleep mode for single-node vLLM deployments on a remote node. Off: such a deployment never gets
    # --enable-sleep-mode nor VLLM_SERVER_DEV_MODE, whose dev routes (/sleep, /collective_rpc, /update_weights...)
    # vLLM serves without the engine key; a remote engine publishes on the cluster IP, which every container of the
    # DGXMM host can reach (local engines publish on 127.0.0.1). Clusters never get sleep mode.
    remote_dev_endpoints: bool = False
    # What "sleep" does to a single-node vLLM deployment. "stop" (default): it stops the deployment, like a cluster's
    # sleep (the view's sleep_label "sleep (stops the model)"), and a wake starts it again; the engine never gets
    # --enable-sleep-mode nor VLLM_SERVER_DEV_MODE. On unified memory (every DGX Spark / GB10) vLLM's level-1 sleep
    # backs the weights up into the same RAM, so it frees nothing and vLLM refuses it ("Memory usage increased after
    # sleeping"). "level1": vLLM's own sleep (KV cache freed, weights offloaded to CPU RAM), for hosts with separate
    # GPU memory. A stored enable_sleep_mode is kept either way: it only takes effect with "level1".
    vllm_sleep: Literal["stop", "level1"] = "stop"
    # Health probe of ready deployments (dgxmm/deployer/health.py): engine.health() without its test completion (the
    # engine's /health, 5 s timeout) every engine_health_interval_s (0 = off); after engine_health_failures failed
    # probes in a row (about failures x interval) the deployment is failed and its containers removed. One slow or
    # failed probe alone never fails a deployment.
    engine_health_interval_s: float = Field(30.0, ge=0)
    engine_health_failures: int = Field(3, ge=1)
    # SSH key for Docker-over-SSH on remote nodes (mode 600). None -> <data_dir>/secrets/node_ssh_key.
    node_ssh_key_file: str | None = None

    @field_validator("litellm_public_url")
    @classmethod
    def _validate_public_url(cls, v: str) -> str:
        v = (v or "").strip()
        return validate_http_url(v, "litellm_public_url") if v else ""

    @field_validator("dgxmm_internal_url")
    @classmethod
    def _validate_internal_url(cls, v: str) -> str:
        v = (v or "").strip()
        return validate_http_url(v, "dgxmm_internal_url") if v else ""

    @field_validator("ondemand_queue_timeout_s")
    @classmethod
    def _clamp_queue_timeout(cls, v: int) -> int:
        if v < ONDEMAND_MIN_QUEUE_TIMEOUT_S:
            logging.warning("ondemand_queue_timeout_s=%s is below the minimum of %s s (the limit includes the model's "
                            "start-up); using %s", v, ONDEMAND_MIN_QUEUE_TIMEOUT_S, ONDEMAND_MIN_QUEUE_TIMEOUT_S)
            return ONDEMAND_MIN_QUEUE_TIMEOUT_S
        return v

    @field_validator("ondemand_allowed_cidrs", mode="before")
    @classmethod
    def _validate_ondemand_cidrs(cls, v: str | list[str]) -> str:
        if isinstance(v, list):
            v = ",".join(v)
        v = (v or "").strip()
        if not v or v == "auto":
            return "auto"
        parts = [p.strip() for p in v.split(",") if p.strip()]
        for part in parts:
            try:
                ipaddress.ip_network(part, strict=False)
            except ValueError:
                raise ValueError(f"Invalid CIDR in ondemand_allowed_cidrs: {part}")
        return ",".join(parts)

    @field_validator("trusted_proxies", mode="before")
    @classmethod
    def _validate_trusted_proxies(cls, v: str | list[str]) -> str:
        if isinstance(v, list):
            v = ",".join(v)
        v = v.strip()
        if v == "*":
            logging.warning("trusted_proxies='*' trusts X-Forwarded-For from any client (security risk)")
            return v
        if not v:
            return "127.0.0.1,::1"
        parts = [p.strip() for p in v.split(",") if p.strip()]
        for part in parts:
            if "/" in part:
                try:
                    ipaddress.ip_network(part, strict=False)
                except ValueError:
                    raise ValueError(f"Invalid IP/CIDR in trusted_proxies: {part}")
            else:
                try:
                    ipaddress.ip_address(part)
                except ValueError:
                    raise ValueError(f"Invalid IP/CIDR in trusted_proxies: {part}")
        return ",".join(parts)
    min_free_disk_gib: float = 50.0
    vllm_runtime_fixed_gib: float = 3.0
    vllm_cuda_graph_gib: float = 1.5
    llamacpp_runtime_fixed_gib: float = 0.5
    llmfit_bin: str = "llmfit"

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        lo, hi = self.port_range
        if not (1024 <= lo <= hi <= 65535):
            raise ValueError("port_range must be ascending and within 1024-65535")
        clo, chi = self.cluster_port_range
        if not (1024 <= clo <= chi <= 65535):
            raise ValueError("cluster_port_range must be ascending and within 1024-65535")
        if self.safety_margin_gib < 0 or self.os_reserve_gib < 0:
            raise ValueError("safety_margin_gib and os_reserve_gib must be >= 0")
        if self.secure_cookies not in ("auto", "always", "never"):
            raise ValueError("secure_cookies must be auto, always or never")
        if not self.dgxmm_internal_url:
            self.dgxmm_internal_url = "http://dgxmm:8090" + self.base_path.rstrip("/")
        
        # Validate nodes configuration
        if self.nodes:
            local_nodes = [n for n in self.nodes if n.docker_url.startswith("unix://")]
            remote_nodes = [n for n in self.nodes if n.docker_url.startswith("ssh://")]
            
            if len(local_nodes) != 1:
                raise ValueError("nodes must contain exactly one local node (docker_url starting with unix://)")
            
            if local_nodes[0].id != LOCAL_NODE_ID:
                raise ValueError(f"local node must have id '{LOCAL_NODE_ID}'")
            
            # Check for duplicate IDs
            ids = [n.id for n in self.nodes]
            if len(ids) != len(set(ids)):
                raise ValueError("node IDs must be unique")
            
            # Validate remote nodes
            for node in remote_nodes:
                if not re.fullmatch(NODE_ID_PATTERN, node.id):
                    raise ValueError(f"remote node id {node.id!r} is not a valid node id: 1-32 lowercase letters, "
                                     "digits and '-', starting with a letter or digit (e.g. dgx-2)")
                if not node.cluster_ip:
                    raise ValueError(f"remote node {node.id} requires cluster_ip")
                if not node.known_hosts:
                    raise ValueError(f"remote node {node.id} requires known_hosts")
                # Default publish_bind to cluster_ip for remote nodes
                if not node.publish_bind:
                    node.publish_bind = node.cluster_ip
                if (why := unsafe_publish_reason(node.publish_bind)) is not None:
                    raise ValueError(f"remote node {node.id}: publish_bind {node.publish_bind!r} {why}; it must be "
                                     "the node's cluster IP (a concrete unicast address)")
                # the generated ssh config has one Host block per cluster_ip: docker-py connects to the docker_url
                # host, so any other name would miss that block (no pinned key, no identity)
                url_host = node.docker_url[len("ssh://"):].rsplit("@", 1)[-1].split("/", 1)[0]
                if url_host != node.cluster_ip:
                    raise ValueError(f"remote node {node.id}: docker_url host {url_host!r} must be its cluster_ip "
                                     f"{node.cluster_ip!r} (ssh://<user>@<cluster_ip>)")
            
            # Default local node's hf_cache_host to hf_cache.host
            if not local_nodes[0].hf_cache_host:
                local_nodes[0].hf_cache_host = self.hf_cache.host
        
        return self

    @property
    def margin_bytes(self) -> int:
        return int(self.safety_margin_gib * GIB)

    @property
    def os_reserve_bytes(self) -> int:
        return int(self.os_reserve_gib * GIB)

    @property
    def decider_key_path(self) -> Path:
        return Path(self.decider_key_file) if self.decider_key_file else Path(self.data_dir) / "secrets" / "decider_api_key"


    @property
    def node_ssh_key_path(self) -> Path:
        """SSH key for Docker-over-SSH on remote nodes."""
        return Path(self.node_ssh_key_file) if self.node_ssh_key_file else Path(self.data_dir) / "secrets" / "node_ssh_key"
    @property
    def admin_socket_path(self) -> Path:
        """Unix socket of the admin listener (CLI tokens are accepted only there)."""
        return Path(self.data_dir) / "run" / "admin.sock"

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "dgxmm.sqlite3"

    @staticmethod
    def read_secret(path: str) -> str | None:
        p = Path(path)
        if not p.is_file():
            return None
        value = p.read_text().strip()
        return value or None

    def all_nodes(self) -> list[NodeConfig]:
        """Return all nodes, or a single implicit local node if none are configured."""
        if not self.nodes:
            return [NodeConfig(
                id=LOCAL_NODE_ID,
                label=LOCAL_NODE_ID,
                docker_url="unix:///var/run/docker.sock",
                hf_cache_host=self.hf_cache.host
            )]
        return self.nodes
    
    def node(self, node_id: str) -> NodeConfig:
        """Get a node by ID. Raises KeyError if not found."""
        for n in self.all_nodes():
            if n.id == node_id:
                return n
        raise KeyError(f"node {node_id} not found")



def load_ondemand_key(settings: Settings) -> str:
    """The on-demand gateway's bearer key (``ondemand_key_file``). Fails closed: a missing or empty file raises
    RuntimeError, so no caller ever compares against, or registers, an empty key."""
    key = settings.read_secret(settings.ondemand_key_file)
    if not key:
        raise RuntimeError(f"no on-demand gateway key in {settings.ondemand_key_file} (run ./install.sh)")
    return key


def load_settings(path: str | None = None) -> Settings:
    path = path or os.environ.get("DGXMM_CONFIG", "config.yaml")
    data: dict = {}
    p = Path(path)
    if p.exists():
        data = yaml.safe_load(p.read_text()) or {}
    for name in Settings.model_fields:
        raw = os.environ.get(f"DGXMM_{name.upper()}")
        if raw is not None and raw.strip():  # treat empty as unset
            data[name] = yaml.safe_load(raw)
    return Settings(**data)
