"""The only module that talks to the Docker daemon. Writes are limited to dgxmm-managed containers,
plus short-lived delete helpers (``dgxmm.helper=true``) that this process creates itself."""
from __future__ import annotations

import logging
import posixpath
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import docker
import docker.errors
from docker.types import DeviceRequest
from docker.types import Mount as DockerMount

from dgxmm.engines.base import MANAGED_LABEL, ContainerSpec, SpecError

log = logging.getLogger(__name__)
INSTALL_LABEL = "dgxmm.install"  # per-install id (Settings.install_id), set by the deployer
HELPER_LABEL = "dgxmm.helper"
# Internal containers DGXMM keeps on a node that are not deployments (e.g. the remote memory probe): managed (the
# label guard lets DGXMM write them) but never listed as deployments, orphans or victims (list_managed skips them).
ROLE_LABEL = "dgxmm.role"
PROBE_ROLE = "probe"
HELPER_MOUNT = "/x"  # where a helper sees the single host directory it may touch
CONTAINER_CACHE_TTL_S = 30.0
LOOKUP_TIMEOUT_S = 3


class SecretDeliveryFailed(RuntimeError):
    """A secret file could not be written into a freshly started container (which is then removed). If the container
    had already exited, ``exit_code`` and a redacted ``log_tail`` say why (e.g. the decider's integrity check)."""

    def __init__(self, message: str, exit_code: int | None = None, log_tail: str | None = None):
        super().__init__(message)
        self.exit_code, self.log_tail = exit_code, log_tail


# Exit codes of deploy/decider/entrypoint.sh / launch.py
EARLY_EXIT_REASONS = {2: "the pinned model snapshot is missing", 3: "snapshot integrity check failed",
                      4: "no API key was delivered"}


class HelperUnavailable(RuntimeError):
    """The delete helper cannot run (e.g. its image is missing); callers fall back to in-process deletion."""


@dataclass
class ContainerInfo:
    id: str
    name: str
    status: str
    exit_code: int | None
    labels: dict[str, str]
    image: str
    command: list[str]
    mounts: list[dict] = field(default_factory=list)
    networks: list[str] = field(default_factory=list)
    host_ports: set[int] = field(default_factory=set)
    oom_killed: bool = False  # Docker's State.OOMKilled of an exited container (the kernel OOM-killed it)

    @property
    def managed(self) -> bool:
        return self.labels.get(MANAGED_LABEL) == "true"

    def as_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "status": self.status, "exit_code": self.exit_code,
                "image": self.image, "command": self.command, "managed": self.managed,
                "host_ports": sorted(self.host_ports), "networks": self.networks}


def _info(c) -> ContainerInfo:
    a = c.attrs
    state, cfg = a.get("State", {}), a.get("Config", {})
    ports: set[int] = set()
    for bindings in (a.get("NetworkSettings", {}).get("Ports") or {}).values():
        for b in bindings or []:
            if b.get("HostPort"):
                ports.add(int(b["HostPort"]))
    status = state.get("Status", getattr(c, "status", "unknown"))
    return ContainerInfo(
        id=c.id, name=c.name.lstrip("/"), status=status,
        exit_code=state.get("ExitCode") if status in ("exited", "dead") else None,
        labels=dict(cfg.get("Labels") or {}), image=cfg.get("Image", ""), command=list(cfg.get("Cmd") or []),
        mounts=[{"source": m.get("Source"), "target": m.get("Destination"), "mode": m.get("Mode", "")}
                for m in a.get("Mounts") or []],
        networks=list((a.get("NetworkSettings", {}).get("Networks") or {}).keys()), host_ports=ports,
        oom_killed=status in ("exited", "dead") and state.get("OOMKilled") is True,
    )


class ContainerDirectory:
    """Read-only container id → {id, name, image, deployment_id}, from one sparse `docker ps` at most every `ttl`
    seconds (a miss may refresh early, but not more often than every `miss_refresh_s`). Never modifies containers.

    The Docker call runs outside the lock and at most one refresh runs at a time, so cache readers (the budget
    loop uses refresh=False) never wait on the daemon."""

    def __init__(self, client, ttl: float = CONTAINER_CACHE_TTL_S, miss_refresh_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        self.client, self.ttl, self.miss_refresh_s, self.clock = client, ttl, miss_refresh_s, clock
        self._by_id: dict[str, dict] = {}
        self._at: float | None = None
        self._refreshing = False
        self._lock = threading.Lock()

    def refresh(self) -> None:
        with self._lock:
            if self._refreshing:
                return  # another thread is already asking Docker
            self._refreshing = True
            self._at = self.clock()  # also on failure: a down daemon is retried at the normal pace
        try:
            by_id = self._list()
        finally:
            with self._lock:
                self._refreshing = False
        if by_id is not None:
            with self._lock:
                self._by_id = by_id

    def _list(self) -> dict[str, dict] | None:
        try:
            items = self.client.containers.list(all=False, sparse=True)
        except Exception as e:  # docker.errors.APIError, connection errors, timeouts
            log.debug("container listing failed: %s", e)
            return None
        by_id: dict[str, dict] = {}
        for c in items:
            a = getattr(c, "attrs", None) or {}
            cfg = a.get("Config") or {}
            name = getattr(c, "name", None) or next(iter(a.get("Names") or []), None)
            labels = cfg.get("Labels") or a.get("Labels") or {}
            dep = labels.get("dgxmm.deployment_id") if labels.get(MANAGED_LABEL) == "true" else None
            by_id[c.id] = {"id": c.id[:12], "name": name.lstrip("/") if name else None,
                           "image": cfg.get("Image") or a.get("Image") or None,
                           "deployment_id": int(dep) if dep and str(dep).isdigit() else None}
        return by_id

    def lookup(self, cid: str | None, refresh: bool = True) -> dict | None:
        """refresh=False: cache only, never calls Docker (may be stale or empty)."""
        if not cid:
            return None
        with self._lock:
            now = self.clock()
            age = None if self._at is None else now - self._at
            stale = age is None or age >= self.ttl or (cid not in self._by_id and age >= self.miss_refresh_s)
        if refresh and stale:
            self.refresh()
        with self._lock:
            found = self._by_id.get(cid)
        return dict(found) if found else None


class DockerController:
    def __init__(self, client, lookup_client=None):
        self.client = client
        self.directory = ContainerDirectory(lookup_client or client)
        self._own_id: str | None = None

    def own_container_id(self) -> str | None:
        """Id of the container this process runs in (None when DGXMM runs on the host)."""
        if self._own_id is None:
            self._own_id = self._own_container_id("/proc/self/mountinfo", "/proc/self/cgroup")
        return self._own_id

    def lookup(self, cid: str | None, refresh: bool = True) -> dict | None:
        """Cached, read-only name/image lookup by full container id (for the processes view)."""
        return self.directory.lookup(cid, refresh=refresh)

    @classmethod
    def from_env(cls) -> "DockerController":
        # Lookups use their own client with a short timeout so a slow daemon cannot stall the processes view.
        return cls(docker.from_env(), lookup_client=docker.from_env(timeout=LOOKUP_TIMEOUT_S))

    @classmethod
    def for_node(cls, node: "NodeConfig") -> "DockerController":
        """Create a DockerController for a specific node (local or remote).
        
        For local nodes (unix:// URL), returns the same as from_env().
        For remote nodes (ssh:// URL), creates a Docker client over SSH.
        
        Args:
            node: NodeConfig with docker_url and other settings
            
        Returns:
            DockerController configured for the node
        """
        from dgxmm.config import NodeConfig  # Import here to avoid circular import
        
        if node.docker_url.startswith("unix://"):
            # Local node: use the same approach as from_env()
            return cls.from_env()
        elif node.docker_url.startswith("ssh://"):
            # Remote node: create SSH-based Docker client
            client = docker.DockerClient(base_url=node.docker_url, use_ssh_client=True, timeout=30)
            lookup_client = docker.DockerClient(base_url=node.docker_url, use_ssh_client=True, 
                                               timeout=LOOKUP_TIMEOUT_S)
            return cls(client, lookup_client=lookup_client)
        else:
            raise ValueError(f"Unsupported docker_url scheme: {node.docker_url}")

    def list_all(self) -> list[ContainerInfo]:
        return [_info(c) for c in self.client.containers.list(all=True)]

    def list_managed(self) -> list[ContainerInfo]:
        """The managed containers that are (or were) deployments: without the internal ones (ROLE_LABEL, e.g. the
        probe) and oneshots, which reconcile must never record as orphans and the planner never stop."""
        out = [_info(c) for c in self.client.containers.list(all=True, filters={"label": f"{MANAGED_LABEL}=true"})]
        return [i for i in out if not i.labels.get(ROLE_LABEL) and not i.labels.get("dgxmm.oneshot")]

    def get(self, id_or_name: str | None) -> ContainerInfo | None:
        if not id_or_name:
            return None
        try:
            c = self.client.containers.get(id_or_name)
            c.reload()
            return _info(c)
        except docker.errors.NotFound:
            return None

    def ensure_probe(self, name: str, image: str, hf_cache_host: str) -> None:
        """Make the node's memory probe container ``name`` run: a stopped one is started (or, if it cannot start,
        removed and created again); a missing one is created (the image pulled first if missing). Read-only rootfs,
        no network, no capabilities; it sees the node's /proc and HF cache read-only (bind mounts: a missing source
        is an error, never an auto-created root-owned directory). A container of that name that DGXMM does not
        manage is refused (PermissionError). Daemon errors propagate (they are not "no probe")."""
        try:
            c = self._guard(name)
        except docker.errors.NotFound:
            c = None
        if c is not None:
            if (c.labels or {}).get(ROLE_LABEL) != PROBE_ROLE:
                raise PermissionError(f"container {c.name} is not a dgxmm probe")
            if c.status == "running":
                return
            try:
                c.start()
                return
            except docker.errors.APIError as e:
                log.warning("probe %s did not start (%s); creating it again", name, e)
                c.remove(force=True)
        try:
            self.client.images.get(image)
        except docker.errors.ImageNotFound:
            self.client.images.pull(image)
        self.client.containers.run(
            image, command=["sleep", "2147483647"], name=name, detach=True,
            labels={MANAGED_LABEL: "true", ROLE_LABEL: PROBE_ROLE}, network_mode="none", read_only=True,
            cap_drop=["ALL"], security_opt=["no-new-privileges"], pids_limit=16, restart_policy={"Name": "no"},
            mounts=[DockerMount(target="/host/proc", source="/proc", type="bind", read_only=True),
                    DockerMount(target="/hf", source=hf_cache_host, type="bind", read_only=True)],
        )

    def exec_managed(self, name: str, argv: list[str]) -> tuple[int, bytes]:
        """Run ``argv`` in the managed container ``name``: (exit code, output)."""
        return self._guard(name).exec_run(argv)

    def _guard(self, id_or_name: str):
        c = self.client.containers.get(id_or_name)
        if (c.labels or {}).get(MANAGED_LABEL) != "true":
            raise PermissionError(f"container {c.name} is not managed by dgxmm")
        return c

    def run(self, spec: ContainerSpec) -> str:
        if spec.labels.get(MANAGED_LABEL) != "true":
            raise PermissionError("refusing to create a container without the dgxmm.managed label")
        if spec.network_mode == "host" and spec.internal_network:
            raise SpecError("host_network_conflict", "network_mode=host is incompatible with internal_network=True")
        if spec.internal_network:
            install = spec.labels.get(INSTALL_LABEL)
            self.ensure_internal_network(spec.network, install_id=install)
        kwargs: dict = dict(image=spec.image, command=spec.command, name=spec.name, detach=True,
                            environment=spec.environment, labels=spec.labels,
                            volumes={m.host: {"bind": m.target, "mode": m.mode} for m in spec.mounts},
                            restart_policy={"Name": "no"})
        # Host networking: no network attach, no port publish (network_mode replaces both)
        if spec.network_mode:
            kwargs["network_mode"] = spec.network_mode
        else:
            kwargs["network"] = spec.network
        if spec.entrypoint is not None:
            kwargs["entrypoint"] = spec.entrypoint
        if spec.publish_bind and not spec.network_mode:
            kwargs["ports"] = {f"{spec.port}/tcp": (spec.publish_bind, spec.port)}
        if spec.gpus:
            kwargs["device_requests"] = [DeviceRequest(count=-1, capabilities=[["gpu"]])]
        if spec.ipc_host:
            kwargs["ipc_mode"] = "host"
        if spec.user:
            kwargs["user"] = spec.user
        if spec.read_only:
            kwargs["read_only"] = True
        if spec.tmpfs:
            kwargs["tmpfs"] = dict(spec.tmpfs)
        if spec.cap_drop:
            kwargs["cap_drop"] = list(spec.cap_drop)
        if spec.security_opt:
            kwargs["security_opt"] = list(spec.security_opt)
        if spec.pids_limit:
            kwargs["pids_limit"] = spec.pids_limit
        if spec.mem_limit:
            kwargs["mem_limit"] = spec.mem_limit
            kwargs["memswap_limit"] = spec.mem_limit  # no swap on top of the limit
        if spec.devices:
            kwargs["devices"] = [f"{d}:{d}:rwm" for d in spec.devices]
        if spec.cap_add:
            kwargs["cap_add"] = list(spec.cap_add)
        if spec.ulimits:
            from docker.types import Ulimit
            kwargs["ulimits"] = [Ulimit(name=name, soft=soft, hard=hard) for name, (soft, hard) in spec.ulimits.items()]
        if spec.shm_size:
            kwargs["shm_size"] = spec.shm_size
        try:
            cid = self.client.containers.run(**kwargs).id
        except Exception:
            # docker-py creates, then starts: a failed start (device request, port in use, bad mount ...) leaves the
            # container in state "created". Never leave it behind.
            self.remove_leftover(spec.name, spec.labels.get("dgxmm.deployment_id"))
            raise
        if spec.secret_files:
            try:
                for path, data in spec.secret_files.items():
                    self.write_secret_file(cid, path, data)
            except Exception as e:
                exit_code, tail = self._exit_details(cid)
                try:
                    self.client.containers.get(cid).remove(force=True)
                except Exception:
                    log.warning("could not remove %s after a failed secret delivery", spec.name, exc_info=True)
                if exit_code is not None:
                    why = EARLY_EXIT_REASONS.get(exit_code)
                    raise SecretDeliveryFailed(f"{spec.name} exited with code {exit_code} before its key could be "
                                               f"delivered" + (f": {why}" if why else ""), exit_code, tail) from None
                raise SecretDeliveryFailed(f"could not deliver a secret file to {spec.name}: {e}") from None
        return cid

    def remove_leftover(self, name: str, deployment_id: int | str | None = None) -> bool:
        """Remove the dgxmm-managed container called ``name`` if one exists (any state); never an unmanaged one,
        and with ``deployment_id`` only if its dgxmm.deployment_id label matches. True if one was removed. Errors are
        logged, not raised (cleanup paths call it)."""
        try:
            if deployment_id is not None:
                c = self._guard(name)
                if (c.labels or {}).get("dgxmm.deployment_id") != str(deployment_id):
                    log.warning("not removing %s: it belongs to another deployment", name)
                    return False
            self.remove_by_name(name)
            return True
        except PermissionError:
            log.warning("not removing %s: it is not managed by dgxmm", name)
        except docker.errors.NotFound:
            pass
        except Exception:
            log.warning("could not remove leftover container %s", name, exc_info=True)
        return False

    def _exit_details(self, cid: str, tail: int = 120) -> tuple[int | None, str | None]:
        """(exit code, redacted log tail) if the container has already stopped, else (None, None)."""
        from dgxmm.memory.redact import redact_log
        try:
            c = self.client.containers.get(cid)
            c.reload()
            state = (c.attrs or {}).get("State") or {}
            if state.get("Status") not in ("exited", "dead"):
                return None, None
            logs = c.logs(tail=tail)
            text = logs.decode(errors="replace") if isinstance(logs, bytes) else str(logs or "")
            return int(state.get("ExitCode", -1)), redact_log(text)
        except Exception:
            log.warning("could not inspect %s after a failed secret delivery", cid[:12], exc_info=True)
            return None, None

    def write_secret_file(self, cid: str, path: str, data: bytes, timeout: float = 20.0) -> None:
        """Write `data` to `path` (mode 0400) inside the running container `cid`. The content never appears in the
        environment, a command line or `docker inspect`; errors never contain the content.

        Two mechanisms, tried in order:
        1. `docker exec` stdin into a shell that writes a `.part` file and renames it (atomic, mode 0400 via umask).
           This reaches a tmpfs and works with a read-only root filesystem (the decision engine's key). It is the
           default for a local container.
        2. `put_archive` (docker cp semantics): a normal API request, so it works over Docker-over-SSH (a remote
           node), where the exec-socket multiplexing above fails with a transport error. It writes to an existing
           directory (the file's parent must exist) with mode 0600. The engine's entrypoint waits for the file, so
           the write landing whole (put_archive returns only once the archive is extracted) is enough.
        The exec-socket path is tried first because it is atomic and reaches a tmpfs; put_archive is the fallback for
        a remote node, whose writable target (e.g. /tmp) already exists."""
        if not path.startswith("/") or "\n" in path:
            raise ValueError("secret path must be absolute")
        try:
            self._write_secret_exec(cid, path, data, timeout)
            return
        except (OSError, docker.errors.DockerException) as e:
            # A remote node's exec socket fails at the transport layer (Errno 107 / connection reset); fall back.
            log.debug("exec-socket secret delivery failed (%s); falling back to put_archive", e)
        self._write_secret_archive(cid, path, data)

    def _write_secret_exec(self, cid: str, path: str, data: bytes, timeout: float) -> None:
        api = self.client.api
        cmd = ["/bin/sh", "-c", 'umask 0377 && cat > "$1.part" && mv -f "$1.part" "$1"', "dgxmm-secret", path]
        exec_id = api.exec_create(cid, cmd, stdin=True, stdout=True, stderr=True)["Id"]
        sock = api.exec_start(exec_id, socket=True)
        raw = getattr(sock, "_sock", sock)
        try:
            raw.settimeout(timeout)
            raw.sendall(data)
            raw.shutdown(socket.SHUT_WR)
            while raw.recv(4096):  # drain until the exec closes its side
                pass
        finally:
            sock.close()
        deadline = time.monotonic() + timeout
        while True:
            info = api.exec_inspect(exec_id)
            if not info.get("Running"):
                break
            if time.monotonic() > deadline:
                raise SecretDeliveryFailed("timed out writing the secret file")
            time.sleep(0.05)
        if info.get("ExitCode") != 0:
            raise SecretDeliveryFailed(f"writing the secret file exited with {info.get('ExitCode')}")

    def _write_secret_archive(self, cid: str, path: str, data: bytes) -> None:
        """put_archive fallback (works over Docker-over-SSH): extract `data` as a 0600 file at `path`. The parent
        directory must already exist in the container (the engine's writable target, e.g. /tmp)."""
        import io
        import tarfile
        parent, name = posixpath.split(path)
        if not parent or not name:
            raise SecretDeliveryFailed(f"secret path {path!r} has no parent directory to extract into")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            tf.addfile(info, io.BytesIO(data))
        try:
            ok = self.client.api.put_archive(cid, parent, buf.getvalue())
        except docker.errors.NotFound as e:
            raise SecretDeliveryFailed(f"secret target directory {parent!r} does not exist in the container: {e}") from None
        except (OSError, docker.errors.DockerException) as e:
            raise SecretDeliveryFailed(f"put_archive secret delivery failed: {e}") from None
        if not ok:
            raise SecretDeliveryFailed("put_archive secret delivery did not complete")

    def ensure_internal_network(self, name: str, install_id: str | None = None) -> None:
        """`name` exists as an *internal* network (created if missing) and this DGXMM container is attached to it.
        Refuses a non-internal network of that name, and refuses when DGXMM is not in a container (it could never
        reach a container on an internal network). A network it creates carries dgxmm.install=<install_id> (when
        set), so `./install.sh uninstall --purge` removes only this install's."""
        try:
            net = self.client.networks.get(name)
        except docker.errors.NotFound:
            labels = {MANAGED_LABEL: "true", "dgxmm.purpose": "decider"}
            if install_id:
                labels[INSTALL_LABEL] = install_id
            net = self.client.networks.create(name, driver="bridge", internal=True, check_duplicate=True,
                                              labels=labels)
        if not (net.attrs or {}).get("Internal"):
            raise PermissionError(f"docker network {name} is not internal; refusing to attach the decider to it "
                                  "(remove it, or set decider_network to another name)")
        if not self._join(net):
            raise RuntimeError(f"DGXMM is not running in a container, so it cannot reach the decider on the internal "
                               f"network {name}; set decider_network: '' to use docker_network instead")

    def network_subnets(self, name: str) -> list[str]:
        """The IPAM subnets of docker network `name` ([] if it does not exist)."""
        if not name:
            return []
        try:
            net = self.client.networks.get(name)
        except docker.errors.NotFound:
            return []
        cfg = ((net.attrs or {}).get("IPAM") or {}).get("Config") or []
        return [c["Subnet"] for c in cfg if isinstance(c, dict) and c.get("Subnet")]

    def own_networks(self) -> list[dict]:
        """The docker networks DGXMM's own container is attached to: ``[{"name", "subnets", "gateways"}]`` (IPAM
        subnets, or the container's own address/prefix when the network cannot be inspected). [] on the host."""
        me = self.own_container_id()
        if not me:
            return []
        try:
            c = self.client.containers.get(me)
        except docker.errors.NotFound:
            return []
        nets = ((c.attrs or {}).get("NetworkSettings") or {}).get("Networks") or {}
        out = []
        for name, info in nets.items():
            info = info or {}
            gateways = [g for g in (info.get("Gateway"), info.get("IPv6Gateway")) if g]
            subnets: list[str] = []
            try:
                cfg = ((self.client.networks.get(name).attrs or {}).get("IPAM") or {}).get("Config") or []
            except docker.errors.NotFound:
                cfg = []
            for entry in cfg:
                if isinstance(entry, dict) and entry.get("Subnet"):
                    subnets.append(entry["Subnet"])
                    if entry.get("Gateway") and entry["Gateway"] not in gateways:
                        gateways.append(entry["Gateway"])
            if not subnets and info.get("IPAddress") and info.get("IPPrefixLen"):
                subnets.append(f"{info['IPAddress']}/{info['IPPrefixLen']}")
            out.append({"name": name, "subnets": subnets, "gateways": gateways})
        return out

    def attach_self(self, name: str) -> bool:
        """Startup: join the decider network if it exists (never creates it). True if attached."""
        if not name:
            return False
        try:
            net = self.client.networks.get(name)
        except docker.errors.NotFound:
            return False
        if not (net.attrs or {}).get("Internal"):
            log.warning("docker network %s is not internal; not joining it", name)
            return False
        return self._join(net)

    def _join(self, net) -> bool:
        me = self.own_container_id()
        if not me:
            return False
        net.reload()
        members = (net.attrs or {}).get("Containers") or {}
        if any(cid.startswith(me) or me.startswith(cid) for cid in members):
            return True
        try:
            net.connect(me)
        except docker.errors.APIError as e:
            if "already exists" not in str(e):
                raise
        return True

    def stop_and_remove(self, cid: str | None, timeout: int = 30) -> None:
        if not cid:
            return
        try:
            c = self._guard(cid)
        except docker.errors.NotFound:
            return
        try:
            c.stop(timeout=timeout)
        except docker.errors.APIError:
            pass
        try:
            c.remove(force=True)
        except docker.errors.NotFound:
            pass

    def remove_by_name(self, name: str) -> None:
        try:
            c = self._guard(name)
        except docker.errors.NotFound:
            return
        try:
            c.remove(force=True)
        except docker.errors.NotFound:
            pass

    def logs(self, cid: str | None, tail: int = 200, since: float | None = None) -> str:
        """The last ``tail`` lines (``since``: only lines written at or after this Unix time)."""
        if not cid:
            return ""
        kw = {"tail": tail} if since is None else {"tail": tail, "since": int(since)}
        try:
            return self.client.containers.get(cid).logs(**kw).decode(errors="replace")
        except docker.errors.NotFound:
            return ""

    def image_present(self, tag: str) -> bool:
        try:
            self.client.images.get(tag)
            return True
        except docker.errors.ImageNotFound:
            return False

    def pull_image(self, image: str) -> None:
        """Pull ``image`` (``repo[:tag][@sha256:digest]``) on this daemon: a remote node's pulls through SSH with
        that node's own registry access. Blocks until the pull is done."""
        self.client.images.pull(image)

    def image_labels(self, tag: str) -> dict | None:
        """Labels of a local image (None if it does not exist)."""
        try:
            img = self.client.images.get(tag)
        except docker.errors.ImageNotFound:
            return None
        return dict(getattr(img, "labels", None) or {})

    def build_image(self, fileobj, tag: str, labels: dict[str, str] | None = None):
        """Build ``tag`` from an in-memory tar build context; yields the daemon's decoded progress chunks. Local
        only: nothing is pushed. Always labelled ``dgxmm.built=true`` (plus ``labels``)."""
        return self.client.api.build(fileobj=fileobj, custom_context=True, tag=tag, rm=True, forcerm=True,
                                     decode=True, labels={**(labels or {}), "dgxmm.built": "true"})

    def run_oneshot(self, image: str, entrypoint: list[str], command: list[str]) -> str:
        out = self.client.containers.run(image, command=command, entrypoint=entrypoint, remove=True,
                                         stdout=True, stderr=False,
                                         labels={MANAGED_LABEL: "true", "dgxmm.oneshot": "true"})
        return out.decode(errors="replace") if isinstance(out, bytes) else str(out)

    @staticmethod
    def _own_container_id(mountinfo: str, cgroup: str) -> str | None:
        pats = [(mountinfo, re.compile(r"/containers/([0-9a-f]{64})/")),
                (cgroup, re.compile(r"(?:docker-|/docker/)([0-9a-f]{64})"))]
        for path, rx in pats:
            try:
                with open(path) as f:
                    m = rx.search(f.read())
            except OSError:
                continue
            if m:
                return m.group(1)
        return None

    def self_image(self, mountinfo: str = "/proc/self/mountinfo", cgroup: str = "/proc/self/cgroup") -> str | None:
        """Image of the container this process runs in: container id from /proc (mountinfo, then cgroup),
        else the hostname (docker's default hostname is the short id)."""
        for key in (self._own_container_id(mountinfo, cgroup), socket.gethostname()):
            if not key:
                continue
            try:
                c = self.client.containers.get(key)
                image = (c.attrs.get("Config") or {}).get("Image")
                if image:
                    return image
            except Exception:
                continue
        return None

    def run_helper(self, image: str, host_dir: str, command: list[str], timeout: float = 120) -> int | None:
        """Run ``command`` as root in a throwaway, network-less, capability-trimmed container that bind-mounts
        ONLY ``host_dir`` (at HELPER_MOUNT). Never pulls images. Returns the exit code, or None if unknown
        (timed out / already removed). Raises HelperUnavailable when the image is missing."""
        norm = posixpath.normpath(host_dir) if host_dir else ""
        if not host_dir or not posixpath.isabs(host_dir) or norm == "/" or ".." in host_dir.split("/"):
            raise ValueError(f"refusing to mount {host_dir!r} into a helper container")
        if not command:
            raise ValueError("helper needs a command")
        try:
            self.client.images.get(image)
        except docker.errors.ImageNotFound:
            raise HelperUnavailable(f"helper image {image} is not present locally (set helper_image)")
        c = self.client.containers.run(
            image, entrypoint=[command[0]], command=list(command[1:]), detach=True, auto_remove=True,
            user="0:0", network_mode="none", labels={HELPER_LABEL: "true"},
            # Mount (not volumes=): a missing source is an error instead of an auto-created root-owned dir
            mounts=[DockerMount(target=HELPER_MOUNT, source=norm, type="bind", read_only=False)],
            cap_drop=["ALL"], cap_add=["DAC_OVERRIDE", "FOWNER"], read_only=True, pids_limit=64,
            security_opt=["no-new-privileges"],
        )
        try:
            res = c.wait(timeout=timeout, condition="removed")
        except docker.errors.NotFound:
            return None  # exited and auto-removed before we started waiting
        except Exception as e:  # timeout or daemon trouble: make sure it does not linger
            log.warning("delete helper did not finish: %s", e)
            try:
                c.remove(force=True)
            except Exception:
                pass
            return None
        return int((res or {}).get("StatusCode", -1))
