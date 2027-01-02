"""Find packed ``.basalt`` model files in each node's HF cache (``<hf_cache>/basalt/*.basalt``).

A ``.basalt`` file is a single packed weights file, not an HF snapshot or a GGUF, so it is not found by
scan_hf_cache or scan_gguf_roots. It lives under ``basalt/`` in a node's HF cache so the node's read-only HF mount
reaches it (engines/basalt.py mounts the node's cache at /models and reads /models/basalt/<name>). Each pack is
recorded as a ModelArtifact(source="basalt") keyed by its host path on that node; that path is also the model_ref a
deployment names, accepted by deployer._ref_allowed under a node's hf_cache root.

Local nodes are walked on disk. Remote nodes are read through their probe container (NodeProbe.exec), which mounts
the node's HF cache read-only at /hf, so a ``find /hf/basalt`` lists the packs and ``stat`` sizes them; the recorded
path is the node's host path (what the engine container mounts), not the probe's /hf path.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable

from dgxmm.config import Settings
from dgxmm.inventory.artifact import ModelArtifact

log = logging.getLogger(__name__)

SUBDIR = "basalt"          # packs live under <hf_cache>/basalt/
PROBE_SUBDIR = "/hf/basalt"  # the same dir as seen inside a node's probe container (HF cache mounted at /hf)
MIN_BYTES = 1 << 20        # a real pack is many GiB; anything smaller is a stub or a partial write -> incomplete


def _artifact(host_path: str, size: int, local_path: str | None = None) -> ModelArtifact:
    """A .basalt pack artifact. kind=llm (a packed model served as an LLM route); complete when the file has bytes.
    architecture/quant are left None: the pack is opaque (no HF config.json or GGUF header to read), and the engine's
    fixed_estimate does not size from them."""
    return ModelArtifact(
        ref=host_path, source="basalt", local_path=local_path or host_path, revision=None, format="other",
        weights_bytes=size, size_bytes=size, complete=size >= MIN_BYTES, kind="llm",
        arch=None, architecture=None, quant=None,
        problems=[] if size >= MIN_BYTES else ["pack smaller than 1 MiB (incomplete or stub)"],
    )


def scan_local(settings: Settings) -> list[ModelArtifact]:
    """Packs under the local node's HF cache (settings.hf_cache.host/basalt), walked on disk."""
    root = Path(settings.hf_cache.local) / SUBDIR
    host_root = Path(settings.hf_cache.host) / SUBDIR
    out: list[ModelArtifact] = []
    if not root.is_dir():
        return out
    for name in sorted(os.listdir(root)):
        if not name.lower().endswith(".basalt"):
            continue
        p = root / name
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        out.append(_artifact(str(host_root / name), size, local_path=str(p)))
    return out


def scan_remote(settings: Settings, node_probe) -> list[ModelArtifact]:
    """Packs under each remote node's HF cache, read through its probe container (HF cache mounted at /hf). A node
    that is unreachable or has no basalt/ dir simply yields nothing (the scan is best-effort, like the memory probe)."""
    out: list[ModelArtifact] = []
    for node in settings.all_nodes():
        if not node.hf_cache_host:
            continue
        node_id = node.id
        # the local node is walked on disk (scan_local); skip it here
        from dgxmm.config import LOCAL_NODE_ID
        if node_id == LOCAL_NODE_ID:
            continue
        if node_probe is None:
            continue
        host_basalt = str(Path(node.hf_cache_host) / SUBDIR)
        try:
            node_probe.ensure(node_id)
            listing = node_probe.exec(node_id, ["find", PROBE_SUBDIR, "-maxdepth", "1", "-name", "*.basalt"])
        except Exception:
            log.debug("basalt scan: node %s probe unavailable", node_id, exc_info=True)
            continue
        for probe_path in (line.strip() for line in listing.splitlines()):
            if not probe_path:
                continue
            name = Path(probe_path).name
            host_path = f"{host_basalt}/{name}"
            size = 0
            try:
                st = node_probe.exec(node_id, ["stat", "-c", "%s", probe_path]).strip()
                size = int(st) if st.isdigit() else 0
            except Exception:
                size = 0
            out.append(_artifact(host_path, size))
    return out


def make_scanner(settings: Settings, node_probe_getter: Callable[[], object] | None) -> Callable[[], list[ModelArtifact]]:
    """The basalt inventory scanner: local packs plus, when a NodeProbe is available (late-bound, so the scanner can be
    built before the probe exists in context.py), remote packs. Returns a zero-arg callable for InventoryService."""
    def scan() -> list[ModelArtifact]:
        found = scan_local(settings)
        probe = node_probe_getter() if node_probe_getter else None
        if probe is not None:
            try:
                found.extend(scan_remote(settings, probe))
            except Exception:
                log.exception("basalt remote scan failed")
        return found
    return scan