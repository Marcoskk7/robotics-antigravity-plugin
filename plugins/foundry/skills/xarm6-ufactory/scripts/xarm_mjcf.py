"""Fetch the xArm6 + UFACTORY xArm Gripper MJCF asset on demand and verify hashes.

The asset lives outside the plugin tree at ``assets/xarm6_ufactory`` in the
repository and ships both ``xarm6_single.xml`` and ``xarm6_dual.xml``. Files are
downloaded to a local cache (default ``~/.cache/foundry/assets/xarm6_ufactory``)
and checked against ``references/provenance.json`` before use.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "references" / "provenance.json"
VARIANTS = {"single": "xarm6_single.xml", "dual": "xarm6_dual.xml"}


def _cache_root() -> Path:
    override = os.environ.get("FOUNDRY_ASSET_CACHE")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "foundry" / "assets"


def asset_dir() -> Path:
    return _cache_root() / "xarm6_ufactory"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_xarm_xml(
    variant: str = "single",
    *,
    cache_dir: Path | None = None,
    base_url: str | None = None,
    revision: str | None = None,
) -> Path:
    """Return the local path to the verified MJCF, downloading missing files."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown xArm variant {variant!r}; expected one of {sorted(VARIANTS)}")
    manifest = json.loads(MANIFEST.read_text())
    target = Path(cache_dir) if cache_dir is not None else asset_dir()
    rev = revision or os.environ.get("FOUNDRY_ASSET_REVISION") or manifest["revision"]
    base = (
        base_url
        or os.environ.get("FOUNDRY_ASSET_BASE_URL")
        or f"https://raw.githubusercontent.com/{manifest['repository']}/{rev}/{manifest['path']}"
    ).rstrip("/")
    for relative, expected in manifest["files"].items():
        path = target / relative
        if path.is_file() and _sha256(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{base}/{relative}"
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to fetch xArm6 asset {relative} from {url}: {exc}"
            ) from exc
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {relative}: expected {expected}, got {actual}"
            )
        path.write_bytes(payload)
    return target / VARIANTS[variant]
