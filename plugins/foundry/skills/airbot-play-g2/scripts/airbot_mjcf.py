"""Fetch the AIRBOT Play + G2 MJCF asset on demand and verify its hashes.

The asset lives outside the plugin tree at ``assets/airbot_play_g2`` in the
upstream repository and ships both ``airbot_play_g2.xml`` (single arm) and
``airbot_dual.xml`` (dual arm, same meshes). Files are downloaded to a local
cache (default ``~/.cache/foundry/assets/airbot_play_g2``) and checked against
``references/provenance.json`` before use.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "references" / "provenance.json"
VARIANTS = {"single": "airbot_play_g2.xml", "dual": "airbot_dual.xml"}


def _cache_root() -> Path:
    override = os.environ.get("FOUNDRY_ASSET_CACHE")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "foundry" / "assets"


def asset_dir() -> Path:
    return _cache_root() / "airbot_play_g2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_airbot_xml(
    variant: str = "single",
    *,
    cache_dir: Path | None = None,
    base_url: str | None = None,
    revision: str | None = None,
) -> Path:
    """Return the local path to the verified MJCF, downloading missing files."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown AIRBOT variant {variant!r}; expected one of {sorted(VARIANTS)}")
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
                f"Failed to fetch AIRBOT asset {relative} from {url}: {exc}"
            ) from exc
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {relative}: expected {expected}, got {actual}"
            )
        path.write_bytes(payload)
    return target / VARIANTS[variant]
