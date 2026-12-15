"""Fetch MJCF-native assets from ARISE-Initiative/robosuite on demand.

Files are downloaded from a pinned upstream commit into a local cache; the
robosuite package itself is not installed (avoiding its extra dependencies).
Each XML also pulls every ``file=`` asset it references, preserving relative
paths so the XML loads as-is in MuJoCo.
"""

from __future__ import annotations

import argparse
import posixpath
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from simready_assets import cache_root

ROBOSUITE_REPOSITORY = "ARISE-Initiative/robosuite"
ROBOSUITE_REVISION = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
ASSET_PREFIX = "robosuite/models/assets"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            dest.write_bytes(response.read())
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc


def fetch_robosuite_asset(
    relative_path: str,
    *,
    repository: str = ROBOSUITE_REPOSITORY,
    revision: str = ROBOSUITE_REVISION,
    cache_dir: Path | None = None,
) -> Path:
    """Fetch one XML asset and its referenced files; return the local XML path.

    ``relative_path`` is relative to ``robosuite/models/assets``, e.g.
    ``objects/can.xml`` or ``arenas/table_arena.xml``.
    """
    relative_path = posixpath.normpath(relative_path.replace("\\", "/")).lstrip("/")
    root = (
        Path(cache_dir)
        if cache_dir is not None
        else cache_root() / "robosuite" / revision
    )
    base = root / ASSET_PREFIX
    queue = [relative_path]
    seen: set[str] = set()
    while queue:
        relative = queue.pop(0)
        if relative in seen:
            continue
        seen.add(relative)
        dest = base / relative
        if dest.exists():
            pass
        else:
            _download(
                f"https://raw.githubusercontent.com/{repository}/{revision}/{ASSET_PREFIX}/{relative}",
                dest,
            )
        if not relative.endswith(".xml"):
            continue
        try:
            tree = ET.parse(dest)
        except ET.ParseError as exc:
            raise ValueError(f"Invalid XML in fetched asset {relative}: {exc}") from exc
        for element in tree.iter():
            reference = element.get("file")
            if not reference:
                continue
            next_relative = posixpath.normpath(
                posixpath.join(posixpath.dirname(relative), reference)
            )
            if next_relative.startswith(".."):
                raise ValueError(f"Asset reference escapes robosuite assets: {reference}")
            queue.append(next_relative)
    return base / relative_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("relative_path", help='e.g. "objects/can.xml" or "arenas/table_arena.xml"')
    parser.add_argument("--revision", default=ROBOSUITE_REVISION)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    print(fetch_robosuite_asset(args.relative_path, revision=args.revision, cache_dir=args.cache_dir))


if __name__ == "__main__":
    main()
