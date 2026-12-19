"""Load a frozen, user-authored task judge after verifying FROZEN.sha256.

The data-flywheel skill never writes or edits a judge. It only checks the
frozen hash, imports the user's judge file, and re-checks the hash before
every call so a modified judge stops the run immediately.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen(judge_dir: Path) -> dict[str, str]:
    judge_dir = Path(judge_dir)
    entries = (judge_dir / "FROZEN.sha256").read_text().splitlines()
    expected: dict[str, str] = {}
    for line in entries:
        line = line.strip()
        if not line:
            continue
        digest, name = line.split()
        path = judge_dir / name
        if sha256(path) != digest:
            raise ValueError(f"frozen judge hash mismatch, stopping: {name}")
        expected[name] = digest
    if not expected:
        raise ValueError("FROZEN.sha256 is empty")
    return expected


def load_frozen_judge(
    judge_dir: Path, name: str = "judge.py"
) -> tuple[Callable[..., Any], dict[str, str]]:
    """Return ``(judge_callable, frozen_hashes)``; every call re-verifies hashes."""
    judge_dir = Path(judge_dir)
    hashes = verify_frozen(judge_dir)
    sys.dont_write_bytecode = True
    module_tag = hashlib.sha256(str(judge_dir.resolve()).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(f"_foundry_frozen_{module_tag}", judge_dir / name)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load judge module from {judge_dir / name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    raw = module.judge

    def judge(*args: Any, **kwargs: Any) -> Any:
        verify_frozen(judge_dir)
        return raw(*args, **kwargs)

    return judge, hashes
