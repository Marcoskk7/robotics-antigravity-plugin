"""谓词库骨架测试（占位）。

只检查注册表、签名、文档与未实现占位，不假定任何谓词语义或阈值。
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predicates import PREDICATES

CANDIDATE_NAMES = {"lifted", "in_region", "inside", "grasped", "contact"}


def test_registry_lists_candidate_predicates():
    assert set(PREDICATES) == CANDIDATE_NAMES
    assert all(callable(function) for function in PREDICATES.values())


def test_predicates_have_signature_and_docstring():
    for name, function in PREDICATES.items():
        signature = inspect.signature(function)
        parameters = list(signature.parameters.values())
        assert [p.name for p in parameters[:2]] == ["episode_arrays", "scene"], name
        assert any(p.kind is p.KEYWORD_ONLY for p in parameters), name
        docstring = function.__doc__
        assert docstring, name
        assert "状态字段" in docstring and "边界" in docstring, name


def _stub_call_arguments(function):
    signature = inspect.signature(function)
    positionals = [
        {} for p in signature.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    keywords = {
        p.name: 0.0 for p in signature.parameters.values()
        if p.kind is p.KEYWORD_ONLY
    }
    return positionals, keywords


# TODO(user): 用户填写谓词后请替换/删除该占位测试。
@pytest.mark.parametrize("name", sorted(CANDIDATE_NAMES))
def test_unfilled_predicate_raises_not_implemented(name):
    function = PREDICATES[name]
    positionals, keywords = _stub_call_arguments(function)
    with pytest.raises(NotImplementedError, match=r"TODO\(user\)"):
        function(*positionals, **keywords)
