"""Tests for appearance (HDRI environment) diversity sampling."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import appearance

HDRI_DIR = HERE.parents[4] / "assets" / "hdri"


def test_sample_is_deterministic_and_json_serializable():
    first = appearance.sample(5, 0, {})
    again = appearance.sample(5, 0, {})
    assert first == again
    assert first == appearance.sample(5, 0, None)
    assert first["kind"] == "appearance"
    assert first["hdri"] in appearance.CATALOG
    base = appearance.CATALOG[first["hdri"]]
    assert isinstance(first["strength"], float) and first["strength"] > 0
    assert isinstance(first["exposure"], float)
    assert isinstance(first["rotation_deg"], float) and 0.0 <= first["rotation_deg"] <= 360.0
    assert first["strength"] == pytest.approx(base["strength"], rel=0.2)
    assert json.loads(json.dumps(first)) == first

    assert appearance.sample(6, 0, {}) != first
    assert appearance.sample(5, 1, {}) != first


def test_sample_respects_config_ranges_and_pool():
    config = {
        "hdris": ["small_workshop_1k.hdr"],
        "strength_scale_range": [0.5, 0.6],
        "exposure_offset_range": [0.2, 0.3],
        "rotation_range_deg": [10.0, 20.0],
    }
    hard_coded = {
        "strength_scale_range": (0.5, 0.6),
        "exposure_offset_range": (-0.1, -0.05),
        "rotation_range_deg": (45.0, 45.0),
    }
    base = appearance.CATALOG["small_workshop_1k.hdr"]
    for seed in range(12):
        variant = appearance.sample(seed, 0, config)
        assert variant["hdri"] == "small_workshop_1k.hdr"
        assert base["strength"] * 0.5 <= variant["strength"] <= base["strength"] * 0.6
        assert base["exposure"] + 0.2 <= variant["exposure"] <= base["exposure"] + 0.3
        assert 10.0 <= variant["rotation_deg"] <= 20.0
        fixed = appearance.sample(seed, 0, hard_coded)
        assert fixed["rotation_deg"] == 45.0
        fixed_base = appearance.CATALOG[fixed["hdri"]]["exposure"]
        assert fixed_base - 0.1 <= fixed["exposure"] <= fixed_base - 0.05


def test_default_pool_covers_multiple_hdris():
    hdris = {appearance.sample(seed, 0, {})["hdri"] for seed in range(60)}
    assert hdris <= set(appearance.CATALOG)
    assert len(hdris) >= 6


def test_config_validation():
    with pytest.raises(TypeError):
        appearance.sample(0, 0, [("hdris", ["kiara_interior_1k.hdr"])])
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"bogus": 1})
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"hdris": []})
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"hdris": "kiara_interior_1k.hdr"})
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"hdris": ["nope_1k.hdr"]})
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"strength_scale_range": [0.0, 1.0]})
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"rotation_range_deg": [10.0]})
    with pytest.raises(ValueError):
        appearance.sample(0, 0, {"exposure_offset_range": [0.5, -0.5]})


def test_catalog_matches_assets_and_provenance():
    asset_meta = json.loads((HDRI_DIR / "provenance.json").read_text(encoding="utf-8"))
    assert set(appearance.CATALOG) == set(asset_meta["files"])
    for name, expected in asset_meta["files"].items():
        digest = hashlib.sha256((HDRI_DIR / name).read_bytes()).hexdigest()
        assert digest == expected, name
