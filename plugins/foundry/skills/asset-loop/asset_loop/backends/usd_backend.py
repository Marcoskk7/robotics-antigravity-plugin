from .. import probes, usd_export
from ..mass import principal
from .base import BackendAdapter


class UsdBackend(BackendAdapter):
    checks = ("usd", "usd_probes")

    def evaluate(self, sample):
        row = sample.row
        names = sample.meta["part_ids"]
        props = sample.props
        path, count = usd_export.write_asset(
            sample.directory / "asset.usdc",
            {names[k]: v for k, v in sample.parts.items()},
            {names[k]: v for k, v in sample.finishes.items()},
            [(names[k], v) for k, v in sample.hulls],
            props["mass"], props["center_mass"], *principal(props), sample=sample)
        row["usd"] = usd_export.validate(path, props, sample=sample)
        row["usd"]["path"] = sample.relative(path)
        row["usd"]["pass_"] &= count == len(sample.hulls)
        # Recheck the exact local hull inputs without relying on the MJCF.
        model, sample.model = sample.model, None
        try:
            row["usd_probes"] = probes.evaluate(sample)
        finally:
            sample.model = model
