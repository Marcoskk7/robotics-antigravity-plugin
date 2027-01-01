from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


@dataclass
class Sample:
    generator: ModuleType
    root: Path
    backend: str
    row: dict
    render: bool
    profile: str = "rigid_general"
    probes: tuple = ()
    multiview: bool = False
    parts: dict = None
    finishes: dict = None
    sites: dict = None
    props: dict = None
    hulls: list = None
    meta: dict = None
    model: object = None
    joints: list = None
    links: dict = None
    owners: dict = None
    link_props: dict = None
    parameters: dict = None
    joint_poses: tuple = ()
    mass_parts: dict = None
    collision_parts: dict = None

    @property
    def directory(self):
        return self.root / "models" / self.row["group"] / self.row["id"]

    def relative(self, path):
        return path.relative_to(self.root).as_posix()


class BackendAdapter(ABC):
    checks: tuple[str, ...]

    @abstractmethod
    def evaluate(self, sample: Sample) -> None:
        """Record the checks and artifacts for one sample."""
