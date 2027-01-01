"""Run a local example without calling an agent or network service."""
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess
import sys
import uuid

root = Path(__file__).resolve().parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
output = root / "runs" / ("smoke-" + stamp + "-" + uuid.uuid4().hex[:6])
output.mkdir(parents=True)
subprocess.run([sys.executable, "-m", "asset_loop", "eval", "--generator",
                str(root / "examples" / "mug.py"), "--profile", "handled_vessel", "--count", "3", "--out", str(output)],
               cwd=root, check=True)
report = json.loads((output / "feedback.json").read_text(encoding="utf8"))
for row in json.loads((output / "results.json").read_text(encoding="utf8")):
    if row["passed"]:
        for value in (row["scene"], row["asset"], row["usd"]["path"]):
            if Path(value).is_absolute() or chr(92) in value or not (output / value).is_file():
                raise RuntimeError(f"Invalid portable result path {value}")
print(f"{report['passed']}/{report['total']} passed: {output}")
raise SystemExit(0 if report["passed"] == report["total"] else 1)
