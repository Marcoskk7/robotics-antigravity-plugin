import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .router import BACKENDS
from .review import MODES
RENDER_BACKENDS = ("mujoco", "dual")


class CliError(Exception):
    def __init__(self, error_type, message, code=1):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.code = code


class _Help(Exception):
    def __init__(self, text):
        super().__init__(text)
        self.text = text


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError("usage_error", message, 2)

    def print_help(self, file=None):
        raise _Help(self.format_help())

    def exit(self, status=0, message=None):
        if status:
            raise CliError("usage_error", (message or "").strip() or "invalid arguments", 2)
        raise _Help(self.format_help())


def _emit(payload):
    sys.stdout.write(json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()


def _positive_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}")
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be positive: {value}")
    return number


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("invalid_artifact", f"cannot read {path}: {exc}")


def _prepare_out(out, require_empty):
    out = out.resolve()
    if out.exists() and not out.is_dir():
        raise CliError("invalid_output", f"output path is not a directory: {out}")
    if require_empty and out.is_dir() and any(out.iterdir()):
        raise CliError("output_not_empty", f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def cmd_inspect(args):
    from .router import inspect_environment

    with contextlib.redirect_stdout(sys.stderr):
        info = inspect_environment()
    if not isinstance(info, dict):
        raise CliError("internal_error", "inspect_environment did not return a dict")
    result = {"ok": True}
    result.update(info)
    result.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL"))
    return result


def cmd_fetch_refs(args):
    from .research import collect

    queries = [query.strip() for query in args.queries.split(",") if query.strip()]
    if not queries:
        raise CliError("usage_error", "--queries must contain at least one query", 2)
    out = _prepare_out(args.out, require_empty=True)
    with contextlib.redirect_stdout(sys.stderr):
        records = collect(queries, out, args.count)
    index_path = out / "index.json"
    index = _read_json(index_path)
    index.update(category=args.category, queries=queries, count=len(records))
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    if not records:
        raise CliError("no_references", f"No licensed images found. See {index_path}")
    return {
        "ok": True,
        "category": args.category,
        "count": len(records),
        "out": str(out),
        "index_path": str(index_path),
        "files": [str(record["file"]) for record in records],
    }


def _run_worker(args, command):
    if command == "export" and args.backend == "geometry_only":
        raise CliError("usage_error", "geometry_only backend is only supported for eval", 2)
    if getattr(args, "multiview", False) and args.backend not in RENDER_BACKENDS:
        raise CliError("usage_error", "--multiview needs mujoco or dual", 2)
    for entry in args.probes.split(",") if args.probes else ():
        if entry.partition(":")[0] not in {"cavity", "through_hole", "part_attachment"}:
            raise CliError("usage_error", f"Unknown probe {entry}", 2)
    poses = getattr(args, "joint_poses", None)
    if poses is not None:
        if args.backend not in RENDER_BACKENDS:
            raise CliError("usage_error", "--joint-poses requires mujoco or dual", 2)
        try:
            values = [float(v) for v in poses.split(",")]
            if not all(0 <= v <= 1 for v in values) or len(set(values)) != len(values):
                raise ValueError
        except ValueError:
            raise CliError("usage_error", "Expected unique joint fractions in [0, 1]", 2)
    generator = args.generator.resolve()
    if not generator.is_file():
        raise CliError("generator_not_found", f"generator not found: {generator}")
    out = _prepare_out(args.out, require_empty=True)

    env = os.environ.copy()
    package_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
    cmd = [
        sys.executable, "-m", "asset_loop.runner", args.backend, str(generator),
        str(args.count), str(out), str(args.seed_start), command,
        args.profile, args.probes, str(int(getattr(args, "multiview", False))),
    ]
    if args.task_probes is not None:
        cmd.extend(["--task-probes", str(args.task_probes.resolve())])
    if args.category_probes is not None:
        cmd.extend(["--category-probes", str(args.category_probes.resolve())])
    cmd.extend(["--mode", args.mode, "--sampling", args.sampling])
    if args.reference_plan:
        cmd.extend(["--reference-plan", str(args.reference_plan.resolve())])
    if poses:
        cmd.extend(["--joint-poses", poses])
    if getattr(args, "diversity", False):
        cmd.extend(["--diversity", "1"])
    try:
        proc = subprocess.run(cmd, stdout=sys.stderr, env=env)
    except OSError as exc:
        raise CliError("worker_launch_failed", str(exc))

    error_path = out / "error.json"
    if proc.returncode != 0 or error_path.exists():
        if error_path.exists():
            error = _read_json(error_path)
            raise CliError(
                str(error.get("error_type", "worker_error")),
                str(error.get("message", "worker failed")),
            )
        raise CliError("worker_failed", f"worker exited with code {proc.returncode}")

    feedback_path = out / "feedback.json"
    if not feedback_path.is_file():
        raise CliError("missing_artifact", f"missing {feedback_path}")
    feedback = _read_json(feedback_path)
    result = {
        "ok": True,
        "backend": args.backend,
        "sampling": args.sampling,
        "mode": feedback.get("mode", args.mode),
        "passed": feedback.get("passed"),
        "total": feedback.get("total"),
        "checks": feedback.get("checks"),
        "feedback_path": str(feedback_path),
        "top_failures": feedback.get("top_failures", []),
    }
    if "population_checks" in feedback:
        result["population_checks"] = feedback["population_checks"]
        result["population_passed"] = feedback["population_passed"]
    if "task_checks" in feedback:
        result["task_checks"] = {k: feedback["task_checks"][k] for k in ("passed", "total")}
    if "category_checks" in feedback:
        result["category_checks"] = {k: feedback["category_checks"][k] for k in ("passed", "total")}
        result["generic_passed"] = feedback.get("generic_passed")
    return out, result


def cmd_eval(args):
    out, result = _run_worker(args, "eval")
    results_path = out / "results.json"
    if not results_path.is_file():
        raise CliError("missing_artifact", f"missing {results_path}")
    overview_path = None
    if args.backend in RENDER_BACKENDS:
        overview = out / "overview.jpg"
        if not overview.is_file():
            raise CliError("missing_artifact", f"missing {overview}")
        overview_path = str(overview)
    result["review_path"] = str(out / "review.json")
    result["results_path"] = str(results_path)
    result["overview_path"] = overview_path
    return result


def cmd_export(args):
    out, result = _run_worker(args, "export")
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raise CliError("missing_artifact", f"missing {manifest_path}")
    result["manifest_path"] = str(manifest_path)
    result["overview_path"] = None
    return result


def build_parser():
    parser = _Parser(prog="asset-loop", description="Asset loop CLI (JSON output).")
    sub = parser.add_subparsers(dest="command", parser_class=_Parser)

    p_inspect = sub.add_parser("inspect", help="Report backends, dependencies and MUJOCO_GL.")
    p_inspect.set_defaults(func=cmd_inspect)

    p_fetch = sub.add_parser("fetch-refs", help="Collect reference images.")
    p_fetch.add_argument("--category", required=True)
    p_fetch.add_argument("--queries", required=True, help="Comma-separated queries.")
    p_fetch.add_argument("--count", type=_positive_int, required=True)
    p_fetch.add_argument("--out", type=Path, required=True)
    p_fetch.set_defaults(func=cmd_fetch_refs)

    for name, func, help_text in (
        ("eval", cmd_eval, "Generate and evaluate assets."),
        ("export", cmd_export, "Generate and export assets."),
    ):
        p_run = sub.add_parser(name, help=help_text)
        p_run.add_argument("--generator", type=Path, required=True)
        p_run.add_argument("--backend", choices=BACKENDS, default="dual")
        p_run.add_argument("--count", type=_positive_int, required=True)
        p_run.add_argument("--out", type=Path, required=True)
        p_run.add_argument("--seed-start", type=int, default=311)
        p_run.add_argument("--profile", choices=("rigid_general", "open_vessel", "handled_vessel"),
                           default="rigid_general")
        p_run.add_argument("--task-probes", type=Path, help="Optional trusted Python module with check(sample)")
        p_run.add_argument("--category-probes", type=Path,
                           help="Optional trusted Python module with check(sample); failures block passed and export")
        p_run.add_argument("--mode", choices=MODES, default="standard",
                           help="standard (default) or enhanced; enhanced critics run on the host, no LLM in the worker")
        p_run.add_argument("--reference-plan", type=Path, help="JSON sources and feature predicates")
        p_run.add_argument("--sampling", choices=("random", "boundary", "stratified", "pairwise"), default="random")
        p_run.add_argument("--probes", default="", help="Comma-separated probe[:part] entries")
        if name == "eval":
            p_run.add_argument("--joint-poses", help="Comma-separated normalized joint fractions, e.g. 0,0.5,1")
            p_run.add_argument("--diversity", action="store_true", help="Compare passing zero-pose shapes")
            p_run.add_argument("--multiview", action="store_true")
        p_run.set_defaults(func=func)
    return parser


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if not getattr(args, "func", None):
            raise _Help(parser.format_help())
        _emit(args.func(args))
        return 0
    except _Help as help_request:
        _emit({"ok": True, "help": help_request.text})
        return 0
    except CliError as exc:
        _emit({"ok": False, "error_type": exc.error_type, "message": exc.message})
        return exc.code
    except KeyboardInterrupt:
        _emit({"ok": False, "error_type": "interrupted", "message": "interrupted"})
        return 130
    except Exception as exc:
        _emit({"ok": False, "error_type": type(exc).__name__, "message": str(exc)})
        return 1


if __name__ == "__main__":
    sys.exit(main())
