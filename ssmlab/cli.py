"""Top-level CLI for launching configured experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import ConfigError, load_lab_config, resolve_invocation
from .executor import ExecutionError, execute_invocation


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ssmlab",
        description="Run named model configurations from ssmlab.yaml on local or SSH targets.",
    )
    subparsers = parser.add_subparsers(dest="task", required=True)
    _add_task_parser(subparsers, "pretrain", "Run the model's pretrain task.")
    _add_task_parser(subparsers, "train", "Run the model's train task.")
    _add_task_parser(subparsers, "infer", "Run the model's infer task.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = Path.cwd()

    try:
        config = load_lab_config(repo_root, args.config)
        target, invocation = resolve_invocation(
            config,
            model_name=args.model,
            task_name=args.task,
            target_name=args.target,
            extra_args=_normalize_extra_args(args.extra_args),
        )
        exit_code = execute_invocation(target, invocation, repo_root=repo_root, dry_run=args.dry_run)
    except (ConfigError, ExecutionError) as exc:
        parser.exit(status=2, message=f"error: {exc}\n")

    raise SystemExit(exit_code)


def _add_task_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser], name: str, help_text: str) -> None:
    parser = subparsers.add_parser(name, help=help_text)
    parser.add_argument("--model", required=True, help="Model name from ssmlab.yaml.")
    parser.add_argument("--target", required=True, help="Target name from ssmlab.yaml.")
    parser.add_argument("--config", default=None, help="Optional path to a YAML config file.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved commands without executing them.")
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments appended after '--'. Example: ssmlab pretrain ... -- --log-every 10",
    )


def _normalize_extra_args(extra_args: list[str]) -> list[str]:
    if extra_args and extra_args[0] == "--":
        return extra_args[1:]
    return extra_args


if __name__ == "__main__":
    main(sys.argv[1:])
