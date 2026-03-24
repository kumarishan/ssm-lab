"""Command execution helpers for local and SSH targets."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys

from .config import CommandInvocation, Invocation, ModuleInvocation, TargetConfig


class ExecutionError(RuntimeError):
    """Raised when a configured target cannot be executed."""


def execute_invocation(target: TargetConfig, invocation: Invocation, repo_root: Path, dry_run: bool = False) -> int:
    if target.kind == "local":
        command = _build_local_command(target, invocation)
        return _run_command(command, cwd=repo_root, dry_run=dry_run)

    if target.kind == "ssh":
        return _execute_remote(target, invocation, repo_root, dry_run=dry_run)

    raise ExecutionError(f"Unsupported target kind '{target.kind}'.")


def _build_local_command(target: TargetConfig, invocation: Invocation) -> list[str]:
    python_executable = target.python or sys.executable
    if isinstance(invocation, ModuleInvocation):
        return [python_executable, "-m", invocation.module, *invocation.args]
    return _replace_python_placeholder(list(invocation.argv), python_executable)


def _execute_remote(target: TargetConfig, invocation: Invocation, repo_root: Path, dry_run: bool) -> int:
    if not target.host:
        raise ExecutionError(f"SSH target '{target.name}' is missing 'host'.")

    ssh_base = _build_ssh_base(target)
    if target.sync:
        mkdir_cmd = ssh_base + [_remote_shell_command(f"mkdir -p {shlex.quote(target.remote_dir)}")]
        status = _run_command(mkdir_cmd, dry_run=dry_run)
        if status != 0:
            return status

        rsync_transport = shlex.join(_build_ssh_transport(target))
        rsync_cmd = [
            "rsync",
            *target.rsync_options,
            *[f"--exclude={pattern}" for pattern in target.rsync_excludes],
            "-e",
            rsync_transport,
            f"{repo_root}/",
            f"{target.host}:{target.remote_dir}/",
        ]
        status = _run_command(rsync_cmd, dry_run=dry_run)
        if status != 0:
            return status

    payload = json.dumps(invocation.to_payload())
    bootstrap_parts = [
        shlex.quote(target.bootstrap_python or target.python_bin or "python3"),
        "-m",
        "ssmlab.remote_bootstrap",
        "--command-json",
        shlex.quote(payload),
        "--venv-dir",
        shlex.quote(target.venv_dir),
        "--log-file",
        shlex.quote(target.log_file),
        "--pid-file",
        shlex.quote(target.pid_file),
        "--torch-spec",
        shlex.quote(target.torch_spec),
    ]
    if target.python_bin:
        bootstrap_parts.extend(("--python-bin", shlex.quote(target.python_bin)))
    if target.device:
        bootstrap_parts.extend(("--device", shlex.quote(target.device)))
    if target.torch_index_url:
        bootstrap_parts.extend(("--torch-index-url", shlex.quote(target.torch_index_url)))
    bootstrap_parts.append("--detach" if target.detach else "--no-detach")

    remote_command = (
        "source ~/.bashrc >/dev/null 2>&1 || true; "
        f"cd {shlex.quote(target.remote_dir)} && "
        + " ".join(bootstrap_parts)
    )
    ssh_cmd = ssh_base + [_remote_shell_command(remote_command)]
    return _run_command(ssh_cmd, dry_run=dry_run)


def _run_command(command: list[str], cwd: Path | None = None, dry_run: bool = False) -> int:
    if dry_run:
        printable = shlex.join(command)
        if cwd is not None:
            print(f"(cd {shlex.quote(str(cwd))} && {printable})")
        else:
            print(printable)
        return 0

    try:
        completed = subprocess.run(command, cwd=cwd, check=False)
    except FileNotFoundError as exc:
        raise ExecutionError(f"Required executable '{exc.filename}' was not found.") from exc
    return completed.returncode


def _build_ssh_base(target: TargetConfig) -> list[str]:
    return ["ssh", *_build_ssh_transport(target)[1:], target.host]


def _build_ssh_transport(target: TargetConfig) -> list[str]:
    transport = ["ssh"]
    if target.port is not None:
        transport.extend(("-p", str(target.port)))
    transport.extend(target.ssh_options)
    return transport


def _remote_shell_command(command: str) -> str:
    return f"bash -lc {shlex.quote(command)}"


def _replace_python_placeholder(argv: list[str], python_executable: str) -> list[str]:
    if argv and argv[0] == "@python":
        argv[0] = python_executable
    return argv
