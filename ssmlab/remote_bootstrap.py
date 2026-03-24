"""Remote bootstrap runner used by SSH targets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap a remote ssmlab execution environment.")
    parser.add_argument("--command-json", required=True, help="Serialized command payload.")
    parser.add_argument("--python-bin", default="", help="Preferred base Python interpreter for the remote venv.")
    parser.add_argument("--venv-dir", default=".venv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-file", default="runs/remote-gpu.log")
    parser.add_argument("--pid-file", default="runs/remote-gpu.pid")
    parser.add_argument("--torch-spec", default="torch==2.6.0")
    parser.add_argument("--torch-index-url", default="")
    parser.add_argument("--detach", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bootstrap-child", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    repo_root = Path.cwd()
    command_payload = json.loads(args.command_json)

    if args.detach and not args.bootstrap_child:
        launch_detached(args, repo_root)
        return

    python_bin = choose_python_bin(args.python_bin)
    log(f"Using Python interpreter: {python_bin}")
    ensure_pip(python_bin)

    venv_dir = repo_root / args.venv_dir
    base_python_path = real_python_path(python_bin)
    ensure_venv(venv_dir, python_bin, base_python_path)
    venv_python = str(venv_dir / "bin" / "python")

    log(f"Upgrading pip inside {venv_dir}")
    run_checked([venv_python, "-m", "pip", "install", "--upgrade", "pip"])

    if not python_import_works(venv_python, "torch"):
        torch_index_url = args.torch_index_url or detect_torch_index_url()
        log(f"Installing {args.torch_spec} from {torch_index_url}")
        run_checked(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                args.torch_spec,
                "--index-url",
                torch_index_url,
                "--extra-index-url",
                "https://pypi.org/simple",
            ]
        )

    log("Installing runtime Python dependencies")
    run_checked([venv_python, "-m", "pip", "install", "--upgrade", "numpy>=1.26", "datasets>=2.19", "pyyaml>=6.0"])
    run_checked([venv_python, "-m", "pip", "install", "-e", ".", "--no-deps"])

    if shutil.which("nvidia-smi"):
        log("Detected NVIDIA GPU:")
        run_checked(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])

    validate_cuda(venv_python, args.device)
    exec_command(repo_root, venv_dir, venv_python, command_payload)


def launch_detached(args: argparse.Namespace, repo_root: Path) -> None:
    log_file = repo_root / args.log_file
    pid_file = repo_root / args.pid_file
    log_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)

    child_command = [
        sys.executable,
        "-m",
        "ssmlab.remote_bootstrap",
        "--command-json",
        args.command_json,
        "--venv-dir",
        args.venv_dir,
        "--device",
        args.device,
        "--log-file",
        args.log_file,
        "--pid-file",
        args.pid_file,
        "--torch-spec",
        args.torch_spec,
        "--no-detach",
        "--bootstrap-child",
    ]
    if args.python_bin:
        child_command.extend(("--python-bin", args.python_bin))
    if args.torch_index_url:
        child_command.extend(("--torch-index-url", args.torch_index_url))

    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp()}] Starting detached remote bootstrap.\n")
        handle.flush()
        process = subprocess.Popen(
            child_command,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    pid_file.write_text(f"{process.pid}\n", encoding="utf-8")
    print(f"Starting detached run. Log: {args.log_file}")
    print(f"PID: {process.pid}")
    print(f"PID file: {args.pid_file}")
    print(f"Use 'tail -f {args.log_file}' to watch bootstrap and training progress.")


def choose_python_bin(preferred: str) -> str:
    if preferred:
        return resolve_python_candidate(preferred)

    candidates = ("/opt/conda/bin/python", "/usr/local/bin/python", "python", "python3")
    for candidate in candidates:
        resolved = shutil.which(candidate) or candidate
        if not os.path.exists(resolved) and not shutil.which(candidate):
            continue
        if python_import_works(resolved, "torch") and pip_available(resolved):
            return resolved

    for candidate in candidates:
        resolved = shutil.which(candidate) or candidate
        if os.path.exists(resolved) or shutil.which(candidate):
            return resolved

    raise SystemExit("A usable Python interpreter was not found on the remote machine.")


def resolve_python_candidate(candidate: str) -> str:
    resolved = shutil.which(candidate)
    if resolved:
        return resolved
    if os.path.exists(candidate):
        return candidate
    raise SystemExit(f"Configured Python interpreter '{candidate}' was not found on the remote machine.")


def ensure_pip(python_bin: str) -> None:
    if pip_available(python_bin):
        return
    result = subprocess.run([python_bin, "-m", "ensurepip", "--upgrade"], check=False)
    if result.returncode != 0 or not pip_available(python_bin):
        raise SystemExit(f"{python_bin} -m pip must be available on the remote machine.")


def pip_available(python_bin: str) -> bool:
    return subprocess.run([python_bin, "-m", "pip", "--version"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def real_python_path(python_bin: str) -> str:
    result = subprocess.run(
        [python_bin, "-c", "import os, sys; print(os.path.realpath(sys.executable))"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def ensure_venv(venv_dir: Path, python_bin: str, base_python_path: str) -> None:
    marker = venv_dir / ".base-python"
    venv_python = venv_dir / "bin" / "python"

    recreate = False
    if not venv_dir.exists():
        recreate = True
    elif not venv_python.exists():
        recreate = True
    elif marker.exists() and marker.read_text(encoding="utf-8").strip() != base_python_path:
        print("Recreating virtualenv because the base Python interpreter changed.", flush=True)
        recreate = True
    elif python_import_works(python_bin, "torch") and not python_import_works(str(venv_python), "torch"):
        print(f"Recreating virtualenv to inherit torch from {python_bin}.", flush=True)
        recreate = True

    if recreate:
        recreate_venv(venv_dir, python_bin, base_python_path)


def recreate_venv(venv_dir: Path, python_bin: str, base_python_path: str) -> None:
    log(f"Creating virtualenv at {venv_dir}")
    shutil.rmtree(venv_dir, ignore_errors=True)
    run_checked([python_bin, "-m", "venv", str(venv_dir), "--system-site-packages"])
    (venv_dir / ".base-python").write_text(f"{base_python_path}\n", encoding="utf-8")


def detect_torch_index_url() -> str:
    if not shutil.which("nvidia-smi"):
        return "https://download.pytorch.org/whl/cu124"

    result = subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True)
    match = re.search(r"CUDA Version: ([0-9]+)\.([0-9]+)", result.stdout + result.stderr)
    if not match:
        return "https://download.pytorch.org/whl/cu124"

    major = int(match.group(1))
    minor = int(match.group(2))
    if major > 12 or (major == 12 and minor >= 6):
        return "https://download.pytorch.org/whl/cu126"
    if major == 12 and minor >= 4:
        return "https://download.pytorch.org/whl/cu124"
    return "https://download.pytorch.org/whl/cu118"


def validate_cuda(venv_python: str, device: str) -> None:
    log("Validating CUDA availability in Python")
    validation_code = """
import sys
import torch

device = sys.argv[1]
print(f"torch={torch.__version__}")
print(f"cuda_build={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")

if device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit(
        "CUDA is not available in Python. Use a Vast PyTorch image or install a CUDA-enabled torch build."
    )
"""
    run_checked([venv_python, "-c", validation_code, device])


def exec_command(repo_root: Path, venv_dir: Path, venv_python: str, payload: dict[str, object]) -> None:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PATH"] = f"{venv_dir / 'bin'}:{env.get('PATH', '')}"

    kind = payload.get("kind")
    if kind == "module":
        module = payload.get("module")
        args = payload.get("args", [])
        if not isinstance(module, str) or not isinstance(args, list):
            raise SystemExit("Invalid module payload passed to remote bootstrap.")
        command = [venv_python, "-m", module, *[str(arg) for arg in args]]
    elif kind == "command":
        argv = payload.get("argv", [])
        if not isinstance(argv, list) or not argv:
            raise SystemExit("Invalid command payload passed to remote bootstrap.")
        command = [str(arg) for arg in argv]
        if command[0] == "@python":
            command[0] = venv_python
    else:
        raise SystemExit(f"Unsupported payload kind '{kind}'.")

    log(f"Running command: {' '.join(command)}")
    os.execvpe(command[0], command, env | {"PWD": str(repo_root)})


def python_import_works(python_bin: str, module_name: str) -> bool:
    return subprocess.run(
        [python_bin, "-c", f"import {module_name}"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def run_checked(command: list[str]) -> None:
    subprocess.run(command, check=True)


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
