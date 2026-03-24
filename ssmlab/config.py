"""Configuration loading and task resolution for the ssmlab CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_FILES = ("ssmlab.yaml", "ssmlab.yml")
DEFAULT_SSH_OPTIONS = ("-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=120")
DEFAULT_RSYNC_OPTIONS = ("-az",)
DEFAULT_RSYNC_EXCLUDES = (
    ".git/",
    ".venv/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "runs/",
    "*.pyc",
)
BOOLEAN_OPTIONAL_FLAGS = {"pin-memory", "tf32"}


class ConfigError(ValueError):
    """Raised when the YAML config is missing or malformed."""


@dataclass(frozen=True)
class TaskConfig:
    module: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    command: tuple[str, ...] | None = None
    data_source: str = ""
    include_model_args: bool = True


@dataclass(frozen=True)
class DataSourceConfig:
    name: str
    kind: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    shared_args: dict[str, Any]
    tasks: dict[str, TaskConfig]


@dataclass(frozen=True)
class TargetConfig:
    name: str
    kind: str
    host: str = ""
    port: int | None = None
    python: str = ""
    bootstrap_python: str = "python3"
    python_bin: str = ""
    remote_dir: str = "/workspace/ssm"
    venv_dir: str = ".venv"
    device: str = ""
    detach: bool = True
    log_file: str = "runs/remote-gpu.log"
    pid_file: str = "runs/remote-gpu.pid"
    torch_spec: str = "torch==2.6.0"
    torch_index_url: str = ""
    sync: bool = True
    ssh_options: tuple[str, ...] = DEFAULT_SSH_OPTIONS
    rsync_options: tuple[str, ...] = DEFAULT_RSYNC_OPTIONS
    rsync_excludes: tuple[str, ...] = DEFAULT_RSYNC_EXCLUDES


@dataclass(frozen=True)
class ModuleInvocation:
    module: str
    args: tuple[str, ...]

    @property
    def kind(self) -> str:
        return "module"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "module": self.module, "args": list(self.args)}


@dataclass(frozen=True)
class CommandInvocation:
    argv: tuple[str, ...]

    @property
    def kind(self) -> str:
        return "command"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "argv": list(self.argv)}


Invocation = ModuleInvocation | CommandInvocation


@dataclass(frozen=True)
class LabConfig:
    path: Path
    models: dict[str, ModelConfig]
    data_sources: dict[str, DataSourceConfig]
    targets: dict[str, TargetConfig]


def find_default_config(repo_root: Path) -> Path:
    for candidate in DEFAULT_CONFIG_FILES:
        path = repo_root / candidate
        if path.exists():
            return path
    raise ConfigError(
        "No ssmlab config file found. Create ssmlab.yaml in the repository root "
        "or pass --config."
    )


def load_lab_config(repo_root: Path, config_path: str | Path | None = None) -> LabConfig:
    path = Path(config_path).expanduser() if config_path is not None else find_default_config(repo_root)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file '{path}' was not found.") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file '{path}' is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a top-level mapping.")

    models_raw = raw.get("models")
    if not isinstance(models_raw, dict) or not models_raw:
        raise ConfigError(f"{path} must define at least one model under 'models'.")

    data_sources_raw = raw.get("data_sources", {})
    if not isinstance(data_sources_raw, dict):
        raise ConfigError(f"{path} must use a mapping for 'data_sources'.")

    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, dict) or not targets_raw:
        raise ConfigError(f"{path} must define at least one target under 'targets'.")

    models = {name: _parse_model(name, value, path) for name, value in models_raw.items()}
    data_sources = {name: _parse_data_source(name, value, path) for name, value in data_sources_raw.items()}
    targets = {name: _parse_target(name, value, path) for name, value in targets_raw.items()}
    return LabConfig(path=path, models=models, data_sources=data_sources, targets=targets)


def resolve_invocation(config: LabConfig, model_name: str, task_name: str, target_name: str, extra_args: list[str]) -> tuple[TargetConfig, Invocation]:
    model = _lookup(config.models, model_name, "model")
    target = _lookup(config.targets, target_name, "target")
    task = _lookup(model.tasks, task_name, f"task for model '{model_name}'")
    data_source_args = _resolve_data_source_args(config, task_name, task)

    if task.module:
        merged_args: dict[str, Any] = {}
        if task.include_model_args:
            merged_args.update(model.shared_args)
        merged_args.update(data_source_args)
        merged_args.update(task.args)
        if target.device and "device" not in merged_args and "device" not in task.args:
            merged_args["device"] = target.device
        return (target, ModuleInvocation(module=task.module, args=tuple(_build_arg_tokens(merged_args) + extra_args)))

    if task.data_source:
        raise ConfigError(
            f"Task '{task_name}' for model '{model_name}' references data source '{task.data_source}', "
            "but data sources are currently only supported for module tasks."
        )
    command = list(task.command or ())
    if not command:
        raise ConfigError(f"Task '{task_name}' for model '{model_name}' resolved to an empty command.")
    return (target, CommandInvocation(argv=tuple(command + extra_args)))


def _lookup(items: dict[str, Any], name: str, item_kind: str) -> Any:
    try:
        return items[name]
    except KeyError as exc:
        available = ", ".join(sorted(items))
        raise ConfigError(f"Unknown {item_kind} '{name}'. Available: {available}") from exc


def _parse_model(name: str, raw: Any, path: Path) -> ModelConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"Model '{name}' in {path} must be a mapping.")

    shared_args = raw.get("shared_args", {})
    if not isinstance(shared_args, dict):
        raise ConfigError(f"Model '{name}' in {path} must use a mapping for 'shared_args'.")

    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, dict) or not tasks_raw:
        raise ConfigError(f"Model '{name}' in {path} must define at least one task under 'tasks'.")

    tasks = {task_name: _parse_task(name, task_name, value, path) for task_name, value in tasks_raw.items()}
    return ModelConfig(name=name, shared_args=dict(shared_args), tasks=tasks)


def _parse_task(model_name: str, task_name: str, raw: Any, path: Path) -> TaskConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"Task '{task_name}' for model '{model_name}' in {path} must be a mapping.")

    module = raw.get("module")
    command = raw.get("command")
    if bool(module) == bool(command):
        raise ConfigError(
            f"Task '{task_name}' for model '{model_name}' in {path} must define exactly one of 'module' or 'command'."
        )

    args = raw.get("args", {})
    if not isinstance(args, dict):
        raise ConfigError(f"Task '{task_name}' for model '{model_name}' in {path} must use a mapping for 'args'.")
    data_source = raw.get("data_source", "")
    if data_source and not isinstance(data_source, str):
        raise ConfigError(
            f"Task '{task_name}' for model '{model_name}' in {path} must use a string for 'data_source'."
        )
    include_model_args = raw.get("include_model_args", True)
    if not isinstance(include_model_args, bool):
        raise ConfigError(
            f"Task '{task_name}' for model '{model_name}' in {path} must use a boolean for 'include_model_args'."
        )

    if module:
        if not isinstance(module, str):
            raise ConfigError(f"Task '{task_name}' for model '{model_name}' in {path} must use a string for 'module'.")
        return TaskConfig(
            module=module,
            args=dict(args),
            data_source=data_source,
            include_model_args=include_model_args,
        )

    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        raise ConfigError(
            f"Task '{task_name}' for model '{model_name}' in {path} must use a string list for 'command'."
        )
    return TaskConfig(
        args=dict(args),
        command=tuple(command),
        data_source=data_source,
        include_model_args=include_model_args,
    )


def _parse_data_source(name: str, raw: Any, path: Path) -> DataSourceConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"Data source '{name}' in {path} must be a mapping.")

    kind = raw.get("kind", "")
    if not isinstance(kind, str) or not kind:
        raise ConfigError(f"Data source '{name}' in {path} must define a non-empty string 'kind'.")

    args = raw.get("args", {})
    if not isinstance(args, dict):
        raise ConfigError(f"Data source '{name}' in {path} must use a mapping for 'args'.")

    return DataSourceConfig(name=name, kind=kind, args=dict(args))


def _parse_target(name: str, raw: Any, path: Path) -> TargetConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"Target '{name}' in {path} must be a mapping.")

    kind = raw.get("kind", "local")
    if kind not in {"local", "ssh"}:
        raise ConfigError(f"Target '{name}' in {path} has unsupported kind '{kind}'. Use 'local' or 'ssh'.")

    host = _read_optional_str(raw, "host", path, name)
    if kind == "ssh" and not host:
        raise ConfigError(f"SSH target '{name}' in {path} must define 'host'.")

    port = raw.get("port")
    if port is not None and not isinstance(port, int):
        raise ConfigError(f"Target '{name}' in {path} must use an integer for 'port'.")

    return TargetConfig(
        name=name,
        kind=kind,
        host=host,
        port=port,
        python=_read_optional_str(raw, "python", path, name),
        bootstrap_python=_read_optional_str(raw, "bootstrap_python", path, name) or "python3",
        python_bin=_read_optional_str(raw, "python_bin", path, name),
        remote_dir=_read_optional_str(raw, "remote_dir", path, name) or "/workspace/ssm",
        venv_dir=_read_optional_str(raw, "venv_dir", path, name) or ".venv",
        device=_read_optional_str(raw, "device", path, name),
        detach=_read_bool(raw, "detach", True, path, name),
        log_file=_read_optional_str(raw, "log_file", path, name) or "runs/remote-gpu.log",
        pid_file=_read_optional_str(raw, "pid_file", path, name) or "runs/remote-gpu.pid",
        torch_spec=_read_optional_str(raw, "torch_spec", path, name) or "torch==2.6.0",
        torch_index_url=_read_optional_str(raw, "torch_index_url", path, name),
        sync=_read_bool(raw, "sync", True, path, name),
        ssh_options=_read_str_list(raw, "ssh_options", DEFAULT_SSH_OPTIONS, path, name),
        rsync_options=_read_str_list(raw, "rsync_options", DEFAULT_RSYNC_OPTIONS, path, name),
        rsync_excludes=_read_str_list(raw, "rsync_excludes", DEFAULT_RSYNC_EXCLUDES, path, name),
    )


def _resolve_data_source_args(config: LabConfig, task_name: str, task: TaskConfig) -> dict[str, Any]:
    if not task.data_source:
        return {}

    data_source = _lookup(config.data_sources, task.data_source, "data source")
    if task_name != "pretrain":
        raise ConfigError(
            f"Data source '{data_source.name}' is attached to task '{task_name}', but only 'pretrain' "
            "tasks support named data sources right now."
        )
    if data_source.kind != "tinystories":
        raise ConfigError(
            f"Unsupported data source kind '{data_source.kind}' for '{data_source.name}'. "
            "Only 'tinystories' is implemented right now."
        )

    resolved_args = {"data_source": data_source.kind}
    resolved_args.update(data_source.args)
    return resolved_args


def _read_optional_str(raw: dict[str, Any], key: str, path: Path, name: str) -> str:
    value = raw.get(key, "")
    if value == "":
        return ""
    if not isinstance(value, str):
        raise ConfigError(f"Target '{name}' in {path} must use a string for '{key}'.")
    return value


def _read_bool(raw: dict[str, Any], key: str, default: bool, path: Path, name: str) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"Target '{name}' in {path} must use a boolean for '{key}'.")
    return value


def _read_str_list(raw: dict[str, Any], key: str, default: tuple[str, ...], path: Path, name: str) -> tuple[str, ...]:
    value = raw.get(key, list(default))
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"Target '{name}' in {path} must use a string list for '{key}'.")
    return tuple(value)


def _build_arg_tokens(args: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    for key, value in args.items():
        flag = f"--{key.replace('_', '-')}"
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                tokens.append(flag)
            elif key.replace("_", "-") in BOOLEAN_OPTIONAL_FLAGS:
                tokens.append(f"--no-{key.replace('_', '-')}")
            continue
        if isinstance(value, list):
            for item in value:
                tokens.extend((flag, str(item)))
            continue
        tokens.extend((flag, str(value)))
    return tokens
