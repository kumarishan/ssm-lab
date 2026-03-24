"""Small helpers for readable training progress logs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import time

import torch


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_count(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def format_rate(value: float, suffix: str) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M {suffix}/s"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K {suffix}/s"
    return f"{value:.1f} {suffix}/s"


def format_memory_gb(value_bytes: int) -> str:
    return f"{value_bytes / (1024 ** 3):.2f} GB"


def print_section(title: str, rows: list[tuple[str, str]]) -> None:
    line = "=" * 88
    print(line)
    print(f"[{_now()}] {title}")
    for key, value in rows:
        print(f"  {key:<16} {value}")
    print(line)


@dataclass
class EpochProgress:
    run_name: str
    epoch: int
    total_epochs: int
    steps_per_epoch: int
    total_steps: int
    start_time: float
    epoch_start_time: float
    examples_seen: int = 0
    tokens_seen: int = 0
    last_batch_examples: int = 0
    last_batch_tokens: int = 0
    last_step_time: float = 0.0

    def update(self, *, batch_examples: int, batch_tokens: int, batch_time: float) -> None:
        self.examples_seen += batch_examples
        self.tokens_seen += batch_tokens
        self.last_batch_examples = batch_examples
        self.last_batch_tokens = batch_tokens
        self.last_step_time = batch_time

    def should_log(self, *, step: int, log_every: int) -> bool:
        return step == self.steps_per_epoch or step % log_every == 0

    def log_step(self, *, step: int, lr: float, average_loss: float) -> None:
        epoch_elapsed = max(time.perf_counter() - self.epoch_start_time, 1e-9)
        total_elapsed = max(time.perf_counter() - self.start_time, 1e-9)
        global_step = ((self.epoch - 1) * self.steps_per_epoch) + step
        completion = (100.0 * step) / max(self.steps_per_epoch, 1)
        remaining_steps = max(self.total_steps - global_step, 0)
        seconds_per_step = total_elapsed / max(global_step, 1)
        eta_seconds = remaining_steps * seconds_per_step

        print(
            f"[{_now()}] {self.run_name:<9} "
            f"epoch {self.epoch:>2}/{self.total_epochs:<2} "
            f"step {step:>4}/{self.steps_per_epoch:<4} "
            f"({completion:5.1f}%) | "
            f"loss {average_loss:.4f} | "
            f"lr {lr:.2e} | "
            f"step_time {self.last_step_time:.2f}s | "
            f"batch {format_count(self.last_batch_examples)} ex / {format_count(self.last_batch_tokens)} tok | "
            f"{format_rate(self.examples_seen / epoch_elapsed, 'ex')} | "
            f"{format_rate(self.tokens_seen / epoch_elapsed, 'tok')} | "
            f"elapsed {format_duration(total_elapsed)} | "
            f"eta {format_duration(eta_seconds)}"
        )


def make_run_rows(
    *,
    device: torch.device,
    output_dir: str,
    parameter_count: int,
    train_examples: int,
    val_examples: int,
    train_batches: int,
    val_batches: int,
    extra_rows: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    rows = [
        ("device", str(device)),
        ("output_dir", output_dir),
        ("parameters", format_count(parameter_count)),
        ("train_examples", format_count(train_examples)),
        ("val_examples", format_count(val_examples)),
        ("train_batches", format_count(train_batches)),
        ("val_batches", format_count(val_batches)),
    ]
    if extra_rows:
        rows.extend(extra_rows)
    return rows


def summarize_epoch_rows(
    *,
    epoch: int,
    total_epochs: int,
    train_loss: float,
    primary_metric_name: str,
    primary_metric_value: float,
    best_metric_name: str,
    best_metric_value: float,
    start_time: float,
    epoch_start_time: float,
    completed_steps: int,
    total_steps: int,
    examples_seen: int,
    tokens_seen: int,
    cuda_device: torch.device | None,
    checkpoint_status: str,
    extra_rows: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    epoch_elapsed = max(time.perf_counter() - epoch_start_time, 1e-9)
    total_elapsed = max(time.perf_counter() - start_time, 1e-9)
    remaining_steps = max(total_steps - completed_steps, 0)
    seconds_per_step = total_elapsed / max(completed_steps, 1)
    eta_seconds = remaining_steps * seconds_per_step

    rows = [
        ("epoch", f"{epoch}/{total_epochs}"),
        ("train_loss", f"{train_loss:.4f}"),
        (primary_metric_name, f"{primary_metric_value:.4f}" if primary_metric_value < 1000 else f"{primary_metric_value:.2f}"),
        (best_metric_name, f"{best_metric_value:.4f}" if math.isfinite(best_metric_value) else "n/a"),
        ("epoch_time", format_duration(epoch_elapsed)),
        ("total_elapsed", format_duration(total_elapsed)),
        ("eta", format_duration(eta_seconds)),
        ("throughput", format_rate(examples_seen / epoch_elapsed, "ex")),
        ("token_rate", format_rate(tokens_seen / epoch_elapsed, "tok")),
        ("checkpoint", checkpoint_status),
    ]
    if cuda_device is not None:
        peak_memory = torch.cuda.max_memory_allocated(cuda_device)
        rows.append(("peak_cuda_mem", format_memory_gb(peak_memory)))
    if extra_rows:
        rows.extend(extra_rows)
    return rows


def print_samples(title: str, samples: list[list[tuple[str, str]]]) -> None:
    if not samples:
        return

    line = "-" * 88
    print(line)
    print(f"[{_now()}] {title}")
    for index, sample_rows in enumerate(samples, start=1):
        print(f"  sample {index}:")
        for key, value in sample_rows:
            print(f"    {key:<10} {value}")
    print(line)
