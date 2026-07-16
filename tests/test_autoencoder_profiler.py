# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
from vers_models.profiler import profiler_wrapper


def test_profiler_wrapper_writes_to_logs_dir(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"

    @profiler_wrapper
    def sample_fn(x: int) -> int:
        return x + 1

    assert sample_fn(41) == 42

    def inner(x: int) -> int:
        return x * 2

    wrapped = profiler_wrapper(inner, profile_=True, logs_dir=logs_dir)
    assert wrapped(5) == 10
    traces = list(logs_dir.glob("profiler_trace_inner_*.json"))
    assert len(traces) == 1
