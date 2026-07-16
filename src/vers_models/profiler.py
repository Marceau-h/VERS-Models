# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import functools
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from torch.cuda import is_available
from torch.profiler import ProfilerActivity, profile


def profiler_wrapper[F: Callable[..., Any]](
    func: F,
    profile_: bool = True,
    logs_dir: Path | None = None,
) -> F:
    """Wrap a function with torch.profiler tracing saved into logs_dir."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if not profile_:
            return func(*args, **kwargs)

        activities = [ProfilerActivity.CPU]
        if is_available():
            activities.append(ProfilerActivity.CUDA)

        trace_dir = Path(logs_dir) if logs_dir is not None else Path.cwd()
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / f"profiler_trace_{func.__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        with profile(
            activities=activities,
            record_shapes=True,
        ) as prof:
            result = func(*args, **kwargs)

        if prof.profiler is not None:
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
            prof.export_chrome_trace(str(trace_path))
        return result

    return wrapper  # type: ignore[return-value]
