"""Console helpers for elapsed time, remaining time, and leftover pages."""

from __future__ import annotations

import time


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class Progress:
    """Track work items and print elapsed / remaining estimates."""

    def __init__(
        self,
        total: int,
        *,
        page_to: int | None = None,
        recent_limit: int = 30,
    ) -> None:
        self.total = max(0, int(total))
        self.done = 0
        self.page_to = page_to
        self.recent_limit = recent_limit
        self.started = time.perf_counter()
        self.recent: list[float] = []

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def remaining_seconds(self) -> float:
        left = max(0, self.total - self.done)
        if left == 0:
            return 0.0
        if self.recent:
            return (sum(self.recent) / len(self.recent)) * left
        if self.done:
            return (self.elapsed() / self.done) * left
        return 0.0

    def pages_left(self, page: int | None) -> int | None:
        if page is None or self.page_to is None:
            return None
        return max(0, self.page_to - int(page))

    def mark(self, duration: float | None = None) -> None:
        self.done += 1
        if duration is not None and duration >= 0:
            self.recent.append(duration)
            if len(self.recent) > self.recent_limit:
                self.recent.pop(0)

    def line(self, *, page: int | None = None, total_started: float | None = None) -> str:
        parts = [
            f"elapsed {format_duration(self.elapsed())}",
            f"remaining ~{format_duration(self.remaining_seconds())}",
        ]
        left_pages = self.pages_left(page)
        if left_pages is not None:
            parts.append(f"pages left {left_pages}")
        if total_started is not None:
            parts.append(f"total {format_duration(time.perf_counter() - total_started)}")
        return " | ".join(parts)


def print_stage_times(stages: list[tuple[str, float]], total_started: float) -> None:
    print("Stage times:")
    for name, seconds in stages:
        print(f"  {name}: {format_duration(seconds)}")
    print(f"Total time: {format_duration(time.perf_counter() - total_started)}")
