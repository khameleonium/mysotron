"""Persistent UI state, named music presets, live activity tracker, and folder tools."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ActivityItem:
    id: str
    kind: str
    title: str
    status: str = "running"  # running | succeeded | failed | cancelled
    detail: str = ""
    progress_pct: float | None = None
    started_at: float = 0.0
    updated_at: float = 0.0
    finished_at: float | None = None
    error: str = ""
    result_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        now = time.time()
        end = self.finished_at if self.finished_at is not None else now
        d["elapsed_sec"] = round(max(0.0, end - self.started_at), 1)
        return d


class ActivityTracker:
    """Tracks live generation/setup tasks with instant cancellation hooks."""

    def __init__(self, max_history: int = 30) -> None:
        self._items: dict[str, ActivityItem] = {}
        self._order: list[str] = []
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_hooks: dict[str, list[Callable[[], Any]]] = {}
        self._max_history = max_history

    def start(
        self,
        *,
        kind: str,
        title: str,
        detail: str = "",
        attach_current_task: bool = True,
    ) -> ActivityItem:
        now = time.time()
        tid = f"act_{int(now)}_{uuid.uuid4().hex[:6]}"
        item = ActivityItem(
            id=tid,
            kind=kind,
            title=title,
            status="running",
            detail=detail,
            started_at=now,
            updated_at=now,
        )
        self._items[tid] = item
        self._order.insert(0, tid)
        if attach_current_task:
            try:
                cur = asyncio.current_task()
                if cur is not None:
                    self._tasks[tid] = cur
            except RuntimeError:
                pass
        self._trim()
        return item

    def register_task(self, task_id: str, task: asyncio.Task[Any]) -> None:
        self._tasks[task_id] = task

    def register_cancel_hook(self, task_id: str, hook: Callable[[], Any]) -> None:
        self._cancel_hooks.setdefault(task_id, []).append(hook)

    def is_cancelled(self, task_id: str) -> bool:
        item = self._items.get(task_id)
        return bool(item and item.status == "cancelled")

    def update(
        self,
        task_id: str,
        *,
        detail: str | None = None,
        progress_pct: float | None = None,
        title: str | None = None,
        result_ref: str | None = None,
    ) -> None:
        item = self._items.get(task_id)
        if not item or item.status != "running":
            return
        if detail is not None:
            item.detail = detail
        if progress_pct is not None:
            item.progress_pct = round(max(0.0, min(100.0, float(progress_pct))), 1)
        if title is not None:
            item.title = title
        if result_ref is not None:
            item.result_ref = result_ref
        item.updated_at = time.time()

    def succeed(self, task_id: str, *, detail: str = "", result_ref: str = "") -> None:
        item = self._items.get(task_id)
        if not item or item.status == "cancelled":
            return
        now = time.time()
        item.status = "succeeded"
        item.progress_pct = 100.0
        if detail:
            item.detail = detail
        if result_ref:
            item.result_ref = result_ref
        item.updated_at = now
        item.finished_at = now
        self._tasks.pop(task_id, None)
        self._cancel_hooks.pop(task_id, None)

    def fail(self, task_id: str, *, error: str) -> None:
        item = self._items.get(task_id)
        if not item or item.status == "cancelled":
            return
        now = time.time()
        item.status = "failed"
        item.error = error
        item.detail = error
        item.updated_at = now
        item.finished_at = now
        self._tasks.pop(task_id, None)
        self._cancel_hooks.pop(task_id, None)

    async def cancel(
        self, task_id: str, *, reason: str = "Остановлено пользователем"
    ) -> dict[str, Any] | None:
        item = self._items.get(task_id)
        if not item:
            return None
        if item.status != "running":
            return item.to_dict()
        now = time.time()
        item.status = "cancelled"
        item.detail = reason
        item.error = ""
        item.updated_at = now
        item.finished_at = now
        hooks = self._cancel_hooks.pop(task_id, [])
        for h in hooks:
            try:
                res = h()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass
        t = self._tasks.pop(task_id, None)
        if t is not None and not t.done():
            t.cancel()
        return item.to_dict()

    async def cancel_all(self, *, reason: str = "Остановлено кнопкой СТОП") -> list[dict[str, Any]]:
        cancelled: list[dict[str, Any]] = []
        for tid in list(self._order):
            item = self._items.get(tid)
            if item and item.status == "running":
                out = await self.cancel(tid, reason=reason)
                if out:
                    cancelled.append(out)
        return cancelled

    def active_items(self) -> list[dict[str, Any]]:
        return [
            self._items[tid].to_dict()
            for tid in self._order
            if tid in self._items and self._items[tid].status == "running"
        ]

    def recent_items(self, limit: int = 12) -> list[dict[str, Any]]:
        return [
            self._items[tid].to_dict()
            for tid in self._order
            if tid in self._items and self._items[tid].status != "running"
        ][:limit]

    def _trim(self) -> None:
        while len(self._order) > self._max_history:
            old = self._order.pop()
            if old in self._items and self._items[old].status != "running":
                self._items.pop(old, None)


class StudioStateStore:
    """Stores persistent UI state and named music presets in `data/`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = data_dir / "ui_state.json"
        self.presets_path = data_dir / "music_presets.json"

    def get_state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def update_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_state()
        cur.update(patch)
        self.state_path.write_text(
            json.dumps(cur, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cur

    def list_presets(self) -> list[dict[str, Any]]:
        if not self.presets_path.is_file():
            return []
        try:
            raw = json.loads(self.presets_path.read_text(encoding="utf-8"))
            return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
        except Exception:
            return []

    def save_preset(self, *, name: str, config: dict[str, Any]) -> dict[str, Any]:
        presets = self.list_presets()
        preset = {
            "id": f"mp_{uuid.uuid4().hex[:8]}",
            "name": name.strip() or "Без названия",
            "config": config,
            "created_at": time.time(),
        }
        presets.insert(0, preset)
        self.presets_path.write_text(
            json.dumps(presets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return preset

    def delete_preset(self, preset_id: str) -> bool:
        presets = self.list_presets()
        kept = [p for p in presets if p.get("id") != preset_id]
        if len(kept) == len(presets):
            return False
        self.presets_path.write_text(
            json.dumps(kept, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return True


def folder_stats(path: Path) -> tuple[int, float]:
    """Return `(file_count, size_mb)` safely without traversing external symlinks indefinitely."""
    if not path.exists():
        return 0, 0.0
    files = 0
    total = 0
    stack = [path]
    visited = 0
    while stack and visited < 5000:
        cur = stack.pop()
        try:
            for e in cur.iterdir():
                visited += 1
                if e.is_file():
                    files += 1
                    try:
                        total += e.stat().st_size
                    except OSError:
                        pass
                elif e.is_dir() and not e.is_symlink():
                    stack.append(e)
        except OSError:
            continue
    return files, round(total / (1024 * 1024), 2)


def clean_temp_files(acestep_install_dir: Path) -> dict[str, Any]:
    """Remove temporary ACE-Step output/cache artifacts while keeping saved gallery songs."""
    removed_files = 0
    freed_bytes = 0
    targets = [
        acestep_install_dir / "outputs",
        acestep_install_dir / "gradio_outputs",
        acestep_install_dir / "tmp",
    ]
    for d in targets:
        if not d.is_dir():
            continue
        for item in list(d.iterdir()):
            try:
                if item.is_file():
                    sz = item.stat().st_size
                    item.unlink(missing_ok=True)
                    removed_files += 1
                    freed_bytes += sz
                elif item.is_dir():
                    for sub in item.rglob("*"):
                        if sub.is_file():
                            removed_files += 1
                            freed_bytes += sub.stat().st_size
                    shutil.rmtree(item, ignore_errors=True)
            except OSError:
                continue
    return {
        "removed_files": removed_files,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }
