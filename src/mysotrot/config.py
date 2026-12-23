"""Portable configuration, GPU detection, and OS utilities for Mysotrot."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8777
    portable_mode: bool = True
    data_dir: str = "data"
    models_dir: str = "models"
    auto_open_browser: bool = True


class AceStepConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8001
    config_path: str = "acestep-v15-turbo"
    install_dir: str = "data/ace-step"
    checkpoints_dir: str = "models/ace-step"
    dtype: str = "bfloat16"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    default_model: str = "gemma4-local"


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    acestep: AceStepConfig = Field(default_factory=AceStepConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    project_root: Path = Field(default_factory=lambda: Path.cwd())

    def resolve_path(self, raw: str | Path) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    def ensure_dirs(self) -> dict[str, Path]:
        data_dir = self.resolve_path(self.app.data_dir)
        models_dir = self.resolve_path(self.app.models_dir)
        music_dir = data_dir / "music"
        hf_home = models_dir / "hf"
        checkpoints_dir = self.resolve_path(self.acestep.checkpoints_dir)
        install_dir = self.resolve_path(self.acestep.install_dir)
        for d in (data_dir, models_dir, music_dir, hf_home):
            d.mkdir(parents=True, exist_ok=True)
        if not checkpoints_dir.exists():
            checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if self.app.portable_mode:
            os.environ.setdefault("HF_HOME", str(hf_home))
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        return {
            "data_dir": data_dir,
            "models_dir": models_dir,
            "music_dir": music_dir,
            "hf_home": hf_home,
            "checkpoints_dir": checkpoints_dir,
            "install_dir": install_dir,
        }


def load_settings(config_path: Path | None = None) -> Settings:
    """Load `config.yaml` relative to project root (falls back to clean defaults)."""
    if config_path is not None and config_path.is_file():
        root = config_path.resolve().parent
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        return Settings(**raw, project_root=root)

    # Search cwd then package parent
    for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
        cand = base / "config.yaml"
        if cand.is_file():
            raw = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            return Settings(**raw, project_root=base.resolve())

    return Settings(project_root=Path.cwd().resolve())


@dataclass
class GPUInfo:
    name: str
    total_vram_mb: int
    used_vram_mb: int
    free_vram_mb: int
    compute_capability: str = ""

    @property
    def supports_bf16(self) -> bool:
        try:
            major = int(self.compute_capability.split(".")[0])
            return major >= 8
        except Exception:
            return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total_vram_mb": self.total_vram_mb,
            "used_vram_mb": self.used_vram_mb,
            "free_vram_mb": self.free_vram_mb,
            "compute_capability": self.compute_capability,
            "supports_bf16": self.supports_bf16,
        }


def detect_nvidia_gpu() -> GPUInfo | None:
    """Query NVIDIA GPU VRAM and compute capability via nvidia-smi (Windows + Linux)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.used,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        first = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 4:
            return None
        return GPUInfo(
            name=parts[0],
            total_vram_mb=int(float(parts[1])),
            used_vram_mb=int(float(parts[2])),
            free_vram_mb=int(float(parts[3])),
            compute_capability=parts[4] if len(parts) > 4 else "",
        )
    except Exception:
        return None


def terminate_process_tree(pid: int) -> None:
    """Cross-platform forceful process tree termination (Windows taskkill / POSIX SIGTERM)."""
    if pid <= 0 or pid == os.getpid():
        return
    try:
        if sys.platform.startswith("win"):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=6,
                check=False,
            )
        else:
            import signal

            os.kill(pid, signal.SIGTERM)
    except Exception:
        pass


def open_folder_in_file_manager(path: Path) -> bool:
    """Open a directory in Explorer (Windows), Finder (macOS), or xdg-open (Linux)."""
    target = path.resolve()
    target.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
            return True
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, str(target)])
            return True
    except Exception:
        pass
    return False


def reveal_file_in_file_manager(path: Path) -> bool:
    """Open file manager and highlight/select a specific file (Windows/macOS/Linux)."""
    target = path.resolve()
    try:
        if sys.platform.startswith("win"):
            if target.exists():
                subprocess.Popen(
                    ["explorer", "/select,", str(target)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            return open_folder_in_file_manager(target.parent)
        if sys.platform == "darwin":
            if target.exists():
                subprocess.Popen(["open", "-R", str(target)])
                return True
            return open_folder_in_file_manager(target.parent)
        dbus = shutil.which("dbus-send")
        if target.exists() and dbus:
            res = subprocess.run(
                [
                    dbus,
                    "--session",
                    "--dest=org.freedesktop.FileManager1",
                    "--type=method_call",
                    "/org/freedesktop/FileManager1",
                    "org.freedesktop.FileManager1.ShowItems",
                    f"array:string:{target.as_uri()}",
                    "string:",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                return True
        return open_folder_in_file_manager(target.parent)
    except Exception:
        return False
