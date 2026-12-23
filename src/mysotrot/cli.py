"""CLI entry point for Mysotrot (`uv run mysotrot run` / `doctor`)."""

from __future__ import annotations

import threading
import time
import webbrowser

import typer
import uvicorn

from mysotrot.config import detect_nvidia_gpu, load_settings
from mysotrot.server import create_app

app = typer.Typer(help="Mysotrot — Standalone Local AI Music Studio (ACE-Step 1.5)")


@app.command()
def run(
    host: str | None = typer.Option(None, help="Bind host (default from config.yaml)"),
    port: int | None = typer.Option(None, help="Bind port (default 8777)"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open browser"),
) -> None:
    """Launch Mysotrot Music Studio web interface."""
    cfg = load_settings()
    bind_host = host or cfg.app.host
    bind_port = port or cfg.app.port
    url = f"http://{bind_host}:{bind_port}"

    if cfg.app.auto_open_browser and not no_browser:
        def _open_later() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open_later, daemon=True).start()

    typer.echo(f"🎵 Mysotrot AI Music Studio -> {url}")
    uvicorn.run(create_app(cfg), host=bind_host, port=bind_port, log_level="info")


@app.command()
def doctor() -> None:
    """Check GPU/VRAM, ACE-Step 1.5 installation, checkpoints, and portable paths."""
    cfg = load_settings()
    dirs = cfg.ensure_dirs()
    gpu = detect_nvidia_gpu()
    typer.echo("=== Mysotrot Doctor ===")
    if gpu:
        typer.echo(
            f"GPU: {gpu.name} ({gpu.used_vram_mb}/{gpu.total_vram_mb} MB VRAM, "
            f"sm={gpu.compute_capability}, native_bf16={gpu.supports_bf16})"
        )
    else:
        typer.echo("GPU: NVIDIA GPU не обнаружена (nvidia-smi не найден).")
    ace_ok = (dirs["install_dir"] / "acestep" / "api_server.py").is_file()
    typer.echo(f"ACE-Step 1.5 dir: {dirs['install_dir']} -> {'OK' if ace_ok else 'NOT INSTALLED'}")
    typer.echo(f"Checkpoints dir:  {dirs['checkpoints_dir']}")
    typer.echo(f"Music gallery:    {dirs['music_dir']}")


if __name__ == "__main__":
    app()
