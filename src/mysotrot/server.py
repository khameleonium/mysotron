"""FastAPI application for Mysotrot — Standalone Local AI Music Studio."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from mysotrot.builder import get_style_builder_catalog
from mysotrot.client import (
    SUPPORTED_MUSIC_LANGUAGES,
    AceStepClient,
    MusicTrackGallery,
    check_ollama_status,
    generate_song_lyrics_with_ollama,
    humanize_acestep_progress,
    unload_ollama_models,
)
from mysotrot.config import (
    Settings,
    detect_nvidia_gpu,
    load_settings,
    open_folder_in_file_manager,
    reveal_file_in_file_manager,
)
from mysotrot.storage import ActivityTracker, StudioStateStore, clean_temp_files, folder_stats
from mysotrot.styles import list_music_styles, list_style_categories


class MusicLyricsPayload(BaseModel):
    idea: str = Field(..., min_length=1)
    language: str = "auto"
    style: str = ""


class MusicGeneratePayload(BaseModel):
    title: str = ""
    prompt: str = Field(..., min_length=1)
    lyrics: str = ""
    language: str = "auto"
    duration_sec: float = Field(default=205.0, ge=10.0, le=240.0)
    bpm: int | None = Field(default=None, ge=30, le=300)
    seed: int | None = None
    key_scale: str = ""
    time_signature: str = ""
    shift: float = Field(default=3.0, ge=1.0, le=5.0)
    infer_method: str = "ode"
    thinking: bool = True
    use_cot_caption: bool = False
    inference_steps: int = Field(default=10, ge=4, le=50)
    guidance_scale: float = Field(default=8.0, ge=1.0, le=15.0)
    batch_size: int = Field(default=1, ge=1, le=4)
    audio_format: str = "mp3"
    task_type: str = "text2music"
    src_track_id: str = ""
    ref_track_id: str = ""
    repainting_start: float | None = None
    repainting_end: float | None = None
    repaint_mode: str = "balanced"
    repaint_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    repaint_wav_crossfade_sec: float = Field(default=0.25, ge=0.0, le=5.0)
    repaint_latent_crossfade_frames: int = Field(default=10, ge=0, le=100)
    audio_cover_strength: float = Field(default=0.8, ge=0.0, le=1.0)
    cover_noise_strength: float = Field(default=0.2, ge=0.0, le=1.0)
    lm_temperature: float = Field(default=0.85, ge=0.1, le=2.0)
    lm_cfg_scale: float = Field(default=2.0, ge=1.0, le=6.0)
    auto_unload_ollama: bool = True


class PresetCreatePayload(BaseModel):
    name: str = Field(..., min_length=1)
    config: dict[str, Any] = Field(default_factory=dict)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    dirs = cfg.ensure_dirs()
    music_client = AceStepClient(cfg)
    gallery = MusicTrackGallery(dirs["music_dir"])
    state_store = StudioStateStore(dirs["data_dir"])
    activity = ActivityTracker()
    static_dir = Path(__file__).with_name("static")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await activity.cancel_all(reason="Завершение работы Mysotrot")
        music_client.stop_sidecar()

    app = FastAPI(title="Mysotrot — Local AI Music Studio", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.music_client = music_client
    app.state.gallery = gallery
    app.state.state_store = state_store
    app.state.activity = activity

    async def _watch_music_task(
        act_id: str, ace_task_id: str, title: str, mode_label: str
    ) -> None:
        try:
            while True:
                await asyncio.sleep(1.5)
                res = await music_client.poll_task(ace_task_id, gallery)
                st = res.get("status")
                if st == "running":
                    prog = res.get("progress_pct")
                    detail = humanize_acestep_progress(
                        stage=str(res.get("stage") or ""),
                        progress_text=str(res.get("progress_text") or ""),
                        progress_pct=prog if isinstance(prog, (int, float)) else None,
                    )
                    activity.update(act_id, detail=detail, progress_pct=prog)
                    continue
                if st == "succeeded":
                    tracks = res.get("tracks") or []
                    track = res.get("track") or (tracks[0] if tracks else {})
                    seed_s = f", seed={track.get('seed')}" if track.get("seed") is not None else ""
                    cnt_s = f" ({len(tracks)} вар.)" if len(tracks) > 1 else ""
                    detail_msg = f"{mode_label}: «{track.get('title') or title}»{cnt_s}{seed_s}"
                    activity.succeed(
                        act_id,
                        detail=detail_msg,
                        result_ref=str(track.get("id") or ""),
                    )
                    return
                activity.fail(act_id, error=str(res.get("error") or "Ошибка генерации музыки"))
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            activity.fail(act_id, error=str(exc))

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = static_dir / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "app": "Mysotrot", "version": "1.0.0"}

    # ==================== STYLES & CONSTRUCTOR ====================

    @app.get("/api/music/styles")
    async def music_styles(category: str | None = None, q: str | None = None) -> dict[str, Any]:
        return {
            "categories": list_style_categories(),
            "styles": list_music_styles(category=category, query=q),
        }

    @app.get("/api/music/builder-options")
    async def music_builder_options() -> dict[str, Any]:
        return get_style_builder_catalog()

    # ==================== ACE-STEP STATUS, LIFECYCLE & INSTALL ====================

    @app.get("/api/music/status")
    async def music_status() -> dict[str, Any]:
        running = await music_client.is_running()
        vram = await music_client.get_vram_stats() if running else {}
        gpu = detect_nvidia_gpu()
        ollama = await check_ollama_status(cfg)
        return {
            "engine": "ACE-Step 1.5",
            "active_model": music_client.config_path,
            "installed": music_client.is_installed(),
            "venv_ready": music_client.has_venv(),
            "running": running,
            "starting": (not running) and music_client.is_starting(),
            "base_url": music_client.base_url,
            "install_dir": str(music_client.install_dir),
            "checkpoints_dir": str(music_client.checkpoints_dir),
            "acestep_vram": vram,
            "gpu": gpu.to_dict() if gpu else None,
            "ollama": ollama,
            "languages": [{"id": k, "label": v} for k, v in SUPPORTED_MUSIC_LANGUAGES],
        }

    @app.post("/api/music/server/start")
    async def music_start_server() -> dict[str, Any]:
        if await music_client.is_running():
            return {"running": True, "message": "ACE-Step 1.5 API уже запущен."}
        if not music_client.is_installed():
            raise HTTPException(
                status_code=503,
                detail="ACE-Step 1.5 ещё не установлен. Нажмите «🚀 Установить ACE-Step 1.5».",
            )
        await unload_ollama_models(cfg)
        started = music_client.start_sidecar()
        return {
            "started": started,
            "message": f"Сервер ACE-Step 1.5 запускается (веса: {music_client.checkpoints_dir}).",
        }

    @app.post("/api/music/server/stop")
    async def music_stop_server() -> dict[str, Any]:
        music_client.stop_sidecar()
        return {"ok": True, "message": "Сервер ACE-Step 1.5 остановлен."}

    @app.post("/api/music/server/install")
    async def music_install_server() -> dict[str, Any]:
        act = activity.start(
            kind="setup",
            title="🚀 Установка ACE-Step 1.5",
            detail="Клонирование репозитория и установка окружения uv...",
            attach_current_task=False,
        )

        async def _worker() -> None:
            try:
                msg = await music_client.install_acestep()
                activity.succeed(act.id, detail=msg)
            except Exception as exc:
                activity.fail(act.id, error=str(exc))

        bg = asyncio.create_task(_worker())
        activity.register_task(act.id, bg)
        return {"ok": True, "activity_id": act.id, "message": "Установка ACE-Step 1.5 запущена."}

    @app.post("/api/vram/unload")
    async def unload_vram(target: str = "all") -> dict[str, Any]:
        freed_parts: list[str] = []
        if target in ("all", "acestep"):
            res = await music_client.unload_vram()
            if res.get("unloaded"):
                freed_parts.append(f"ACE-Step ({res.get('freed_mb', 0)} МБ)")
        if target in ("all", "ollama"):
            n = await unload_ollama_models(cfg)
            if n > 0:
                freed_parts.append(f"Ollama ({n} мод.)")
        gpu = detect_nvidia_gpu()
        return {
            "ok": True,
            "message": (
                f"Освобождено: {', '.join(freed_parts)}"
                if freed_parts
                else "Активные модели в VRAM не найдены."
            ),
            "gpu": gpu.to_dict() if gpu else None,
        }

    # ==================== LYRICS & MUSIC GENERATION ====================

    @app.post("/api/music/lyrics")
    async def music_generate_lyrics(payload: MusicLyricsPayload) -> dict[str, str]:
        try:
            return await generate_song_lyrics_with_ollama(
                cfg, idea=payload.idea, language=payload.language, style=payload.style
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка Ollama: {exc}") from exc

    @app.post("/api/music/generate")
    async def music_generate(request: Request) -> dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        src_audio_bytes: bytes | None = None
        src_audio_filename = "src.mp3"
        ref_audio_bytes: bytes | None = None
        ref_audio_filename = "ref.mp3"

        try:
            if ctype.startswith("multipart/form-data"):
                form = await request.form()
                raw_json = str(form.get("payload_json") or "{}")
                payload = MusicGeneratePayload.model_validate(json.loads(raw_json))
                src_up = form.get("src_audio_file")
                if src_up is not None and hasattr(src_up, "read"):
                    data_bytes = await src_up.read()
                    if data_bytes:
                        src_audio_bytes = data_bytes
                        src_audio_filename = getattr(src_up, "filename", None) or "src.mp3"
                ref_up = form.get("ref_audio_file")
                if ref_up is not None and hasattr(ref_up, "read"):
                    data_bytes = await ref_up.read()
                    if data_bytes:
                        ref_audio_bytes = data_bytes
                        ref_audio_filename = getattr(ref_up, "filename", None) or "ref.mp3"
            else:
                payload = MusicGeneratePayload.model_validate(await request.json())
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Некорректные параметры: {exc}") from exc

        if src_audio_bytes is None and payload.src_track_id.strip():
            src_path = gallery.get_audio_path(payload.src_track_id.strip())
            if src_path is None:
                raise HTTPException(status_code=404, detail="Исходный трек не найден.")
            src_audio_bytes = src_path.read_bytes()
            src_audio_filename = src_path.name

        if ref_audio_bytes is None and payload.ref_track_id.strip():
            ref_path = gallery.get_audio_path(payload.ref_track_id.strip())
            if ref_path is None:
                raise HTTPException(status_code=404, detail="Референсный трек не найден.")
            ref_audio_bytes = ref_path.read_bytes()
            ref_audio_filename = ref_path.name

        if payload.task_type in {"repaint", "cover", "cover-nofsq"} and not src_audio_bytes:
            raise HTTPException(
                status_code=400,
                detail="Для режимов Продолжить/Перерисовать/Кавер выберите исходный трек или файл.",
            )

        if payload.auto_unload_ollama:
            await unload_ollama_models(cfg)

        if not await music_client.is_running():
            if not music_client.is_installed():
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "ACE-Step 1.5 не установлен. "
                        "Откройте «📁 Папки и Настройка» → Установить."
                    ),
                )
            boot_act = activity.start(
                kind="music",
                title="🚀 Запуск сервера ACE-Step 1.5...",
                detail="Ожидание готовности API (10–25 сек)...",
            )
            ready = await music_client.ensure_running(timeout_sec=90.0)
            if not ready:
                err_msg = "Сервер ACE-Step 1.5 не успел запуститься за 90 сек."
                activity.fail(boot_act.id, error=err_msg)
                raise HTTPException(status_code=503, detail=err_msg)
            activity.succeed(boot_act.id, detail="Сервер ACE-Step 1.5 готов.")

        try:
            submitted = await music_client.submit_task(
                title=payload.title,
                prompt=payload.prompt,
                lyrics=payload.lyrics,
                language=payload.language,
                duration_sec=payload.duration_sec,
                bpm=payload.bpm,
                seed=payload.seed,
                key_scale=payload.key_scale,
                time_signature=payload.time_signature,
                shift=payload.shift,
                infer_method=payload.infer_method,
                thinking=payload.thinking,
                use_cot_caption=payload.use_cot_caption,
                inference_steps=payload.inference_steps,
                guidance_scale=payload.guidance_scale,
                batch_size=payload.batch_size,
                audio_format=payload.audio_format,
                task_type=payload.task_type,
                repainting_start=payload.repainting_start,
                repainting_end=payload.repainting_end,
                repaint_mode=payload.repaint_mode,
                repaint_strength=payload.repaint_strength,
                repaint_wav_crossfade_sec=payload.repaint_wav_crossfade_sec,
                repaint_latent_crossfade_frames=payload.repaint_latent_crossfade_frames,
                audio_cover_strength=payload.audio_cover_strength,
                cover_noise_strength=payload.cover_noise_strength,
                lm_temperature=payload.lm_temperature,
                lm_cfg_scale=payload.lm_cfg_scale,
                src_audio_bytes=src_audio_bytes,
                src_audio_filename=src_audio_filename,
                ref_audio_bytes=ref_audio_bytes,
                ref_audio_filename=ref_audio_filename,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Ошибка ACE-Step 1.5: {exc}") from exc

        mode_names = {
            "text2music": "🎵 Музыка",
            "repaint": "⏩ Продление / Правка",
            "cover": "🎭 Кавер / Ремикс",
            "cover-nofsq": "🎭 Точный кавер",
        }
        mode_lbl = mode_names.get(payload.task_type, "🎵 Музыка")
        short_title = payload.title.strip() or payload.prompt.strip()[:38]
        seed_val = submitted.get("seed")
        act = activity.start(
            kind="music",
            title=f"{mode_lbl}: «{short_title}» ({int(payload.duration_sec)}с, seed={seed_val})",
            detail="Отправлено на GPU (ACE-Step 1.5)...",
            attach_current_task=False,
        )
        watcher = asyncio.create_task(
            _watch_music_task(act.id, str(submitted["task_id"]), short_title, mode_lbl)
        )
        activity.register_task(act.id, watcher)
        activity.register_cancel_hook(act.id, lambda: music_client.unload_vram())

        return {
            "ok": True,
            "task_id": submitted["task_id"],
            "activity_id": act.id,
            "seed": seed_val,
            "status": "running",
        }

    # ==================== TRACK GALLERY ====================

    @app.get("/api/music/tracks")
    async def list_tracks() -> dict[str, Any]:
        items = []
        for t in gallery.list_tracks():
            audio_p = gallery.get_audio_path(t.id)
            items.append(
                {
                    **t.to_dict(),
                    "recipe": t.recipe_dict(),
                    "audio_path": str(audio_p.resolve())
                    if audio_p
                    else str((gallery.root / t.audio_filename).resolve()),
                }
            )
        return {"tracks": items}

    @app.post("/api/music/tracks/{track_id}/reveal")
    async def reveal_track_file(track_id: str) -> dict[str, Any]:
        path = gallery.get_audio_path(track_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        opened = await asyncio.to_thread(reveal_file_in_file_manager, path)
        return {"ok": opened, "path": str(path.resolve())}

    @app.get("/api/music/tracks/{track_id}/audio")
    async def get_track_audio(track_id: str) -> FileResponse:
        path = gallery.get_audio_path(track_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        mime_map = {
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }
        media = mime_map.get(path.suffix.lower(), "audio/wav")
        return FileResponse(path, media_type=media, filename=path.name)

    @app.delete("/api/music/tracks/{track_id}")
    async def delete_track(track_id: str) -> dict[str, str]:
        if not gallery.delete_track(track_id):
            raise HTTPException(status_code=404, detail="Трек не найден.")
        return {"deleted": track_id}

    # ==================== ACTIVITY, STATE, PRESETS & STORAGE ====================

    @app.get("/api/activity")
    async def get_activity() -> dict[str, Any]:
        gpu = detect_nvidia_gpu()
        return {
            "active": activity.active_items(),
            "recent": activity.recent_items(),
            "gpu": gpu.to_dict() if gpu else None,
        }

    @app.post("/api/activity/cancel-all")
    async def cancel_all_activities() -> dict[str, Any]:
        cancelled = await activity.cancel_all()
        return {"ok": True, "count": len(cancelled), "cancelled": cancelled}

    @app.post("/api/activity/{task_id}/cancel")
    async def cancel_activity(task_id: str) -> dict[str, Any]:
        res = await activity.cancel(task_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Задача не найдена.")
        return {"ok": True, "item": res}

    @app.get("/api/studio/state")
    async def get_studio_state() -> dict[str, Any]:
        return {"state": state_store.get_state()}

    @app.put("/api/studio/state")
    async def put_studio_state(patch: dict[str, Any]) -> dict[str, Any]:
        return {"state": state_store.update_state(patch)}

    @app.get("/api/studio/presets")
    async def list_presets() -> dict[str, Any]:
        return {"presets": state_store.list_presets()}

    @app.post("/api/studio/presets")
    async def create_preset(payload: PresetCreatePayload) -> dict[str, Any]:
        return {"preset": state_store.save_preset(name=payload.name, config=payload.config)}

    @app.delete("/api/studio/presets/{preset_id}")
    async def delete_preset(preset_id: str) -> dict[str, str]:
        if not state_store.delete_preset(preset_id):
            raise HTTPException(status_code=404, detail="Пресет не найден.")
        return {"deleted": preset_id}

    @app.get("/api/storage/folders")
    async def list_storage_folders() -> dict[str, Any]:
        items = [
            ("music", "🎵 Готовые треки (data/music/)", dirs["music_dir"]),
            ("checkpoints", "🧠 Веса ACE-Step (models/ace-step/)", dirs["checkpoints_dir"]),
            ("acestep_outputs", "🧹 Временные файлы ACE-Step", dirs["install_dir"] / "outputs"),
            ("data", "📁 Данные студии (data/)", dirs["data_dir"]),
        ]
        out = []
        for fid, label, p in items:
            fc, mb = folder_stats(p)
            out.append(
                {
                    "id": fid,
                    "label": label,
                    "path": str(p),
                    "exists": p.exists(),
                    "file_count": fc,
                    "size_mb": mb,
                }
            )
        return {"folders": out}

    @app.post("/api/storage/open/{folder_id}")
    async def open_storage_folder(folder_id: str) -> dict[str, Any]:
        fmap = {
            "music": dirs["music_dir"],
            "checkpoints": dirs["checkpoints_dir"],
            "acestep_outputs": dirs["install_dir"] / "outputs",
            "data": dirs["data_dir"],
        }
        target = fmap.get(folder_id)
        if target is None:
            raise HTTPException(status_code=404, detail="Папка не найдена.")
        opened = open_folder_in_file_manager(target)
        return {"ok": opened, "path": str(target)}

    @app.post("/api/storage/clean-temp")
    async def clean_storage_temp() -> dict[str, Any]:
        res = clean_temp_files(dirs["install_dir"])
        return {"ok": True, **res}

    return app
