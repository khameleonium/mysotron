"""FastAPI application for Mysotrot — Standalone Local AI Music Studio."""

from __future__ import annotations

import asyncio
import json
import time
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
    copy_file_to_clipboard,
    detect_nvidia_gpu,
    load_settings,
    open_folder_in_file_manager,
    pick_folder_dialog,
    reveal_file_in_file_manager,
)
from mysotrot.storage import ActivityTracker, StudioStateStore, clean_temp_files, folder_stats
from mysotrot.styles import MusicStyleStore, list_style_categories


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
    stream_count: int = Field(default=1, ge=1, le=100)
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


class TrackFavoritePayload(BaseModel):
    favorite: bool | None = None


class ExportConfigPayload(BaseModel):
    export_dir: str = Field(..., min_length=1)


class ExportActionPayload(BaseModel):
    export_dir: str | None = None


class TrackBulkActionPayload(BaseModel):
    track_ids: list[str] = Field(..., min_length=1)
    favorite: bool | None = None
    export_dir: str | None = None


class MusicStyleUpsertPayload(BaseModel):
    name: str = Field(..., min_length=1)
    category: str = "fusion"
    description: str = ""
    prompt: str = Field(..., min_length=1)
    recommended_language: str = "auto"
    bpm: int = Field(default=120, ge=30, le=300)
    duration_sec: int = Field(default=205, ge=10, le=240)
    inference_steps: int = Field(default=10, ge=4, le=50)
    guidance_scale: float = Field(default=8.0, ge=1.0, le=15.0)
    thinking: bool = True
    tags: list[str] = Field(default_factory=list)
    sample_idea: str = ""
    sample_title: str = ""
    sample_lyrics: str = ""


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    server_started_at = time.time()
    _watched_music_code = [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("client.py"),
        Path(__file__).resolve().with_name("styles.py"),
    ]
    dirs = cfg.ensure_dirs()
    music_client = AceStepClient(cfg)
    gallery = MusicTrackGallery(dirs["music_dir"])
    style_store = MusicStyleStore(dirs["data_dir"])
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
    app.state.style_store = style_store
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

    async def _run_music_stream(
        act_id: str,
        payload: MusicGeneratePayload,
        *,
        src_audio_bytes: bytes | None,
        src_audio_filename: str,
        ref_audio_bytes: bytes | None,
        ref_audio_filename: str,
        short_title: str,
        mode_lbl: str,
    ) -> None:
        total = max(1, int(payload.stream_count))
        base_title = payload.title.strip() or short_title
        saved_count = 0
        failed_count = 0
        last_error = ""
        last_tid = ""
        try:
            for idx in range(1, total + 1):
                if activity.is_cancelled(act_id):
                    return
                track_seed: int | None = (
                    (int(payload.seed) + (idx - 1)) % 2_147_483_647
                    if payload.seed is not None
                    else None
                )
                track_title = f"{base_title} #{idx}"
                base_pct = ((idx - 1) / total) * 100.0
                try:
                    if idx > 1 and not await music_client.is_running():
                        activity.update(
                            act_id,
                            title=f"🔁 Поток ({idx}/{total}): перезапуск ACE-Step...",
                            detail=f"Подготовка трека {idx} из {total}...",
                            progress_pct=round(base_pct, 1),
                        )
                        if not await music_client.ensure_running(timeout_sec=60.0):
                            raise RuntimeError("ACE-Step 1.5 не ответил при перезапуске.")
                    submitted = await music_client.submit_task(
                        title=track_title,
                        prompt=payload.prompt,
                        lyrics=payload.lyrics,
                        language=payload.language,
                        duration_sec=payload.duration_sec,
                        bpm=payload.bpm,
                        seed=track_seed,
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
                    ace_tid = str(submitted["task_id"])
                    used_seed = submitted.get("seed")
                    activity.update(
                        act_id,
                        title=f"🔁 Поток ({idx}/{total}): «{short_title}» (seed={used_seed})",
                        detail=(
                            f"Трек {idx} из {total} · отправлен на GPU "
                            f"(готово: {saved_count})..."
                        ),
                        progress_pct=round(base_pct, 1),
                    )
                    poll_errors = 0
                    track_started = time.monotonic()
                    while True:
                        await asyncio.sleep(1.5)
                        if activity.is_cancelled(act_id):
                            return
                        if time.monotonic() - track_started > 1800.0:
                            failed_count += 1
                            last_error = "Таймаут ожидания трека (>30 мин)"
                            activity.update(
                                act_id,
                                detail=(
                                    f"⚠️ Трек {idx}/{total}: таймаут (>30 мин) — "
                                    "перехожу к следующему..."
                                ),
                                progress_pct=round((idx / total) * 100.0, 1),
                            )
                            break
                        try:
                            res = await music_client.poll_task(ace_tid, gallery)
                            poll_errors = 0
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            poll_errors += 1
                            if poll_errors <= 6:
                                activity.update(
                                    act_id,
                                    detail=(
                                        f"⚠️ Трек {idx}/{total}: временный сбой опроса "
                                        f"({poll_errors}/6), повторяю..."
                                    ),
                                )
                                await asyncio.sleep(3.0)
                                continue
                            raise
                        st = res.get("status")
                        if st == "running":
                            prog = res.get("progress_pct")
                            sub_frac = (
                                max(0.0, min(1.0, float(prog) / 100.0))
                                if isinstance(prog, (int, float))
                                else 0.35
                            )
                            overall_pct = round((((idx - 1) + sub_frac) / total) * 100.0, 1)
                            humanized = humanize_acestep_progress(
                                stage=str(res.get("stage") or ""),
                                progress_text=str(res.get("progress_text") or ""),
                                progress_pct=prog if isinstance(prog, (int, float)) else None,
                            )
                            activity.update(
                                act_id,
                                detail=f"Трек {idx}/{total} (seed={used_seed}) · {humanized}",
                                progress_pct=overall_pct,
                            )
                            continue
                        if st == "succeeded":
                            tracks = res.get("tracks") or []
                            track = res.get("track") or (tracks[0] if tracks else {})
                            saved_count += 1
                            last_tid = str(track.get("id") or "")
                            t_title = str(track.get("title") or track_title)
                            t_seed = track.get("seed", used_seed)
                            activity.update(
                                act_id,
                                detail=(
                                    f"✅ Готово {saved_count} из {total}: "
                                    f"«{t_title}» (seed={t_seed})"
                                ),
                                progress_pct=round((idx / total) * 100.0, 1),
                                result_ref=last_tid,
                            )
                            break
                        err_msg = str(res.get("error") or "Ошибка генерации музыки")
                        failed_count += 1
                        last_error = err_msg
                        short_err = err_msg.replace("\n", " ").strip()[:120]
                        activity.update(
                            act_id,
                            detail=(
                                f"⚠️ Трек {idx}/{total} не удался ({short_err}) — "
                                "перехожу к следующему..."
                            ),
                            progress_pct=round((idx / total) * 100.0, 1),
                        )
                        break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    failed_count += 1
                    last_error = str(exc)
                    short_err = str(exc).replace("\n", " ").strip()[:120]
                    activity.update(
                        act_id,
                        detail=(
                            f"⚠️ Ошибка на треке {idx}/{total} ({short_err}) — "
                            "продолжаю поток..."
                        ),
                        progress_pct=round((idx / total) * 100.0, 1),
                    )
                    if idx < total:
                        await asyncio.sleep(2.0)

            if activity.is_cancelled(act_id):
                return
            if saved_count > 0:
                err_suffix = f" (ошибок: {failed_count})" if failed_count else ""
                summary = (
                    f"{mode_lbl}: поток завершён — готово {saved_count} из {total}{err_suffix}"
                )
                activity.succeed(act_id, detail=summary, result_ref=last_tid)
            else:
                activity.fail(act_id, error=last_error or "Поток завершился с ошибкой.")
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
            "styles": style_store.list_styles(category=category, query=q),
        }

    @app.post("/api/music/styles")
    async def music_create_style(payload: MusicStyleUpsertPayload) -> dict[str, Any]:
        created = style_store.create_style(payload.model_dump())
        return {"ok": True, "style": created}

    @app.put("/api/music/styles/{style_id}")
    async def music_update_style(
        style_id: str, payload: MusicStyleUpsertPayload
    ) -> dict[str, Any]:
        updated = style_store.update_style(style_id, payload.model_dump())
        if updated is None:
            raise HTTPException(status_code=404, detail="Шаблон стиля не найден.")
        return {"ok": True, "style": updated}

    @app.delete("/api/music/styles/{style_id}")
    async def music_delete_style(style_id: str) -> dict[str, Any]:
        res = style_store.delete_or_reset_style(style_id)
        if res is None:
            raise HTTPException(
                status_code=404, detail="Нельзя удалить исходный неизменённый шаблон."
            )
        action, restored = res
        return {"ok": True, "action": action, "id": style_id, "style": restored}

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
            "features": [
                "stream_generation",
                "favorites",
                "send_export",
                "bulk_actions",
                "style_editor",
            ],
            "backend_outdated": any(
                p.is_file() and p.stat().st_mtime > server_started_at + 1.0
                for p in _watched_music_code
            ),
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

        mode_names = {
            "text2music": "🎵 Музыка",
            "repaint": "⏩ Продление / Правка",
            "cover": "🎭 Кавер / Ремикс",
            "cover-nofsq": "🎭 Точный кавер",
        }
        mode_lbl = mode_names.get(payload.task_type, "🎵 Музыка")
        short_title = payload.title.strip() or payload.prompt.strip()[:38]

        if payload.stream_count > 1:
            act = activity.start(
                kind="music",
                title=f"🔁 Поток (1/{payload.stream_count}): «{short_title}»",
                detail=f"Запуск потоковой генерации ({payload.stream_count} треков подряд)...",
                attach_current_task=False,
            )
            watcher = asyncio.create_task(
                _run_music_stream(
                    act.id,
                    payload,
                    src_audio_bytes=src_audio_bytes,
                    src_audio_filename=src_audio_filename,
                    ref_audio_bytes=ref_audio_bytes,
                    ref_audio_filename=ref_audio_filename,
                    short_title=short_title,
                    mode_lbl=mode_lbl,
                )
            )
            activity.register_task(act.id, watcher)
            activity.register_cancel_hook(act.id, lambda: music_client.unload_vram())
            return {
                "ok": True,
                "task_id": act.id,
                "activity_id": act.id,
                "seed": payload.seed,
                "stream_count": payload.stream_count,
                "status": "running",
            }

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

    def _get_export_dir() -> Path:
        raw = str(state_store.get_state().get("music_export_dir") or "").strip()
        if raw:
            p = Path(raw).expanduser()
            return p.resolve() if p.is_absolute() else (cfg.project_root / p).resolve()
        return (dirs["data_dir"] / "favorites_export").resolve()

    def _resolve_export_dir(raw: str | None) -> Path:
        clean = (raw or "").strip()
        if clean:
            p = Path(clean).expanduser()
            return p.resolve() if p.is_absolute() else (cfg.project_root / p).resolve()
        return _get_export_dir()

    @app.get("/api/music/tracks")
    async def list_tracks() -> dict[str, Any]:
        items = []
        for t in gallery.list_tracks():
            audio_p = gallery.get_audio_path(t.id)
            items.append(
                {
                    **t.to_dict(),
                    "recipe": t.recipe_dict(),
                    "download_filename": t.friendly_filename(),
                    "audio_path": str(audio_p.resolve())
                    if audio_p
                    else str((gallery.music_dir / t.audio_filename).resolve()),
                }
            )
        return {"tracks": items}

    @app.post("/api/music/tracks/bulk-delete")
    async def bulk_delete_tracks(payload: TrackBulkActionPayload) -> dict[str, Any]:
        deleted: list[str] = []
        seen: set[str] = set()
        for raw_id in payload.track_ids:
            tid = str(raw_id).strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            if gallery.delete_track(tid):
                deleted.append(tid)
        return {"ok": True, "deleted": deleted, "count": len(deleted)}

    @app.post("/api/music/tracks/bulk-favorite")
    async def bulk_favorite_tracks(payload: TrackBulkActionPayload) -> dict[str, Any]:
        flag = True if payload.favorite is None else bool(payload.favorite)
        updated: list[str] = []
        seen: set[str] = set()
        for raw_id in payload.track_ids:
            tid = str(raw_id).strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            if gallery.set_favorite(tid, flag) is not None:
                updated.append(tid)
        return {"ok": True, "updated": updated, "count": len(updated), "favorite": flag}

    @app.post("/api/music/tracks/bulk-export")
    async def bulk_export_tracks(payload: TrackBulkActionPayload) -> dict[str, Any]:
        target = _resolve_export_dir(payload.export_dir)
        exported: list[str] = []
        seen: set[str] = set()
        try:
            for raw_id in payload.track_ids:
                tid = str(raw_id).strip()
                if not tid or tid in seen:
                    continue
                seen.add(tid)
                dest = await asyncio.to_thread(gallery.export_track_to_dir, tid, target)
                if dest is not None:
                    exported.append(dest.name)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Ошибка пакетного экспорта: {exc}"
            ) from exc
        if payload.export_dir and payload.export_dir.strip():
            state_store.update_state({"music_export_dir": str(target)})
        return {
            "ok": True,
            "files": exported,
            "count": len(exported),
            "export_dir": str(target),
        }

    @app.post("/api/music/tracks/{track_id}/favorite")
    async def toggle_track_favorite(
        track_id: str, payload: TrackFavoritePayload | None = None
    ) -> dict[str, Any]:
        desired = payload.favorite if payload is not None else None
        updated = gallery.set_favorite(track_id, desired)
        if not updated:
            raise HTTPException(status_code=404, detail="Трек не найден.")
        return {
            "ok": True,
            "id": updated.id,
            "favorite": updated.favorite,
            "download_filename": updated.friendly_filename(),
        }

    @app.post("/api/music/tracks/{track_id}/copy-file")
    async def copy_track_file(track_id: str) -> dict[str, Any]:
        stage_dir = dirs["data_dir"] / "clipboard_share"
        staged = await asyncio.to_thread(gallery.stage_for_clipboard, track_id, stage_dir)
        if staged is None:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        try:
            await asyncio.to_thread(copy_file_to_clipboard, staged)
            return {
                "ok": True,
                "path": str(staged),
                "filename": staged.name,
                "message": f"Файл скопирован в буфер обмена: {staged.name}",
            }
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось скопировать файл: {exc}"
            ) from exc

    @app.get("/api/music/export/config")
    async def get_export_config() -> dict[str, Any]:
        target = _get_export_dir()
        return {
            "export_dir": str(target),
            "default_dir": str((dirs["data_dir"] / "favorites_export").resolve()),
            "exists": target.exists(),
        }

    @app.put("/api/music/export/config")
    async def set_export_config(payload: ExportConfigPayload) -> dict[str, Any]:
        target = _resolve_export_dir(payload.export_dir)
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Не удалось создать папку экспорта: {exc}"
            ) from exc
        state_store.update_state({"music_export_dir": str(target)})
        return {"ok": True, "export_dir": str(target)}

    @app.post("/api/music/export/pick-folder")
    async def pick_export_folder() -> dict[str, Any]:
        current = _get_export_dir()
        chosen = await asyncio.to_thread(
            pick_folder_dialog, current, "Выберите папку для экспорта треков"
        )
        if not chosen:
            return {"ok": False, "cancelled": True, "export_dir": str(current)}
        target = Path(chosen).resolve()
        target.mkdir(parents=True, exist_ok=True)
        state_store.update_state({"music_export_dir": str(target)})
        return {"ok": True, "cancelled": False, "export_dir": str(target)}

    @app.post("/api/music/export/open")
    async def open_export_folder(payload: ExportActionPayload | None = None) -> dict[str, Any]:
        target = _resolve_export_dir(payload.export_dir if payload else None)
        opened = await asyncio.to_thread(open_folder_in_file_manager, target)
        return {"ok": opened, "export_dir": str(target)}

    @app.post("/api/music/tracks/{track_id}/export")
    async def export_single_track(
        track_id: str, payload: ExportActionPayload | None = None
    ) -> dict[str, Any]:
        target = _resolve_export_dir(payload.export_dir if payload else None)
        try:
            dest = await asyncio.to_thread(gallery.export_track_to_dir, track_id, target)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось скопировать трек: {exc}"
            ) from exc
        if dest is None:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        if payload and payload.export_dir and payload.export_dir.strip():
            state_store.update_state({"music_export_dir": str(target)})
        return {
            "ok": True,
            "path": str(dest),
            "filename": dest.name,
            "export_dir": str(target),
        }

    @app.post("/api/music/export/favorites")
    async def export_favorite_tracks(
        payload: ExportActionPayload | None = None,
    ) -> dict[str, Any]:
        target = _resolve_export_dir(payload.export_dir if payload else None)
        favs = [t for t in gallery.list_tracks() if t.favorite]
        if not favs:
            return {
                "ok": True,
                "count": 0,
                "files": [],
                "export_dir": str(target),
                "message": "Нет избранных треков (отметь сердечком ❤️).",
            }
        exported: list[str] = []
        try:
            for t in favs:
                dest = await asyncio.to_thread(gallery.export_track_to_dir, t.id, target)
                if dest is not None:
                    exported.append(dest.name)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Ошибка экспорта избранных: {exc}"
            ) from exc
        if payload and payload.export_dir and payload.export_dir.strip():
            state_store.update_state({"music_export_dir": str(target)})
        return {
            "ok": True,
            "count": len(exported),
            "files": exported,
            "export_dir": str(target),
        }

    @app.post("/api/music/tracks/{track_id}/reveal")
    async def reveal_track_file(track_id: str) -> dict[str, Any]:
        path = gallery.get_audio_path(track_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        opened = await asyncio.to_thread(reveal_file_in_file_manager, path)
        return {"ok": opened, "path": str(path.resolve())}

    @app.get("/api/music/tracks/{track_id}/audio")
    async def get_track_audio(track_id: str) -> FileResponse:
        track = gallery.get_track(track_id)
        path = gallery.get_audio_path(track_id)
        if not track or path is None:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        mime_map = {
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }
        media = mime_map.get(path.suffix.lower(), "audio/wav")
        return FileResponse(path, media_type=media, filename=track.friendly_filename())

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
