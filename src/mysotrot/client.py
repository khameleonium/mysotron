"""ACE-Step 1.5 REST client, sidecar lifecycle, audio normalization, gallery & optional Ollama."""

from __future__ import annotations

import asyncio
import io
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from mysotrot.config import Settings, detect_nvidia_gpu, terminate_process_tree

SUPPORTED_MUSIC_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("auto", "Автоопределение (по тексту/промпту)"),
    ("ru", "Русский (ru)"),
    ("en", "English (en)"),
    ("ja", "日本語 / Japanese (ja)"),
    ("de", "Deutsch / German (de)"),
    ("es", "Español / Spanish (es)"),
    ("fr", "Français / French (fr)"),
    ("zh", "中文 / Chinese (zh)"),
    ("ko", "한국어 / Korean (ko)"),
    ("it", "Italiano / Italian (it)"),
    ("instrumental", "Инструментал (без вокала)"),
)

_RE_CYRILLIC = re.compile(r"[а-яА-ЯёЁ]")
_RE_KANA = re.compile(r"[\u3040-\u30ff]")
_RE_HANGUL = re.compile(r"[\uac00-\ud7af]")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_SOUNDFILE_NATIVE_EXTS = frozenset({".wav", ".flac", ".ogg", ".mp3"})


def detect_vocal_language(lyrics: str, prompt: str = "") -> str:
    sample = (lyrics or "").strip() or (prompt or "").strip()
    if not sample:
        return "en"
    if _RE_CYRILLIC.search(sample):
        return "ru"
    if _RE_KANA.search(sample):
        return "ja"
    if _RE_HANGUL.search(sample):
        return "ko"
    if _RE_CJK.search(sample):
        return "zh"
    return "en"


def _parse_acestep_result_items(raw_res: Any) -> list[dict[str, Any]]:
    if isinstance(raw_res, str):
        try:
            parsed = json.loads(raw_res)
        except json.JSONDecodeError:
            return [{"error": raw_res}] if raw_res.strip() else []
    else:
        parsed = raw_res
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return []


def _parse_acestep_result_item(raw_res: Any) -> dict[str, Any]:
    items = _parse_acestep_result_items(raw_res)
    return items[0] if items else {}


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(float(str(val).strip()))
    except (ValueError, TypeError):
        return None


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).strip())
        return num if num > 0 else None
    except (ValueError, TypeError):
        return None


def _probe_audio_duration(audio_path: Path, fallback: float) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        if info.duration and info.duration > 0:
            return round(float(info.duration), 2)
    except Exception:
        pass
    return fallback


def _transcode_to_wav_pyav(raw_bytes: bytes, target_sr: int = 48000) -> bytes:
    import av
    import numpy as np
    import soundfile as sf

    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(raw_bytes)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("В файле не найдена аудиодорожка.")
        stream = audio_streams[0]
        resampler = av.AudioResampler(format="flt", layout="stereo", rate=target_sr)
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                if arr.ndim == 2 and arr.shape[0] == 2:
                    arr = arr.T
                elif arr.ndim == 2 and arr.shape[0] == 1:
                    arr = arr.reshape(-1, 2)
                elif arr.ndim == 1:
                    arr = arr.reshape(-1, 2)
                chunks.append(arr.astype(np.float32, copy=False))
        for out_frame in resampler.resample(None):
            arr = out_frame.to_ndarray()
            if arr.ndim == 2 and arr.shape[0] == 2:
                arr = arr.T
            elif arr.ndim == 2 and arr.shape[0] == 1:
                arr = arr.reshape(-1, 2)
            chunks.append(arr.astype(np.float32, copy=False))

    if not chunks:
        raise ValueError("Аудиофайл пустой или не содержит звука.")
    audio = np.concatenate(chunks, axis=0)
    if float(np.max(np.abs(audio))) < 1e-6:
        raise ValueError("Аудиофайл содержит только тишину.")
    buf = io.BytesIO()
    sf.write(buf, audio, target_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _transcode_to_wav_ffmpeg(raw_bytes: bytes, filename: str, target_sr: int = 48000) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg не найден в PATH.")
    ext = Path(filename).suffix or ".audio"
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / f"in{ext}"
        out_path = Path(tmp) / "out.wav"
        src_path.write_bytes(raw_bytes)
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src_path),
                "-vn",
                "-ac",
                "2",
                "-ar",
                str(target_sr),
                "-c:a",
                "pcm_s16le",
                str(out_path),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        if res.returncode != 0 or not out_path.is_file() or out_path.stat().st_size <= 44:
            err = res.stderr.decode("utf-8", errors="replace").strip()[-300:]
            raise RuntimeError(f"ffmpeg не смог декодировать файл: {err}")
        return out_path.read_bytes()


def normalize_audio_for_acestep(raw_bytes: bytes, filename: str) -> tuple[bytes, str]:
    """Ensure uploaded audio is readable by ACE-Step (auto-transcodes AAC/M4A/Opus/WebM to WAV)."""
    ext = Path(filename or "audio.wav").suffix.lower()
    if ext in _SOUNDFILE_NATIVE_EXTS:
        try:
            import soundfile as sf

            info = sf.info(io.BytesIO(raw_bytes))
            if info.frames > 0 and info.samplerate > 0:
                return raw_bytes, filename
        except Exception:
            pass

    errors: list[str] = []
    try:
        wav_bytes = _transcode_to_wav_pyav(raw_bytes)
        return wav_bytes, f"{Path(filename or 'audio').stem}.wav"
    except Exception as exc:
        errors.append(f"PyAV: {exc}")

    try:
        wav_bytes = _transcode_to_wav_ffmpeg(raw_bytes, filename)
        return wav_bytes, f"{Path(filename or 'audio').stem}.wav"
    except Exception as exc:
        errors.append(f"ffmpeg: {exc}")

    raise ValueError(
        f"Не удалось прочитать аудиофайл «{filename}». "
        f"Поддерживаются MP3, WAV, FLAC, OGG, AAC, M4A, OPUS. ({'; '.join(errors)})"
    )


_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def build_track_audio_filename(title: str, created_at: float, ext: str) -> str:
    """Build a human-readable filename: `<SanitizedTitle>_DDMMYYYY-HHMMSS.<ext>`."""
    raw_ext = (ext or ".mp3").strip().lower()
    clean_ext = raw_ext if raw_ext.startswith(".") else f".{raw_ext}"
    if clean_ext == ".":
        clean_ext = ".mp3"
    cleaned = _INVALID_FILENAME_RE.sub(" ", title or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if len(cleaned) > 75:
        cleaned = cleaned[:75].rstrip(" .")
    safe_title = cleaned or "Трек"
    dt_str = datetime.fromtimestamp(created_at).strftime("%d%m%Y-%H%M%S")
    return f"{safe_title}_{dt_str}{clean_ext}"


@dataclass
class MusicTrack:
    id: str
    title: str
    prompt: str
    lyrics: str
    language: str
    duration_sec: float
    bpm: int | None
    audio_filename: str
    created_at: float
    model: str = "acestep-v15-turbo"
    seed: int | None = None
    inference_steps: int = 8
    thinking: bool = False
    key_scale: str = ""
    time_signature: str = ""
    shift: float = 3.0
    infer_method: str = "ode"
    vocal_language: str = ""
    audio_format: str = "mp3"
    task_type: str = "text2music"
    guidance_scale: float = 7.5
    repainting_start: float | None = None
    repainting_end: float | None = None
    repaint_mode: str = ""
    repaint_strength: float | None = None
    audio_cover_strength: float | None = None
    cover_noise_strength: float | None = None
    favorite: bool = False

    def friendly_filename(self) -> str:
        ext = Path(self.audio_filename).suffix or f".{self.audio_format or 'mp3'}"
        if self.audio_filename and not self.audio_filename.startswith("song_"):
            return self.audio_filename
        return build_track_audio_filename(self.title, self.created_at, ext)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def recipe_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "title": self.title,
            "prompt": self.prompt,
            "lyrics": self.lyrics,
            "language": self.language,
            "vocal_language": self.vocal_language,
            "duration_sec": self.duration_sec,
            "bpm": self.bpm,
            "seed": self.seed,
            "key_scale": self.key_scale,
            "time_signature": self.time_signature,
            "inference_steps": self.inference_steps,
            "guidance_scale": self.guidance_scale,
            "shift": self.shift,
            "infer_method": self.infer_method,
            "thinking": self.thinking,
            "audio_format": self.audio_format,
            "task_type": self.task_type,
            "model": self.model,
        }
        for key in (
            "repainting_start",
            "repainting_end",
            "repaint_mode",
            "repaint_strength",
            "audio_cover_strength",
            "cover_noise_strength",
        ):
            val = getattr(self, key)
            if val is not None and val != "":
                data[key] = val
        return data


_TRACK_FIELD_NAMES = {f.name for f in fields(MusicTrack)}


class MusicTrackGallery:
    """Stores generated songs and JSON recipes in portable `data/music/`."""

    def __init__(self, music_dir: Path) -> None:
        self.music_dir = music_dir
        self.music_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _from_raw(raw: dict[str, Any]) -> MusicTrack:
        filtered = {k: v for k, v in raw.items() if k in _TRACK_FIELD_NAMES}
        return MusicTrack(**filtered)

    def list_tracks(self) -> list[MusicTrack]:
        tracks: list[MusicTrack] = []
        for meta_path in sorted(
            self.music_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                tracks.append(self._from_raw(raw))
            except Exception:
                continue
        return tracks

    def get_track(self, track_id: str) -> MusicTrack | None:
        meta_path = self.music_dir / f"{track_id}.json"
        if not meta_path.exists():
            return None
        try:
            return self._from_raw(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception:
            return None

    def get_audio_path(self, track_id: str) -> Path | None:
        track = self.get_track(track_id)
        if not track:
            return None
        audio_path = self.music_dir / track.audio_filename
        return audio_path if audio_path.is_file() else None

    def save_track(
        self,
        *,
        audio_bytes: bytes,
        ext: str,
        title: str,
        prompt: str,
        lyrics: str,
        language: str,
        duration_sec: float,
        bpm: int | None = None,
        model: str = "acestep-v15-turbo",
        seed: int | None = None,
        inference_steps: int = 8,
        thinking: bool = False,
        key_scale: str = "",
        time_signature: str = "",
        shift: float = 3.0,
        infer_method: str = "ode",
        vocal_language: str = "",
        task_type: str = "text2music",
        guidance_scale: float = 7.5,
        repainting_start: float | None = None,
        repainting_end: float | None = None,
        repaint_mode: str = "",
        repaint_strength: float | None = None,
        audio_cover_strength: float | None = None,
        cover_noise_strength: float | None = None,
    ) -> MusicTrack:
        now = time.time()
        track_id = f"song_{int(now)}_{uuid.uuid4().hex[:6]}"
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        clean_title = title.strip() or prompt[:48].strip() or "Без названия"
        audio_filename = build_track_audio_filename(clean_title, now, clean_ext)
        if (self.music_dir / audio_filename).exists():
            stem = audio_filename[: -len(clean_ext)]
            audio_filename = f"{stem}_{track_id[-6:]}{clean_ext}"
        audio_path = self.music_dir / audio_filename
        audio_path.write_bytes(audio_bytes)
        real_duration = _probe_audio_duration(audio_path, duration_sec)

        track = MusicTrack(
            id=track_id,
            title=clean_title,
            prompt=prompt,
            lyrics=lyrics,
            language=language,
            duration_sec=real_duration,
            bpm=bpm,
            audio_filename=audio_filename,
            created_at=now,
            model=model,
            seed=seed,
            inference_steps=inference_steps,
            thinking=thinking,
            key_scale=key_scale,
            time_signature=time_signature,
            shift=shift,
            infer_method=infer_method,
            vocal_language=vocal_language,
            audio_format=clean_ext.lstrip("."),
            task_type=task_type,
            guidance_scale=guidance_scale,
            repainting_start=repainting_start,
            repainting_end=repainting_end,
            repaint_mode=repaint_mode,
            repaint_strength=repaint_strength,
            audio_cover_strength=audio_cover_strength,
            cover_noise_strength=cover_noise_strength,
        )
        (self.music_dir / f"{track_id}.json").write_text(
            json.dumps(track.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return track

    def set_favorite(self, track_id: str, favorite: bool | None = None) -> MusicTrack | None:
        meta_path = self.music_dir / f"{track_id}.json"
        if not meta_path.is_file():
            return None
        try:
            st = meta_path.stat()
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            track = self._from_raw(raw)
        except Exception:
            return None
        track.favorite = (not track.favorite) if favorite is None else bool(favorite)
        meta_path.write_text(
            json.dumps(track.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Preserve original mtime so liking a track doesn't reorder the gallery.
        try:
            os.utime(meta_path, (st.st_atime, st.st_mtime))
        except OSError:
            pass
        return track

    def export_track_to_dir(self, track_id: str, target_dir: Path) -> Path | None:
        track = self.get_track(track_id)
        if not track:
            return None
        src = self.music_dir / track.audio_filename
        if not src.is_file():
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / track.friendly_filename()
        shutil.copy2(src, dest)
        return dest.resolve()

    def stage_for_clipboard(self, track_id: str, stage_dir: Path) -> Path | None:
        track = self.get_track(track_id)
        if not track:
            return None
        src = self.music_dir / track.audio_filename
        if not src.is_file():
            return None
        friendly = track.friendly_filename()
        if src.name == friendly:
            return src.resolve()
        stage_dir.mkdir(parents=True, exist_ok=True)
        dest = stage_dir / friendly
        if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dest)
        else:
            try:
                os.utime(dest, None)
            except OSError:
                pass
        # Keep staging folder tidy (max 25 files).
        files = sorted(
            (p for p in stage_dir.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        while len(files) > 25:
            old = files.pop(0)
            old.unlink(missing_ok=True)
        return dest.resolve()

    def delete_track(self, track_id: str) -> bool:
        track = self.get_track(track_id)
        if not track:
            return False
        (self.music_dir / track.audio_filename).unlink(missing_ok=True)
        (self.music_dir / f"{track_id}.json").unlink(missing_ok=True)
        return True


class AceStepClient:
    """Async HTTP client + cross-platform sidecar manager for ACE-Step 1.5."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dirs = settings.ensure_dirs()
        self.base_url = settings.acestep.base_url.rstrip("/")
        self.config_path = settings.acestep.config_path
        self.install_dir = self.dirs["install_dir"]
        self.checkpoints_dir = self.dirs["checkpoints_dir"]
        self._proc: subprocess.Popen[bytes] | None = None
        self._pending_meta: dict[str, dict[str, Any]] = {}

    def is_installed(self) -> bool:
        return (self.install_dir / "acestep" / "api_server.py").is_file()

    def has_venv(self) -> bool:
        return self._venv_python() is not None

    def is_starting(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _venv_python(self) -> Path | None:
        for cand in (
            self.install_dir / ".venv" / "Scripts" / "python.exe",
            self.install_dir / ".venv" / "bin" / "python",
        ):
            if cand.is_file():
                return cand
        return None

    async def is_running(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.5) as client:
                resp = await client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def get_vram_stats(self) -> dict[str, Any]:
        for path in ("/mysotrot/vram", "/aifriend/vram"):
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.get(f"{self.base_url}{path}")
                    if resp.status_code == 200:
                        return dict(resp.json())
            except Exception:
                continue
        return {"pid": None, "models_loaded": False, "allocated_mb": 0, "reserved_mb": 0}

    async def unload_vram(self) -> dict[str, Any]:
        for path in ("/mysotrot/unload", "/aifriend/unload"):
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(f"{self.base_url}{path}")
                    if resp.status_code == 200:
                        return dict(resp.json())
            except Exception:
                continue
        if self._proc is not None and self._proc.poll() is None:
            self.stop_sidecar()
            return {"unloaded": True, "stopped_sidecar": True, "freed_mb": 0}
        return {"unloaded": False, "freed_mb": 0}

    def start_sidecar(self) -> bool:
        if not self.is_installed():
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True

        env = os.environ.copy()
        env["HF_HOME"] = str(self.dirs["hf_home"])
        env["HF_HUB_DISABLE_XET"] = "1"
        env["ACESTEP_PROJECT_ROOT"] = str(self.install_dir)
        env["ACESTEP_CHECKPOINT_DIR"] = str(self.checkpoints_dir)
        env["ACESTEP_LM_BACKEND"] = "pt"
        env["ACESTEP_INIT_LLM"] = "auto"
        gpu = detect_nvidia_gpu()
        is_pre_ampere = gpu is not None and not gpu.supports_bf16
        env["ACESTEP_DTYPE"] = self.settings.acestep.dtype or "bfloat16"
        env["ACESTEP_USE_FLASH_ATTENTION"] = "false" if is_pre_ampere else "true"
        env["ACESTEP_OFFLOAD_TO_CPU"] = "true"
        env["ACESTEP_CONFIG_PATH"] = self.config_path or "acestep-v15-turbo"

        runner_script = str(Path(__file__).with_name("acestep_runner.py"))
        host = self.settings.acestep.host
        port = str(self.settings.acestep.port)
        venv_py = self._venv_python()
        if venv_py is not None:
            cmd = [str(venv_py), runner_script, "--host", host, "--port", port]
        else:
            uv_bin = shutil.which("uv") or "uv"
            cmd = [
                uv_bin,
                "run",
                "--no-sync",
                "python",
                runner_script,
                "--host",
                host,
                "--port",
                port,
            ]

        self._proc = subprocess.Popen(cmd, cwd=str(self.install_dir), env=env)
        return True

    async def ensure_running(self, *, timeout_sec: float = 90.0) -> bool:
        if await self.is_running():
            return True
        if not self.is_installed():
            return False
        if not self.start_sidecar():
            return False
        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        while time.monotonic() < deadline:
            if await self.is_running():
                return True
            if self._proc is not None and self._proc.poll() is not None:
                return False
            await asyncio.sleep(1.0)
        return await self.is_running()

    def stop_sidecar(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            terminate_process_tree(self._proc.pid)
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    async def install_acestep(self) -> str:
        """Clone ACE-Step 1.5 and sync its isolated uv venv into `data/ace-step/`."""
        git_bin = shutil.which("git")
        uv_bin = shutil.which("uv")
        if not git_bin:
            raise RuntimeError("Не найден git — установите Git и повторите попытку.")
        if not uv_bin:
            raise RuntimeError("Не найден uv — установите uv и повторите попытку.")

        self.install_dir.parent.mkdir(parents=True, exist_ok=True)
        if not self.is_installed():
            res = await asyncio.to_thread(
                subprocess.run,
                [
                    git_bin,
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/ace-step/ACE-Step-1.5.git",
                    str(self.install_dir),
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"git clone ACE-Step 1.5 failed: {res.stderr[-300:]}")

        if not self.has_venv():
            res2 = await asyncio.to_thread(
                subprocess.run,
                [uv_bin, "sync"],
                cwd=str(self.install_dir),
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
            if res2.returncode != 0:
                raise RuntimeError(f"uv sync ACE-Step failed: {res2.stderr[-300:]}")
        return f"ACE-Step 1.5 установлен в {self.install_dir}"

    def build_release_payload(
        self,
        *,
        prompt: str,
        lyrics: str = "",
        language: str = "auto",
        duration_sec: float = 205.0,
        bpm: int | None = None,
        seed: int | None = None,
        key_scale: str = "",
        time_signature: str = "",
        shift: float = 3.0,
        infer_method: str = "ode",
        thinking: bool = True,
        use_cot_caption: bool = False,
        inference_steps: int = 10,
        guidance_scale: float = 8.0,
        batch_size: int = 1,
        audio_format: str = "mp3",
        task_type: str = "text2music",
        repainting_start: float | None = None,
        repainting_end: float | None = None,
        repaint_mode: str = "balanced",
        repaint_strength: float = 0.5,
        repaint_wav_crossfade_sec: float = 0.25,
        repaint_latent_crossfade_frames: int = 10,
        audio_cover_strength: float = 0.8,
        cover_noise_strength: float = 0.2,
        lm_temperature: float = 0.85,
        lm_cfg_scale: float = 2.0,
    ) -> dict[str, Any]:
        lang = (language or "auto").strip().lower()
        resolved_seed = (
            int(seed)
            if seed is not None and int(seed) >= 0
            else random.randint(1, 2_147_483_647)
        )
        method = infer_method.strip().lower() if infer_method else "ode"
        if method not in {"ode", "sde"}:
            method = "ode"
        t_type = (task_type or "text2music").strip().lower()
        if t_type not in {"text2music", "repaint", "cover", "cover-nofsq"}:
            t_type = "text2music"

        effective_thinking = bool(thinking) and t_type == "text2music"
        payload: dict[str, Any] = {
            "task_type": t_type,
            "prompt": prompt.strip(),
            "lyrics": lyrics.strip(),
            "audio_duration": float(duration_sec),
            "inference_steps": int(inference_steps),
            "guidance_scale": float(guidance_scale),
            "batch_size": max(1, min(4, int(batch_size))),
            "audio_format": audio_format,
            "use_random_seed": False,
            "seed": resolved_seed,
            "shift": float(shift),
            "infer_method": method,
            "thinking": effective_thinking,
            "use_cot_caption": bool(use_cot_caption) and effective_thinking,
            "use_cot_metas": effective_thinking,
            "lm_temperature": float(lm_temperature),
            "lm_cfg_scale": float(lm_cfg_scale),
            "lm_backend": "pt",
        }
        if bpm is not None and 30 <= bpm <= 300:
            payload["bpm"] = int(bpm)
        if key_scale and key_scale.strip():
            payload["key_scale"] = key_scale.strip()
        if time_signature and time_signature.strip():
            payload["time_signature"] = time_signature.strip()

        if t_type == "repaint":
            payload["repainting_start"] = (
                float(repainting_start) if repainting_start is not None else 0.0
            )
            if repainting_end is not None and float(repainting_end) > 0:
                payload["repainting_end"] = float(repainting_end)
            valid_modes = {"conservative", "balanced", "aggressive"}
            payload["repaint_mode"] = repaint_mode if repaint_mode in valid_modes else "balanced"
            payload["repaint_strength"] = max(0.0, min(1.0, float(repaint_strength)))
            payload["repaint_wav_crossfade_sec"] = max(
                0.0, min(5.0, float(repaint_wav_crossfade_sec))
            )
            payload["repaint_latent_crossfade_frames"] = max(
                0, min(100, int(repaint_latent_crossfade_frames))
            )
        elif t_type in {"cover", "cover-nofsq"}:
            payload["audio_cover_strength"] = max(0.0, min(1.0, float(audio_cover_strength)))
            payload["cover_noise_strength"] = max(0.0, min(1.0, float(cover_noise_strength)))

        if lang == "instrumental":
            payload["lyrics"] = "[Instrumental]"
            payload["vocal_language"] = "unknown"
            payload["use_cot_language"] = False
        elif lang == "auto":
            payload["vocal_language"] = detect_vocal_language(lyrics, prompt)
            payload["use_cot_language"] = False
        else:
            payload["vocal_language"] = lang
            payload["use_cot_language"] = False

        return payload

    async def submit_task(
        self,
        *,
        title: str,
        prompt: str,
        lyrics: str = "",
        language: str = "auto",
        duration_sec: float = 205.0,
        bpm: int | None = None,
        seed: int | None = None,
        key_scale: str = "",
        time_signature: str = "",
        shift: float = 3.0,
        infer_method: str = "ode",
        thinking: bool = True,
        use_cot_caption: bool = False,
        inference_steps: int = 10,
        guidance_scale: float = 8.0,
        batch_size: int = 1,
        audio_format: str = "mp3",
        task_type: str = "text2music",
        repainting_start: float | None = None,
        repainting_end: float | None = None,
        repaint_mode: str = "balanced",
        repaint_strength: float = 0.5,
        repaint_wav_crossfade_sec: float = 0.25,
        repaint_latent_crossfade_frames: int = 10,
        audio_cover_strength: float = 0.8,
        cover_noise_strength: float = 0.2,
        lm_temperature: float = 0.85,
        lm_cfg_scale: float = 2.0,
        src_audio_bytes: bytes | None = None,
        src_audio_filename: str = "src.mp3",
        ref_audio_bytes: bytes | None = None,
        ref_audio_filename: str = "ref.mp3",
    ) -> dict[str, Any]:
        payload = self.build_release_payload(
            prompt=prompt,
            lyrics=lyrics,
            language=language,
            duration_sec=duration_sec,
            bpm=bpm,
            seed=seed,
            key_scale=key_scale,
            time_signature=time_signature,
            shift=shift,
            infer_method=infer_method,
            thinking=thinking,
            use_cot_caption=use_cot_caption,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            batch_size=batch_size,
            audio_format=audio_format,
            task_type=task_type,
            repainting_start=repainting_start,
            repainting_end=repainting_end,
            repaint_mode=repaint_mode,
            repaint_strength=repaint_strength,
            repaint_wav_crossfade_sec=repaint_wav_crossfade_sec,
            repaint_latent_crossfade_frames=repaint_latent_crossfade_frames,
            audio_cover_strength=audio_cover_strength,
            cover_noise_strength=cover_noise_strength,
            lm_temperature=lm_temperature,
            lm_cfg_scale=lm_cfg_scale,
        )
        async with httpx.AsyncClient(timeout=60.0) as client:
            if src_audio_bytes or ref_audio_bytes:
                form_data = {
                    k: (str(v).lower() if isinstance(v, bool) else str(v))
                    for k, v in payload.items()
                    if v is not None
                }
                files: dict[str, tuple[str, bytes, str]] = {}
                if src_audio_bytes:
                    norm_src, norm_src_name = await asyncio.to_thread(
                        normalize_audio_for_acestep, src_audio_bytes, src_audio_filename
                    )
                    src_mime = (
                        "audio/wav"
                        if norm_src_name.endswith(".wav")
                        else "application/octet-stream"
                    )
                    files["src_audio"] = (norm_src_name, norm_src, src_mime)
                if ref_audio_bytes:
                    norm_ref, norm_ref_name = await asyncio.to_thread(
                        normalize_audio_for_acestep, ref_audio_bytes, ref_audio_filename
                    )
                    ref_mime = (
                        "audio/wav"
                        if norm_ref_name.endswith(".wav")
                        else "application/octet-stream"
                    )
                    files["ref_audio"] = (norm_ref_name, norm_ref, ref_mime)
                resp = await client.post(
                    f"{self.base_url}/release_task",
                    data=form_data,
                    files=files,
                )
            else:
                resp = await client.post(f"{self.base_url}/release_task", json=payload)
            resp.raise_for_status()
            body = resp.json()

        data = body.get("data") or {}
        task_id = str(data.get("task_id") or "")
        if not task_id:
            raise RuntimeError(f"ACE-Step did not return task_id: {body}")

        self._pending_meta[task_id] = {
            "title": title,
            "prompt": prompt.strip(),
            "lyrics": payload["lyrics"],
            "language": language,
            "vocal_language": str(payload.get("vocal_language") or ""),
            "duration_sec": float(duration_sec),
            "bpm": bpm,
            "seed": int(payload["seed"]),
            "key_scale": key_scale.strip(),
            "time_signature": time_signature.strip(),
            "shift": float(payload["shift"]),
            "infer_method": str(payload["infer_method"]),
            "thinking": bool(payload["thinking"]),
            "inference_steps": int(inference_steps),
            "guidance_scale": float(guidance_scale),
            "audio_format": audio_format,
            "task_type": str(payload["task_type"]),
            "repainting_start": payload.get("repainting_start"),
            "repainting_end": payload.get("repainting_end"),
            "repaint_mode": str(payload.get("repaint_mode") or ""),
            "repaint_strength": payload.get("repaint_strength"),
            "audio_cover_strength": payload.get("audio_cover_strength"),
            "cover_noise_strength": payload.get("cover_noise_strength"),
        }
        return {
            "task_id": task_id,
            "status": data.get("status", "queued"),
            "seed": int(payload["seed"]),
            "task_type": str(payload["task_type"]),
        }

    async def poll_task(self, task_id: str, gallery: MusicTrackGallery) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/query_result",
                json={"task_id_list": [task_id]},
            )
            resp.raise_for_status()
            body = resp.json()

        items = body.get("data") or []
        if not items:
            return {"task_id": task_id, "status": "running"}

        item = items[0]
        status_code = int(item.get("status", 0))
        first = _parse_acestep_result_item(item.get("result"))
        progress_text = str(item.get("progress_text") or "").strip()

        if status_code == 0:
            raw_prog = first.get("progress")
            progress_pct: float | None = None
            if isinstance(raw_prog, (int, float)):
                progress_pct = round(max(0.0, min(1.0, float(raw_prog))) * 100.0, 1)
            return {
                "task_id": task_id,
                "status": "running",
                "progress_pct": progress_pct,
                "stage": str(first.get("stage") or "running"),
                "progress_text": progress_text,
            }
        if status_code == 2:
            err_msg = (
                first.get("error")
                or body.get("error")
                or progress_text
                or f"Генерация завершилась с ошибкой (stage={first.get('stage', 'failed')})"
            )
            return {"task_id": task_id, "status": "failed", "error": str(err_msg).strip()}

        result_items = _parse_acestep_result_items(item.get("result"))
        valid_items = [r for r in result_items if r.get("file")]
        if not valid_items:
            return {"task_id": task_id, "status": "failed", "error": "Empty audio path in result"}

        meta = self._pending_meta.pop(task_id, {})
        saved_tracks: list[dict[str, Any]] = []
        base_title = str(meta.get("title") or meta.get("prompt") or "AI Track")
        base_seed = meta.get("seed")

        async with httpx.AsyncClient(timeout=90.0) as client:
            for idx, entry in enumerate(valid_items):
                file_url = str(entry.get("file") or "")
                full_url = file_url if file_url.startswith("http") else f"{self.base_url}{file_url}"
                audio_resp = await client.get(full_url)
                audio_resp.raise_for_status()
                audio_bytes = audio_resp.content

                metas = entry.get("metas") or {}
                item_title = (
                    f"{base_title} (вар. {idx + 1})" if len(valid_items) > 1 else base_title
                )
                item_seed = (
                    int(base_seed) + idx
                    if isinstance(base_seed, int) and len(valid_items) > 1
                    else base_seed
                )
                fallback_dur = (
                    _safe_float(meta.get("repainting_end"))
                    or _safe_float(metas.get("duration"))
                    or _safe_float(meta.get("duration_sec"))
                    or 0.0
                )
                resolved_bpm = _safe_int(metas.get("bpm")) or _safe_int(meta.get("bpm"))
                resolved_key = str(meta.get("key_scale") or metas.get("keyscale") or "")
                if resolved_key.upper() == "N/A":
                    resolved_key = ""
                resolved_ts = str(meta.get("time_signature") or metas.get("timesignature") or "")
                if resolved_ts.upper() == "N/A":
                    resolved_ts = ""
                track = gallery.save_track(
                    audio_bytes=audio_bytes,
                    ext=str(meta.get("audio_format") or "mp3"),
                    title=item_title,
                    prompt=str(meta.get("prompt") or entry.get("prompt") or ""),
                    lyrics=str(meta.get("lyrics") or entry.get("lyrics") or ""),
                    language=str(meta.get("language") or "auto"),
                    duration_sec=fallback_dur,
                    bpm=resolved_bpm,
                    model=str(entry.get("dit_model") or "acestep-v15-turbo"),
                    seed=item_seed,
                    inference_steps=int(meta.get("inference_steps") or 10),
                    thinking=bool(meta.get("thinking", False)),
                    key_scale=resolved_key,
                    time_signature=resolved_ts,
                    shift=float(meta.get("shift") or 3.0),
                    infer_method=str(meta.get("infer_method") or "ode"),
                    vocal_language=str(meta.get("vocal_language") or ""),
                    task_type=str(meta.get("task_type") or "text2music"),
                    guidance_scale=float(meta.get("guidance_scale") or 8.0),
                    repainting_start=meta.get("repainting_start"),
                    repainting_end=meta.get("repainting_end"),
                    repaint_mode=str(meta.get("repaint_mode") or ""),
                    repaint_strength=meta.get("repaint_strength"),
                    audio_cover_strength=meta.get("audio_cover_strength"),
                    cover_noise_strength=meta.get("cover_noise_strength"),
                )
                saved_tracks.append(track.to_dict())

        return {
            "task_id": task_id,
            "status": "succeeded",
            "track": saved_tracks[0],
            "tracks": saved_tracks,
        }


# ==================== OPTIONAL OLLAMA INTEGRATION (LYRICIST & VRAM UNLOAD) ====================

_LYRICS_LANG_LABELS: dict[str, tuple[str, str]] = {
    "ru": (
        "на русском языке",
        "ОБЯЗАТЕЛЬНО пиши название (title) и весь текст песни (lyrics) СТРОГО на русском языке "
        "(кириллицей). Английским должны быть ТОЛЬКО теги в поле style и структурные метки "
        "[verse], [chorus], [bridge], [outro].",
    ),
    "en": ("in English", "Write the title and full lyrics strictly in natural English."),
    "ja": ("in Japanese", "Write the title and full lyrics strictly in Japanese."),
    "de": ("in German", "Write the title and full lyrics strictly in German."),
    "es": ("in Spanish", "Write the title and full lyrics strictly in Spanish."),
    "fr": ("in French", "Write the title and full lyrics strictly in French."),
    "zh": ("in Chinese", "Write the title and full lyrics strictly in Chinese."),
    "ko": ("in Korean", "Write the title and full lyrics strictly in Korean."),
    "it": ("in Italian", "Write the title and full lyrics strictly in Italian."),
}


def resolve_lyrics_language(idea: str, language: str = "auto") -> str:
    lang = (language or "auto").strip().lower()
    if lang in ("", "auto", "instrumental"):
        return detect_vocal_language(idea, "")
    return lang


async def check_ollama_status(settings: Settings) -> dict[str, Any]:
    base = settings.ollama.base_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            ps = await client.get(f"{base}/api/ps")
            tags = await client.get(f"{base}/api/tags")
            loaded = [
                {
                    "name": str(m.get("name") or ""),
                    "vram_mb": int(int(m.get("size_vram") or 0) / (1024 * 1024)),
                }
                for m in (ps.json().get("models") or [])
                if ps.status_code == 200
            ]
            available = [
                str(m.get("name") or "")
                for m in (tags.json().get("models") or [])
                if tags.status_code == 200 and m.get("name")
            ]
            return {"running": True, "loaded": loaded, "available": available}
    except Exception:
        return {"running": False, "loaded": [], "available": []}


async def unload_ollama_models(settings: Settings) -> int:
    """Ask local Ollama (if running) to release VRAM (`keep_alive: 0`) before heavy music gen."""
    st = await check_ollama_status(settings)
    if not st["running"] or not st["loaded"]:
        return 0
    base = settings.ollama.base_url.rstrip("/")
    count = 0
    async with httpx.AsyncClient(timeout=10.0) as client:
        for m in st["loaded"]:
            name = m.get("name")
            if not name:
                continue
            try:
                await client.post(
                    f"{base}/api/generate",
                    json={"model": name, "keep_alive": 0},
                )
                count += 1
            except Exception:
                continue
    return count


async def generate_song_lyrics_with_ollama(
    settings: Settings,
    *,
    idea: str,
    language: str = "auto",
    style: str = "",
) -> dict[str, str]:
    st = await check_ollama_status(settings)
    if not st["running"]:
        raise RuntimeError(
            "Локальная Ollama не запущена (127.0.0.1:11434). "
            "Вы можете писать текст песни вручную или выбрать готовый текст из библиотеки стилей."
        )
    model = settings.ollama.default_model
    avail = st.get("available") or []
    if avail and not any(
        n == model or n == f"{model}:latest" or n.split(":")[0] == model for n in avail
    ):
        non_vis = [n for n in avail if "vision" not in n.lower() and "vl" not in n.lower()]
        model = non_vis[0] if non_vis else avail[0]

    resolved_lang = resolve_lyrics_language(idea, language)
    lang_phrase, strict_rule = _LYRICS_LANG_LABELS.get(
        resolved_lang,
        (
            f"на языке '{resolved_lang}'",
            f"Пиши название (title) и весь текст песни (lyrics) строго на языке '{resolved_lang}'.",
        ),
    )
    sys_msg = (
        "Ты профессиональный поэт-песенник. Ответь СТРОГО в JSON формате без markdown-обёрток:\n"
        '{"title": "Название песни", '
        '"style": "genre, mood, instruments, vocal type in English", '
        '"lyrics": "[verse]\\n...\\n\\n[chorus]\\n..."}\n'
        f"{strict_rule}"
    )
    user_msg = (
        f"Напиши полноценную душевную песню на 3–4 минуты {lang_phrase} по идее: «{idea}».\n"
        f"Предпочтительный стиль: {style or 'подбери сам на английском'}.\n"
        f"Помни: {strict_rule}"
    )
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{settings.ollama.base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "think": False,
                "stream": False,
                "options": {"temperature": 0.85, "num_predict": 1400},
            },
        )
        resp.raise_for_status()
        raw = str(resp.json().get("message", {}).get("content") or "").strip()

    s_i = raw.find("{")
    e_i = raw.rfind("}")
    if s_i != -1 and e_i > s_i:
        try:
            obj = json.loads(raw[s_i : e_i + 1])
            return {
                "title": str(obj.get("title") or idea[:40]).strip(),
                "style": str(obj.get("style") or style).strip(),
                "lyrics": str(obj.get("lyrics") or "").strip(),
                "resolved_language": resolved_lang,
            }
        except Exception:
            pass
    return {
        "title": idea[:40].strip() or "Новая песня",
        "style": style,
        "lyrics": raw,
        "resolved_language": resolved_lang,
    }


def humanize_acestep_progress(
    *,
    stage: str = "",
    progress_text: str = "",
    progress_pct: float | None = None,
) -> str:
    """Convert raw ACE-Step 1.5 logs/prompts into calm, human-friendly Russian status text."""
    raw = f"{stage} {progress_text}".strip()
    low = raw.lower()

    # Extract explicit step counter like "step 4/10" or "4/12" (avoiding timestamps like 12:20:51)
    step_str = ""
    m_step = re.search(r"(?:step|шаг|iter|it)?\s*(\d{1,3})\s*/\s*(\d{1,3})\b", low)
    if m_step:
        cur_s, tot_s = int(m_step.group(1)), int(m_step.group(2))
        if 1 <= tot_s <= 200 and 0 <= cur_s <= tot_s:
            step_str = f" (шаг {cur_s} из {tot_s})"

    pct_val: int | None = None
    if isinstance(progress_pct, (int, float)) and 0 < progress_pct <= 100:
        pct_val = int(round(progress_pct))
    else:
        m_pct = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", low)
        if m_pct:
            v = int(round(float(m_pct.group(1))))
            if 0 < v <= 100:
                pct_val = v
    pct_str = f" ({pct_val}%)" if (pct_val is not None and not step_str) else ""
    suffix = step_str or pct_str

    if any(k in low for k in ("queued", "pending", "waiting", "очеред")):
        return "⏳ Задача в очереди на генерацию..."
    if any(
        k in low
        for k in (
            "phase=codes",
            "semantic token",
            "audio code",
            "cfg unconditional",
            "cfg conditional",
            "negative_prompt",
            "no user input",
            "<|im_start|>",
            "lm_generate",
        )
    ):
        return f"🎼 Сочинение мелодии и вокальной партии (5Hz LM){suffix}..."
    if any(
        k in low
        for k in (
            "phase=cot",
            "chain-of-thought",
            "thinking",
            "metadata",
            "caption",
            "plan",
        )
    ):
        return f"🧠 Планирование структуры и гармонии песни{suffix}..."
    if any(
        k in low
        for k in (
            "dit",
            "diffusion",
            "denois",
            "sampling",
            "infer",
            "ode",
            "sde",
            "repaint",
            "cover",
        )
    ):
        return f"🎛️ Прорисовка аранжировки и вокала на GPU{suffix}..."
    if any(k in low for k in ("vae", "decode", "vocoder", "waveform", "detoken")):
        return f"🔊 Декодирование трека в стерео-аудио (VAE){suffix}..."
    if any(
        k in low for k in ("saving", "encode", "ffmpeg", "export", "postprocess", "mp3", "flac")
    ):
        return "💾 Сохранение и кодирование аудиофайла..."
    if any(k in low for k in ("loading", "checkpoint", "init", "warming", "model")):
        return "⚙️ Загрузка весов нейросети в видеопамять..."

    # Never leak raw log lines, timestamps, system prompts, or English debug output
    tech_re = (
        r"\|\s*(?:info|debug|warning|error)\s*\||<\|.*?\|>|"
        r"\b(?:prompt|tensor|cuda|batch|torch|kwargs|traceback|running)\b|\d{2}:\d{2}:\d{2}"
    )
    looks_technical = bool(re.search(tech_re, low))
    clean_txt = progress_text.strip()
    if clean_txt and not looks_technical and len(clean_txt) <= 80 and re.search(r"[а-яё]", low):
        return clean_txt

    if suffix:
        return f"🎵 Генерация трека на GPU{suffix}..."
    return "🎵 Генерация трека на GPU..."
