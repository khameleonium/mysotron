"""Tests for Mysotrot standalone AI Music Studio."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from mysotrot.builder import build_custom_style_prompt
from mysotrot.client import (
    AceStepClient,
    MusicTrackGallery,
    humanize_acestep_progress,
    resolve_lyrics_language,
)
from mysotrot.config import Settings
from mysotrot.server import create_app


def test_mysotrot_api_styles_builder_gallery_and_presets(tmp_path: Path) -> None:
    cfg = Settings(project_root=tmp_path)
    cfg.app.data_dir = str(tmp_path / "data")
    cfg.app.models_dir = str(tmp_path / "models")
    cfg.acestep.install_dir = str(tmp_path / "data" / "ace-step")
    cfg.acestep.checkpoints_dir = str(tmp_path / "models" / "ace-step")

    app = create_app(cfg)
    client = TestClient(app)

    # 1. Health & UI page
    assert client.get("/health").json()["app"] == "Mysotrot"
    html = client.get("/").text
    assert "Mysotrot" in html
    assert 'id="drawerBuilder"' in html

    # 2. All 55 detailed styles + 9 categories + search (zero artist names in prompts)
    st_resp = client.get("/api/music/styles")
    assert st_resp.status_code == 200
    body = st_resp.json()
    assert len(body["categories"]) == 9
    assert len(body["styles"]) == 55
    assert all(
        30 <= s["bpm"] <= 300
        and 6.0 <= s["guidance_scale"] <= 12.0
        and len(s["prompt"]) >= 160
        and s["sample_title"]
        and "[verse" in s["sample_lyrics"]
        for s in body["styles"]
    )
    assert len(client.get("/api/music/styles?category=chanson").json()["styles"]) == 3
    for s in body["styles"]:
        p_low = s["prompt"].lower()
        for forbidden in ("бутырк", "круг", "цой", "кино", "butyrka", "krug", "tsoi", "kino"):
            assert forbidden not in p_low
    assert len(client.get("/api/music/styles?category=duets").json()["styles"]) == 11
    assert any(
        s["id"] == "love_metal_him"
        for s in client.get("/api/music/styles?q=him").json()["styles"]
    )

    # 3. Style Prompt Constructor API & deterministic builder
    b_cat = client.get("/api/music/builder-options").json()
    assert len(b_cat["genres"]) >= 25
    assert len(b_cat["vocals"]) >= 20
    assert len(b_cat["instruments"]) >= 25

    built = build_custom_style_prompt(
        genres=["black_metal", "gothic_metal"],
        vocals=["male_guttural_growl"],
        vocal_strictness="strict_extreme",
        instruments=["tremolo_guitars", "blast_beats", "pipe_organ"],
        moods=["cold_grim"],
    )
    assert "genre fusion" in built["prompt"]
    assert built["guidance_scale"] >= 9.8
    assert built["thinking"] is False

    # 4. Track Gallery CRUD + audio download + recipe
    gallery = MusicTrackGallery(tmp_path / "data" / "music")
    saved = gallery.save_track(
        audio_bytes=b"ID3test-mysotrot",
        ext="mp3",
        title="Пепел северной зимы",
        prompt="raw black metal",
        lyrics="[verse]\nШторм",
        language="ru",
        duration_sec=180.0,
        bpm=174,
        seed=991122,
        guidance_scale=10.0,
    )
    tracks = client.get("/api/music/tracks").json()["tracks"]
    found = next(t for t in tracks if t["id"] == saved.id)
    assert found["seed"] == 991122
    assert found["audio_path"].endswith(saved.audio_filename)
    assert client.post("/api/music/tracks/nonexistent/reveal").status_code == 404
    audio_r = client.get(f"/api/music/tracks/{saved.id}/audio")
    assert audio_r.status_code == 200 and audio_r.content == b"ID3test-mysotrot"
    assert client.delete(f"/api/music/tracks/{saved.id}").status_code == 200

    # 5. Persistent UI state & Named Presets & Folders
    assert client.put("/api/studio/state", json={"composer": {"bpm": 174}}).status_code == 200
    assert client.get("/api/studio/state").json()["state"]["composer"]["bpm"] == 174

    pr = client.post(
        "/api/studio/presets",
        json={"name": "Мой Black Metal", "config": {"bpm": 174, "guidance_scale": 10.0}},
    ).json()["preset"]
    assert any(x["id"] == pr["id"] for x in client.get("/api/studio/presets").json()["presets"])
    assert client.delete(f"/api/studio/presets/{pr['id']}").status_code == 200

    folders = client.get("/api/storage/folders").json()["folders"]
    assert len(folders) == 4

    # 6. Humanized ACE-Step progress status (never leaks raw CFG/prompt logs)
    raw_log = (
        "12:20:51 | INFO | CFG unconditional prompt (phase=codes, is_batch=False, "
        "negative_prompt='NO USER INPUT'): <|im_start|>system # Instruction "
        "Generate audio semantic tokens based on the given conditions: <|im_end|>"
    )
    nice = humanize_acestep_progress(progress_text=raw_log)
    assert "<|im_start|>" not in nice and "NO USER INPUT" not in nice and "INFO" not in nice
    assert "Сочинение мелодии" in nice
    assert "шаг 4 из 10" in humanize_acestep_progress(progress_text="diffusion step 4/10")


def test_payload_builder_and_language_detection(tmp_path: Path) -> None:
    cfg = Settings(project_root=tmp_path)
    cfg.app.data_dir = str(tmp_path / "data")
    cfg.app.models_dir = str(tmp_path / "models")
    ac = AceStepClient(cfg)

    p = ac.build_release_payload(
        prompt="raw black metal",
        lyrics="Северный шторм",
        language="auto",
        guidance_scale=10.0,
        thinking=False,
    )
    assert p["vocal_language"] == "ru"
    assert p["guidance_scale"] == 10.0
    assert p["thinking"] is False
    assert isinstance(p["seed"], int) and p["seed"] > 0

    inst = ac.build_release_payload(prompt="orchestral", lyrics="x", language="instrumental")
    assert inst["lyrics"] == "[Instrumental]" and inst["vocal_language"] == "unknown"

    assert resolve_lyrics_language("Ночная дорога", "auto") == "ru"
    assert resolve_lyrics_language("Midnight drive", "auto") == "en"
