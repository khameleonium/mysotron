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


def test_music_stream_sequential_generation(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import time

    from mysotrot import server as mysotrot_server

    cfg = Settings(project_root=tmp_path)
    cfg.app.data_dir = str(tmp_path / "data")
    cfg.app.models_dir = str(tmp_path / "models")
    cfg.acestep.install_dir = str(tmp_path / "data" / "ace-step")
    cfg.acestep.checkpoints_dir = str(tmp_path / "models" / "ace-step")

    app = create_app(cfg)
    mc = app.state.music_client
    gallery = app.state.gallery

    orig_sleep = asyncio.sleep

    async def _fast_sleep(_delay: float) -> None:
        await orig_sleep(0.01)

    monkeypatch.setattr(mysotrot_server.asyncio, "sleep", _fast_sleep)

    async def _fake_running() -> bool:
        return True

    mc.is_running = _fake_running  # type: ignore[method-assign]

    for fixed_seed, expected_seeds in [(100, [100, 101, 102]), (None, [None, None, None])]:
        calls: list[tuple[str, int | None]] = []
        created_by_tid: dict[str, dict[str, object]] = {}

        async def _fake_submit(
            *,
            title: str = "",
            seed: int | None = None,
            _calls: list[tuple[str, int | None]] = calls,
            _created: dict[str, dict[str, object]] = created_by_tid,
            **kwargs,
        ) -> dict[str, object]:
            idx = len(_calls) + 1
            _calls.append((title, seed))
            tid = f"ace_tid_{idx}"
            actual_seed = seed if seed is not None else 5000 + idx
            saved = gallery.save_track(
                audio_bytes=b"ID3stream-test",
                ext="mp3",
                title=title,
                prompt=str(kwargs.get("prompt") or "test"),
                lyrics=str(kwargs.get("lyrics") or ""),
                language="ru",
                duration_sec=30.0,
                seed=actual_seed,
            )
            _created[tid] = saved.to_dict()
            return {"task_id": tid, "status": "queued", "seed": actual_seed}

        async def _fake_poll(
            ace_tid: str,
            _gallery,
            _created: dict[str, dict[str, object]] = created_by_tid,
        ) -> dict[str, object]:
            tr = _created[ace_tid]
            return {"task_id": ace_tid, "status": "succeeded", "track": tr, "tracks": [tr]}

        mc.submit_task = _fake_submit  # type: ignore[method-assign]
        mc.poll_task = _fake_poll  # type: ignore[method-assign]

        with TestClient(app) as client:
            resp = client.post(
                "/api/music/generate",
                json={
                    "title": "Ночь",
                    "prompt": "synthwave rock",
                    "lyrics": "[verse]\nТест",
                    "language": "ru",
                    "duration_sec": 30,
                    "seed": fixed_seed,
                    "stream_count": 3,
                    "auto_unload_ollama": False,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["stream_count"] == 3
            act_id = data["activity_id"]

            item = None
            for _ in range(100):
                act_data = client.get("/api/activity").json()
                all_items = (act_data.get("active") or []) + (act_data.get("recent") or [])
                item = next((x for x in all_items if x["id"] == act_id), None)
                if item and item["status"] in {"succeeded", "failed", "cancelled"}:
                    break
                time.sleep(0.02)

            assert item is not None
            assert item["status"] == "succeeded", item
            assert "3 из 3" in item["detail"]
            assert [c[0] for c in calls] == ["Ночь #1", "Ночь #2", "Ночь #3"]
            assert [c[1] for c in calls] == expected_seeds


def test_favorites_friendly_filenames_export_and_copy_file(tmp_path: Path, monkeypatch) -> None:
    import json
    import os
    import re

    from mysotrot import server as mysotrot_server

    cfg = Settings(project_root=tmp_path)
    cfg.app.data_dir = str(tmp_path / "data")
    cfg.app.models_dir = str(tmp_path / "models")
    cfg.acestep.install_dir = str(tmp_path / "data" / "ace-step")
    cfg.acestep.checkpoints_dir = str(tmp_path / "models" / "ace-step")

    copied_paths: list[Path] = []

    def _fake_clip(p: Path) -> bool:
        copied_paths.append(p)
        return True

    monkeypatch.setattr(mysotrot_server, "copy_file_to_clipboard", _fake_clip)

    app = create_app(cfg)
    gallery = app.state.gallery

    t1 = gallery.save_track(
        audio_bytes=b"ID3one",
        ext="mp3",
        title="Осенний: ветер/ночь?",
        prompt="rock",
        lyrics="a",
        language="ru",
        duration_sec=30.0,
    )
    assert re.match(r"^Осенний ветер ночь_\d{8}-\d{6}\.mp3$", t1.audio_filename)
    assert t1.friendly_filename() == t1.audio_filename

    t2 = gallery.save_track(
        audio_bytes=b"ID3two",
        ext="mp3",
        title="Второй трек",
        prompt="pop",
        lyrics="b",
        language="ru",
        duration_sec=30.0,
    )
    # Give t2 a newer mtime so gallery order is [t2, t1]
    meta1 = gallery.music_dir / f"{t1.id}.json"
    meta2 = gallery.music_dir / f"{t2.id}.json"
    os.utime(meta1, (1_700_000_000, 1_700_000_000))
    os.utime(meta2, (1_700_000_100, 1_700_000_100))

    # Legacy song_* track uses friendly download filename & staging copy
    legacy_id = "song_1700000050_abc123"
    (gallery.music_dir / f"{legacy_id}.mp3").write_bytes(b"ID3legacy")
    (gallery.music_dir / f"{legacy_id}.json").write_text(
        json.dumps(
            {
                "id": legacy_id,
                "title": "Старый хит",
                "prompt": "synth",
                "lyrics": "",
                "language": "ru",
                "duration_sec": 30.0,
                "bpm": 120,
                "audio_filename": f"{legacy_id}.mp3",
                "created_at": 1_700_000_050.0,
            }
        ),
        encoding="utf-8",
    )
    os.utime(gallery.music_dir / f"{legacy_id}.json", (1_700_000_050, 1_700_000_050))

    with TestClient(app) as client:
        # Toggle favorite on t1 -> order must remain [t2, legacy, t1]
        fav_r = client.post(f"/api/music/tracks/{t1.id}/favorite", json={})
        assert fav_r.status_code == 200 and fav_r.json()["favorite"] is True
        listed = client.get("/api/music/tracks").json()["tracks"]
        assert [x["id"] for x in listed[:3]] == [t2.id, legacy_id, t1.id]
        t1_item = next(x for x in listed if x["id"] == t1.id)
        assert t1_item["favorite"] is True
        assert t1_item["download_filename"] == t1.audio_filename

        leg_item = next(x for x in listed if x["id"] == legacy_id)
        assert re.match(r"^Старый хит_\d{8}-\d{6}\.mp3$", leg_item["download_filename"])

        # Copy-file for new track uses direct path; legacy track stages friendly copy
        cp1 = client.post(f"/api/music/tracks/{t1.id}/copy-file")
        assert cp1.status_code == 200 and cp1.json()["filename"] == t1.audio_filename
        cp_leg = client.post(f"/api/music/tracks/{legacy_id}/copy-file")
        assert cp_leg.status_code == 200
        assert cp_leg.json()["filename"] == leg_item["download_filename"]
        assert len(copied_paths) == 2
        assert copied_paths[1].parent.name == "clipboard_share"

        # Export config + single track + all favorites
        export_dir = tmp_path / "my_exports"
        put_cfg = client.put("/api/music/export/config", json={"export_dir": str(export_dir)})
        assert put_cfg.status_code == 200
        assert client.get("/api/music/export/config").json()["export_dir"] == str(
            export_dir.resolve()
        )

        exp_one = client.post(f"/api/music/tracks/{t2.id}/export", json={})
        assert exp_one.status_code == 200
        assert (export_dir / t2.audio_filename).is_file()

        exp_favs = client.post("/api/music/export/favorites", json={})
        assert exp_favs.status_code == 200
        assert exp_favs.json()["count"] == 1
        assert exp_favs.json()["files"] == [t1.audio_filename]
        assert (export_dir / t1.audio_filename).is_file()

        # Audio download filename uses friendly name
        aud_leg = client.get(f"/api/music/tracks/{legacy_id}/audio")
        assert aud_leg.status_code == 200
        cd = aud_leg.headers.get("content-disposition", "")
        assert leg_item["download_filename"] in cd or "filename*=" in cd


def test_bulk_track_actions_status_features_and_stream_retry(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import time

    from mysotrot import server as mysotrot_server

    cfg = Settings(project_root=tmp_path)
    cfg.app.data_dir = str(tmp_path / "data")
    cfg.app.models_dir = str(tmp_path / "models")
    cfg.acestep.install_dir = str(tmp_path / "data" / "ace-step")
    cfg.acestep.checkpoints_dir = str(tmp_path / "models" / "ace-step")

    app = create_app(cfg)
    gallery = app.state.gallery
    mc = app.state.music_client

    orig_sleep = asyncio.sleep

    async def _fast_sleep(_delay: float) -> None:
        await orig_sleep(0.01)

    monkeypatch.setattr(mysotrot_server.asyncio, "sleep", _fast_sleep)

    with TestClient(app) as client:
        st = client.get("/api/music/status").json()
        assert "stream_generation" in st["features"]
        assert "bulk_actions" in st["features"]
        assert isinstance(st["backend_outdated"], bool)
        assert st["backend_outdated"] is False

        t1 = gallery.save_track(
            audio_bytes=b"ID3a", ext="mp3", title="A", prompt="p", lyrics="",
            language="ru", duration_sec=30.0,
        )
        t2 = gallery.save_track(
            audio_bytes=b"ID3b", ext="mp3", title="B", prompt="p", lyrics="",
            language="ru", duration_sec=30.0,
        )
        t3 = gallery.save_track(
            audio_bytes=b"ID3c", ext="mp3", title="C", prompt="p", lyrics="",
            language="ru", duration_sec=30.0,
        )

        # Bulk favorite on [t1, t2]
        bf = client.post(
            "/api/music/tracks/bulk-favorite",
            json={"track_ids": [t1.id, t2.id, t1.id], "favorite": True},
        )
        assert bf.status_code == 200 and bf.json()["count"] == 2
        assert gallery.get_track(t1.id).favorite is True
        assert gallery.get_track(t2.id).favorite is True
        assert gallery.get_track(t3.id).favorite is False

        # Bulk export
        exp_dir = tmp_path / "bulk_out"
        be = client.post(
            "/api/music/tracks/bulk-export",
            json={"track_ids": [t1.id, t3.id], "export_dir": str(exp_dir)},
        )
        assert be.status_code == 200 and be.json()["count"] == 2
        assert (exp_dir / t1.audio_filename).is_file()
        assert (exp_dir / t3.audio_filename).is_file()

        # Bulk delete [t1, t2]
        bd = client.post(
            "/api/music/tracks/bulk-delete",
            json={"track_ids": [t1.id, t2.id]},
        )
        assert bd.status_code == 200 and bd.json()["count"] == 2
        assert gallery.get_track(t1.id) is None
        assert gallery.get_track(t2.id) is None
        assert gallery.get_track(t3.id) is not None

        # Overnight stream resilience: transient poll_task failure retries & completes 3/3
        async def _fake_running() -> bool:
            return True

        created_by_tid: dict[str, dict[str, object]] = {}
        poll_attempts: dict[str, int] = {}

        async def _fake_submit(*, title: str = "", seed: int | None = None, **kwargs):
            tid = f"retry_tid_{len(created_by_tid) + 1}"
            saved = gallery.save_track(
                audio_bytes=b"ID3r", ext="mp3", title=title,
                prompt=str(kwargs.get("prompt") or "p"), lyrics="",
                language="ru", duration_sec=30.0, seed=seed or 777,
            )
            created_by_tid[tid] = saved.to_dict()
            return {"task_id": tid, "status": "queued", "seed": seed or 777}

        async def _flaky_poll(ace_tid: str, _gallery):
            poll_attempts[ace_tid] = poll_attempts.get(ace_tid, 0) + 1
            if poll_attempts[ace_tid] == 1:
                raise RuntimeError("transient timeout")
            tr = created_by_tid[ace_tid]
            return {"task_id": ace_tid, "status": "succeeded", "track": tr, "tracks": [tr]}

        mc.is_running = _fake_running  # type: ignore[method-assign]
        mc.submit_task = _fake_submit  # type: ignore[method-assign]
        mc.poll_task = _flaky_poll  # type: ignore[method-assign]

        r = client.post(
            "/api/music/generate",
            json={
                "title": "Ретрай",
                "prompt": "rock",
                "lyrics": "[verse]\nТ",
                "language": "ru",
                "duration_sec": 30,
                "stream_count": 3,
                "auto_unload_ollama": False,
            },
        )
        assert r.status_code == 200
        act_id = r.json()["activity_id"]
        item = None
        for _ in range(100):
            act = client.get("/api/activity").json()
            all_items = (act.get("active") or []) + (act.get("recent") or [])
            item = next((x for x in all_items if x["id"] == act_id), None)
            if item and item["status"] in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        assert item is not None and item["status"] == "succeeded", item
        assert "3 из 3" in item["detail"]
        assert all(v == 2 for v in poll_attempts.values())


def test_custom_and_editable_style_templates(tmp_path: Path) -> None:
    from mysotrot.styles import MusicStyleStore

    cfg = Settings(project_root=tmp_path)
    cfg.app.data_dir = str(tmp_path / "data")
    cfg.app.models_dir = str(tmp_path / "models")
    cfg.acestep.install_dir = str(tmp_path / "data" / "ace-step")
    cfg.acestep.checkpoints_dir = str(tmp_path / "models" / "ace-step")

    app = create_app(cfg)
    with TestClient(app) as client:
        st = client.get("/api/music/status").json()
        assert "style_editor" in st["features"]

        orig_all = client.get("/api/music/styles").json()["styles"]
        orig_synth = next(s for s in orig_all if s["id"] == "synthwave_rock")
        assert orig_synth["is_custom"] is False and orig_synth["is_modified"] is False

        # 1. Create custom style template -> appears first with is_custom=True
        cr = client.post(
            "/api/music/styles",
            json={
                "name": "Мой Ночной Драйв",
                "category": "synth",
                "description": "Свой тест",
                "prompt": "dreamy synthwave, strictly clean vocals",
                "recommended_language": "ru",
                "bpm": 122,
                "duration_sec": 180,
                "inference_steps": 12,
                "guidance_scale": 8.5,
                "thinking": True,
                "tags": ["ночь", "драйв"],
                "sample_idea": "Ночная трасса",
                "sample_title": "Трасса",
                "sample_lyrics": "[verse]\nЕдем в ночь",
            },
        )
        assert cr.status_code == 200
        custom_id = cr.json()["style"]["id"]
        assert cr.json()["style"]["is_custom"] is True
        after_cr = client.get("/api/music/styles").json()["styles"]
        assert after_cr[0]["id"] == custom_id
        assert (tmp_path / "data" / "custom_styles.json").is_file()

        # 2. Update custom style lyrics & prompt
        up_c = client.put(
            f"/api/music/styles/{custom_id}",
            json={
                "name": "Мой Ночной Драйв v2",
                "category": "synth",
                "prompt": "updated synthwave prompt",
                "sample_lyrics": "[verse]\nНовый текст",
                "bpm": 128,
            },
        )
        assert up_c.status_code == 200
        assert up_c.json()["style"]["sample_lyrics"] == "[verse]\nНовый текст"
        assert up_c.json()["style"]["bpm"] == 128

        # 3. Edit built-in template -> is_modified=True & persisted across store reload
        up_b = client.put(
            "/api/music/styles/synthwave_rock",
            json={
                "name": orig_synth["name"],
                "category": "synth",
                "prompt": "my edited synthwave rock prompt",
                "sample_lyrics": "[verse]\nОтредактированный куплет",
            },
        )
        assert up_b.status_code == 200
        assert up_b.json()["style"]["is_modified"] is True
        reloaded = MusicStyleStore(tmp_path / "data").get_style("synthwave_rock")
        assert reloaded is not None and reloaded["is_modified"] is True
        assert reloaded["prompt"] == "my edited synthwave rock prompt"
        assert reloaded["sample_lyrics"] == "[verse]\nОтредактированный куплет"

        # Custom filter returns both custom + modified built-in
        custom_only = client.get("/api/music/styles?category=custom").json()["styles"]
        assert {s["id"] for s in custom_only} == {custom_id, "synthwave_rock"}

        # 4. Reset built-in override restores original prompt
        rst = client.delete("/api/music/styles/synthwave_rock")
        assert rst.status_code == 200 and rst.json()["action"] == "reset"
        assert rst.json()["style"]["is_modified"] is False
        assert rst.json()["style"]["prompt"] == orig_synth["prompt"]

        # 5. Delete custom template
        dl = client.delete(f"/api/music/styles/{custom_id}")
        assert dl.status_code == 200 and dl.json()["action"] == "deleted"
        assert not any(
            s["id"] == custom_id for s in client.get("/api/music/styles").json()["styles"]
        )
