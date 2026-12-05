import json

from sumikoe.i18n import STRINGS
from sumikoe.ui import execute, format_rejected, language_updates, preview_for
from tests.media import dialogue_bursts, write_wav


def test_both_languages_cover_the_same_keys():
    assert set(STRINGS["ja"]) == set(STRINGS["en"])
    assert STRINGS["ja"]["toggle"] == "English"
    assert "Demucs" in STRINGS["ja"]["order"]
    assert "Demucs" in STRINGS["en"]["order"]
    assert "gsep_dme_dtrack_v1" in STRINGS["ja"]["mode_info"]
    assert "gsep_dme_dtrack_v1" in STRINGS["en"]["mode_info"]


def test_language_toggle_covers_every_label():
    updates = language_updates(
        "en",
        "dme",
        {"previews": {}, "rejected": [], "banner": ""},
        STRINGS["ja"]["idle"],
    )
    assert len(updates) == 49
    assert updates[0]["value"] == "日本語"
    assert updates[-1]["value"] == STRINGS["en"]["idle"]
    kept = language_updates("en", "dme", {"previews": {}, "rejected": [], "banner": ""}, "1 file, 1 clip")
    assert kept[-1].get("value") is None


def test_ui_run_is_mocked_and_does_not_echo_the_key(tmp_path):
    secret = "super-secret-key-xyz"
    wav = write_wav(tmp_path / "drama.wav", dialogue_bursts())
    status, state = execute(
        [str(wav)],
        "dme",
        True,
        True,
        secret,
        False,
        False,
        False,
        2,
        15,
        8,
        350,
        44100,
        True,
        -20,
        6,
        "cpu",
        0,
        "ja",
        tmp_path / "work",
    )
    dumped = json.dumps(state, ensure_ascii=False) + status
    assert secret not in dumped
    assert "クリップ" in status
    assert "モック" in state["banner"]
    assert "モック" not in status
    assert state["zip"]
    view = preview_for(state, "drama.wav", None, "ja")
    assert view["extracted"]
    assert view["isolate_after"]
    assert view["gaudio_after"]
    assert view["clip_audio"]
    assert "モック" in view["gaudio_note"]
    assert "破棄" in format_rejected([], "ja") or format_rejected([], "ja")


def test_ui_refuses_a_live_call_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GAUDIO_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    wav = write_wav(tmp_path / "drama.wav", dialogue_bursts())
    status, state = execute(
        [str(wav)],
        "dme",
        False,
        True,
        "",
        False,
        False,
        False,
        2,
        15,
        8,
        350,
        44100,
        True,
        -20,
        6,
        "cpu",
        0,
        "en",
        tmp_path / "work",
        separator_name="gaudio",
    )
    assert "API key" in status
    assert state["zip"] is None
