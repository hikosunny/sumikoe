from sumikoe.cli import build_parser, main
from sumikoe.secrets import resolve_api_key
from tests.media import dialogue_bursts, mux_video, write_wav


def test_dialogue_mode_is_the_default():
    args = build_parser().parse_args(["process", "episode.mkv", "-o", "out"])
    assert args.gaudio_mode == "dme"
    assert args.separator is None
    assert args.skip_isolate is False
    assert args.skip_gaudio is False
    assert args.mock_gaudio is False
    assert args.mock_isolate is False


def test_missing_key_fails_without_printing_a_secret(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GAUDIO_API_KEY", raising=False)
    code = main(["process", "missing.wav", "-o", str(tmp_path / "out"), "--lang", "en", "--separator", "gaudio"])
    captured = capsys.readouterr()
    assert code == 1
    assert "GAUDIO_API_KEY" in captured.err
    assert "--mock-gaudio" in captured.err


def test_cli_end_to_end_with_mocks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GAUDIO_API_KEY", "super-secret-key-xyz")
    wav = write_wav(tmp_path / "dialogue.wav", dialogue_bursts())
    video = tmp_path / "episode.mkv"
    try:
        mux_video(wav, video)
    except RuntimeError:
        video = None
    out = tmp_path / "dataset"
    args = [
        "process",
        str(wav),
        "-o",
        str(out),
        "--mock-gaudio",
        "--mock-isolate",
        "--lang",
        "ja",
    ]
    if video is not None:
        args.insert(2, str(video))
    code = main(args)
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "モック" in captured.out
    assert "抽出" in captured.out
    assert "無音カット" in captured.out
    assert "super-secret-key-xyz" not in captured.out + captured.err
    assert (out / "dataset.zip").is_file()
    assert (out / "manifest.csv").is_file()
    blob = (out / "manifest.json").read_text(encoding="utf-8")
    assert "super-secret-key-xyz" not in blob
    assert "gsep_dme_dtrack_v1" in blob


def test_prefix_and_cpu_warning_text(tmp_path, capsys):
    from sumikoe.progress import StageEvent, format_event

    wav = write_wav(tmp_path / f"{'cd34' * 16}.wav", dialogue_bursts())
    out = tmp_path / "out"
    code = main(
        [
            "process",
            str(wav),
            "-o",
            str(out),
            "--mock-gaudio",
            "--mock-isolate",
            "--lang",
            "en",
            "--prefix",
            "scene",
            "--separator",
            "gaudio",
        ]
    )
    text = capsys.readouterr().out
    assert code == 0
    assert "Gaudio upload" in text
    assert "Gaudio waiting" in text
    assert "Silence trimmed:" in text
    assert "4×" not in text
    manifest = (out / "manifest.json").read_text(encoding="utf-8")
    assert '"id": "scene_0001"' in manifest
    warning = format_event("en", StageEvent("episode.mp4", "isolate", "start", warn="cpu4x", audio_sec=30))
    assert "120" in warning
    assert "4×" in warning


def test_dotenv_key_is_found_and_not_required_in_the_call(tmp_path, monkeypatch):
    monkeypatch.delenv("GAUDIO_API_KEY", raising=False)
    (tmp_path / ".env").write_text('GAUDIO_API_KEY="from-file-secret"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert resolve_api_key(None) == "from-file-secret"
    assert resolve_api_key("from-flag") == "from-flag"


def test_doctor_runs(capsys):
    assert main(["doctor", "--lang", "en"]) == 0
    text = capsys.readouterr().out
    assert "ffmpeg:" in text
    assert "GAUDIO_API_KEY:" in text
    assert "dialogue (DME)" in text
