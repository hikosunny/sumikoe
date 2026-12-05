"""Command line: ``sumikoe process``, ``sumikoe ui``, ``sumikoe doctor``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sumikoe import __version__
from sumikoe.audioio import tool
from sumikoe.device import describe_device
from sumikoe.errors import SumikoeError
from sumikoe.demucs_sep import DemucsSeparator, MockDemucs
from sumikoe.gaudio import GaudioClient, MockGaudio
from sumikoe.isolate import InworldIsolator, MockIsolator
from sumikoe.pipeline import Pipeline
from sumikoe.postprocess import PostConfig
from sumikoe.progress import print_event
from sumikoe.secrets import key_status, redact, resolve_api_key
from sumikoe.selector import resolve_demucs_model, resolve_separator


def build_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--lang", choices=("ja", "en"), default="ja")
    parser = argparse.ArgumentParser(
        prog="sumikoe",
        description="澄み声 / Sumikoe — dialogue clips for voice cloning.",
        epilog="Only clone voices you have the rights and consent to use. 権利と同意がある声だけを使ってください。",
    )
    parser.add_argument("--version", action="version", version=f"sumikoe {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    process = sub.add_parser("process", parents=[parent], help="Build a dataset from audio or video files.")
    process.add_argument("inputs", nargs="+", type=Path, help="Audio or video files. mp4 and mkv are first-class.")
    process.add_argument("-o", "--output", required=True, type=Path, help="Output directory.")
    process.add_argument(
        "--separator",
        choices=("gaudio", "demucs"),
        default=None,
        help="After the isolator. Default: gaudio if GAUDIO_API_KEY is set, otherwise demucs. SUMIKOE_SEPARATOR overrides the default.",
    )
    process.add_argument(
        "--demucs-model",
        default=None,
        help="htdemucs (default) or htdemucs_ft. SUMIKOE_DEMUCS_MODEL overrides the default.",
    )
    process.add_argument("--gaudio-mode", choices=("dme", "vocal"), default="dme")
    process.add_argument(
        "--gaudio-api-key",
        default=None,
        help="Prefer the GAUDIO_API_KEY environment variable. The value is not logged.",
    )
    process.add_argument("--mock-gaudio", action="store_true", help="Skip the Gaudio API and pass audio through.")
    process.add_argument("--mock-demucs", action="store_true", help="Skip Demucs and pass audio through.")
    process.add_argument("--mock-isolate", action="store_true", help="Skip the neural isolator.")
    process.add_argument("--skip-isolate", action="store_true")
    process.add_argument("--skip-gaudio", action="store_true")
    process.add_argument("--skip-post", action="store_true")
    process.add_argument("--min-sec", type=float, default=3.0)
    process.add_argument("--max-sec", type=float, default=15.0)
    process.add_argument("--target-sec", type=float, default=8.0)
    process.add_argument("--pause-ms", type=float, default=350.0)
    process.add_argument("--sample-rate", type=int, default=44100)
    process.add_argument("--stereo", action="store_true", help="Keep stereo. The default export is mono.")
    process.add_argument("--loudness-dbfs", type=float, default=-20.0)
    process.add_argument(
        "--min-contrast-db",
        type=float,
        default=6.0,
        help="Drop clips whose quiet frames are within this many dB of the loud frames. 0 disables.",
    )
    process.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    process.add_argument("--audio-stream", type=int, default=0, help="Which audio track to take from a video. 0 is the first.")
    process.add_argument(
        "--prefix",
        default=None,
        help="Short clip-name prefix. Default is the first 24 characters of the file name.",
    )
    process.add_argument("--poll-interval", type=float, default=8.0)
    process.add_argument("--poll-timeout", type=float, default=1800.0)

    ui = sub.add_parser("ui", parents=[parent], help="Open the local browser UI.")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=7860)
    ui.add_argument("--share", action="store_true", help="Public Gradio link. Do not use this with a real API key.")

    sub.add_parser("doctor", parents=[parent], help="Check ffmpeg, the isolator, and whether an API key is set.")
    return parser


def _say(lang: str, ja: str, en: str) -> str:
    return ja if lang == "ja" else en


def cmd_doctor(args: argparse.Namespace) -> int:
    print(f"sumikoe {__version__}")
    for name in ("ffmpeg", "ffprobe"):
        try:
            print(f"{name}: {tool(name)}")
        except SumikoeError as exc:
            print(f"{name}: {exc.text(args.lang)}")
            return 1
    print(f"device: {describe_device()}")
    try:
        from inworld import voice_isolation  # noqa: F401

        print("inworld-voice-isolation: installed")
    except ImportError:
        print(_say(args.lang, "inworld-voice-isolation: 未インストール（pip install 'sumikoe[isolate]'）", "inworld-voice-isolation: not installed (pip install 'sumikoe[isolate]')"))
    print(f"GAUDIO_API_KEY: {key_status()}")
    chosen = resolve_separator(None, has_api_key=key_status() != "missing")
    print(_say(args.lang, f"標準の分離: {chosen}", f"default separator: {chosen}"))
    print(_say(args.lang, "標準の Gaudio モード: 台詞 (DME)", "default Gaudio mode: dialogue (DME)"))
    try:
        import demucs  # noqa: F401

        print("demucs: installed")
    except ImportError:
        print(_say(args.lang, "demucs: 未インストール（pip install 'sumikoe[demucs]'）", "demucs: not installed (pip install 'sumikoe[demucs]')"))
    return 0


def _missing_key(lang: str) -> SumikoeError:
    return SumikoeError(
        ja="Gaudio の API キーがありません。GAUDIO_API_KEY を設定するか、--separator demucs か --mock-gaudio を使ってください。",
        en="No Gaudio API key. Set GAUDIO_API_KEY, or use --separator demucs or --mock-gaudio.",
    )


def cmd_process(args: argparse.Namespace) -> int:
    post = PostConfig(
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        target_sec=args.target_sec,
        pause_ms=args.pause_ms,
        loudness_dbfs=args.loudness_dbfs,
        sample_rate=args.sample_rate,
        mono=not args.stereo,
        min_contrast_db=args.min_contrast_db,
    )
    if args.skip_isolate:
        isolator = None
    elif args.mock_isolate:
        isolator = MockIsolator()
    else:
        isolator = InworldIsolator(device=None if args.device == "auto" else args.device)

    separator = None
    key = resolve_api_key(args.gaudio_api_key)
    separator_name = resolve_separator(args.separator, has_api_key=bool(key))
    if not args.skip_gaudio:
        if separator_name == "demucs":
            if args.mock_demucs:
                separator = MockDemucs()
            else:
                separator = DemucsSeparator(
                    model=resolve_demucs_model(args.demucs_model),
                    device=args.device,
                )
        elif args.mock_gaudio:
            separator = MockGaudio()
        else:
            if not key:
                raise _missing_key(args.lang)
            separator = GaudioClient(
                api_key=key,
                poll_interval=args.poll_interval,
                poll_timeout=args.poll_timeout,
            )
    pipeline = Pipeline(
        output_dir=args.output,
        post=post,
        gaudio_mode=args.gaudio_mode,
        skip_isolate=args.skip_isolate,
        skip_gaudio=args.skip_gaudio,
        skip_post=args.skip_post,
        audio_stream=args.audio_stream,
        prefix=args.prefix,
        isolator=isolator,
        separator=separator,
        on_stage=lambda event: print_event(args.lang, event),
    )
    try:
        dataset = pipeline.run(list(args.inputs))
    finally:
        if isinstance(separator, GaudioClient):
            separator.close()
    trimmed = f"{dataset.trimmed_silence_sec:.1f}"
    summary = _say(
        args.lang,
        f"{len(args.inputs)} ファイル、{len(dataset.clips)} クリップ、破棄 {len(dataset.rejected)}。無音カット {trimmed} 秒。",
        f"{len(args.inputs)} files, {len(dataset.clips)} clips, {len(dataset.rejected)} dropped. Silence trimmed: {trimmed}s.",
    )
    print(redact(summary, key))
    if args.mock_demucs and separator_name == "demucs" and not args.skip_gaudio:
        print(_say(args.lang, "Demucs はモックです。分離はしていません。", "Demucs was mocked. Nothing was separated."))
    if args.mock_gaudio and separator_name == "gaudio" and not args.skip_gaudio:
        print(_say(args.lang, "Gaudio はモックです。分離はしていません。", "Gaudio was mocked. Nothing was separated."))
    if args.mock_isolate and not args.skip_isolate:
        print(_say(args.lang, "Voice Isolator はモックです。", "The Voice Isolator was mocked."))
    if dataset.zip_path:
        print(dataset.zip_path)
    for name, ja, en in dataset.failures:
        line = f"{name}: {ja if args.lang == 'ja' else en}"
        print(redact(line, key), file=sys.stderr)
    if dataset.failures:
        return 1
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    if args.share:
        print(
            _say(
                args.lang,
                "注意: --share はページを公開します。API キー欄もその URL から届きます。",
                "Warning: --share publishes the page. The API key field is reachable from that URL.",
            ),
            file=sys.stderr,
        )
    from sumikoe.ui import launch

    launch(host=args.host, port=args.port, share=args.share)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "doctor":
            return cmd_doctor(args)
        if args.cmd == "ui":
            return cmd_ui(args)
        if args.cmd == "process":
            return cmd_process(args)
    except SumikoeError as exc:
        key = getattr(args, "gaudio_api_key", None)
        print(redact(exc.text(getattr(args, "lang", "ja")), key), file=sys.stderr)
        return 1
    return 2
