"""Local browser UI. Japanese by default, with an English toggle.

The page stays on this machine unless ``share`` is set. The API key is a
password field and is scrubbed from anything the page prints back.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from sumikoe.audioio import is_video
from sumikoe.errors import SumikoeError
from sumikoe.demucs_sep import DemucsSeparator, MockDemucs
from sumikoe.gaudio import GaudioClient, MockGaudio
from sumikoe.i18n import STRINGS, t
from sumikoe.isolate import InworldIsolator, MockIsolator
from sumikoe.pipeline import Pipeline
from sumikoe.postprocess import PostConfig
from sumikoe.progress import StageEvent, format_event, progress_fraction, timing_line
from sumikoe.secrets import key_status, redact, resolve_api_key
from sumikoe.selector import resolve_demucs_model, resolve_separator

CSS = """
.consent { border: 1px solid #c9d7cf; background: #f3f7f4; padding: 0.75rem 1rem; border-radius: 12px; }
.mock-banner { border: 1px solid #e2c48a; background: #fff7ea; padding: 0.65rem 0.9rem; border-radius: 12px; }
.wrap { max-width: 1080px; margin: 0 auto; }
"""


def coerce_paths(files) -> list[Path]:
    if files is None:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    paths: list[Path] = []
    for item in files:
        if item is None:
            continue
        if isinstance(item, (str, Path)):
            paths.append(Path(item))
            continue
        if isinstance(item, dict):
            raw = item.get("path") or item.get("name")
        else:
            raw = getattr(item, "path", None) or getattr(item, "name", None)
        if raw:
            paths.append(Path(str(raw)))
    return paths


def format_rejected(items: list[dict], lang: str) -> str:
    if not items:
        return t(lang, "rejected_none")
    lines = [t(lang, "rejected")]
    for item in items:
        contrast = item.get("contrast")
        extra = "" if contrast is None else f" ({float(contrast):.1f} dB)"
        reason = t(lang, f"reason_{item['reason']}")
        lines.append(
            f"- {item['source']} {float(item['start']):.2f}–{float(item['end']):.2f}s · {reason}{extra}"
        )
    return "\n".join(lines)


def _stage_note(ran: bool, mocked: bool, lang: str, kind: str) -> str:
    if not ran:
        return t(lang, "skipped")
    if mocked:
        if kind == "isolate":
            return t(lang, "mock_isolate_note")
        if kind == "demucs":
            return t(lang, "mock_demucs_note")
        return t(lang, "mock_gaudio_note")
    return ""


def preview_for(state: dict | None, source: str | None, clip: str | None, lang: str) -> dict:
    """Plain data for the before/after players. Easy to test without a browser."""
    empty = {
        "video": None,
        "video_visible": False,
        "original_audio": None,
        "original_visible": False,
        "extracted": None,
        "isolate_before": None,
        "isolate_after": None,
        "isolate_note": "",
        "gaudio_before": None,
        "gaudio_after": None,
        "gaudio_note": "",
        "clip_choices": [],
        "clip_value": None,
        "clip_audio": None,
        "rejected_md": format_rejected((state or {}).get("rejected") or [], lang),
        "banner": (state or {}).get("banner") or "",
    }
    previews = (state or {}).get("previews") or {}
    if not previews:
        return empty
    name = source if source in previews else next(iter(previews))
    info = previews[name]
    extracted = info.get("extracted")
    isolated = info.get("isolated")
    separated = info.get("separated")
    isolate_in = extracted
    isolate_out = isolated or extracted
    gaudio_in = isolated or extracted
    gaudio_out = separated or gaudio_in
    choices = [(item["label"], item["path"]) for item in info.get("clips") or []]
    values = [path for _, path in choices]
    chosen = clip if clip in values else (values[0] if values else None)
    backend = info.get("separator_backend") or "gaudio"
    video = info["media"] if info.get("is_video") else None
    original_audio = None if info.get("is_video") else info.get("media")
    return {
        "video": video,
        "video_visible": bool(video),
        "original_audio": original_audio,
        "original_visible": bool(original_audio),
        "extracted": extracted,
        "isolate_before": isolate_in,
        "isolate_after": isolate_out,
        "isolate_note": _stage_note(bool(info.get("ran_isolate")), bool(info.get("isolate_mocked")), lang, "isolate"),
        "gaudio_before": gaudio_in,
        "gaudio_after": gaudio_out,
        "gaudio_note": _stage_note(bool(info.get("ran_gaudio")), bool(info.get("gaudio_mocked")), lang, backend),
        "clip_choices": choices,
        "clip_value": chosen,
        "clip_audio": chosen,
        "rejected_md": format_rejected(state.get("rejected") or [], lang),
        "banner": state.get("banner") or "",
    }


def _widget_updates(view: dict):
    return (
        gr.update(value=view["video"], visible=view["video_visible"]),
        gr.update(value=view["original_audio"], visible=view["original_visible"]),
        gr.update(value=view["extracted"]),
        gr.update(value=view["isolate_before"]),
        gr.update(value=view["isolate_after"]),
        gr.update(value=view["isolate_note"]),
        gr.update(value=view["gaudio_before"]),
        gr.update(value=view["gaudio_after"]),
        gr.update(value=view["gaudio_note"]),
        gr.update(choices=view["clip_choices"], value=view["clip_value"]),
        gr.update(value=view["clip_audio"]),
        gr.update(value=view["rejected_md"]),
        gr.update(value=view["banner"], visible=bool(view["banner"])),
    )


def execute(
    files,
    mode: str,
    mock_gaudio: bool,
    mock_isolate: bool,
    api_key: str | None,
    skip_isolate: bool,
    skip_gaudio: bool,
    skip_post: bool,
    min_sec: float,
    max_sec: float,
    target_sec: float,
    pause_ms: float,
    sample_rate: int | str,
    mono: bool,
    loudness: float,
    contrast: float,
    device: str,
    audio_stream: float | int,
    lang: str,
    work_root: Path,
    on_stage=None,
    prefix: str | None = None,
    separator_name: str | None = None,
    demucs_model: str | None = None,
    mock_demucs: bool = False,
) -> tuple[str, dict]:
    """Run the pipeline and return ``(status markdown, preview state)``."""
    typed = (api_key or "").strip()
    secrets = [typed, os.environ.get("GAUDIO_API_KEY", "")]
    paths = coerce_paths(files)
    if not paths:
        return t(lang, "no_files"), {"previews": {}, "rejected": [], "banner": "", "zip": None}

    key = None
    separator = None
    try:
        post = PostConfig(
            min_sec=float(min_sec),
            max_sec=float(max_sec),
            target_sec=float(target_sec),
            pause_ms=float(pause_ms),
            loudness_dbfs=float(loudness),
            sample_rate=int(sample_rate),
            mono=bool(mono),
            min_contrast_db=float(contrast),
        )
        if skip_isolate:
            isolator = None
        elif mock_isolate:
            isolator = MockIsolator()
        else:
            isolator = InworldIsolator(device=None if device == "auto" else device)
        present_key = resolve_api_key(typed or None)
        secrets.append(present_key or "")
        chosen = resolve_separator(separator_name, has_api_key=bool(present_key))
        if skip_gaudio:
            separator = None
        elif chosen == "demucs":
            if mock_demucs:
                separator = MockDemucs()
            else:
                separator = DemucsSeparator(model=resolve_demucs_model(demucs_model), device=device)
        elif mock_gaudio:
            separator = MockGaudio()
        else:
            key = present_key
            if not key:
                raise SumikoeError(
                    ja="Gaudio の API キーがありません。Demucs を選ぶか、モックを付けるか、キーを入力してください。",
                    en="No Gaudio API key. Choose Demucs, turn on the mock, or enter a key.",
                )
            separator = GaudioClient(api_key=key)
        pipeline = Pipeline(
            output_dir=Path(work_root) / uuid.uuid4().hex,
            post=post,
            gaudio_mode=mode or "dme",
            skip_isolate=bool(skip_isolate),
            skip_gaudio=bool(skip_gaudio),
            skip_post=bool(skip_post),
            audio_stream=int(audio_stream or 0),
            prefix=(prefix or "").strip() or None,
            isolator=isolator,
            separator=separator,
            on_stage=on_stage,
        )
        dataset = pipeline.run(paths)
    except SumikoeError as exc:
        return redact(exc.text(lang), *secrets), {"previews": {}, "rejected": [], "banner": "", "zip": None}
    except Exception as exc:
        failed = t(lang, "failed")
        return redact(f"{failed}: {exc}", *secrets), {"previews": {}, "rejected": [], "banner": "", "zip": None}
    finally:
        if isinstance(separator, GaudioClient):
            separator.close()

    previews: dict[str, dict] = {}
    for item in dataset.previews:
        clips = [clip for clip in dataset.clips if clip.source == item.source]
        previews[item.source] = {
            "media": str(item.media),
            "is_video": is_video(item.media),
            "extracted": str(item.extracted) if item.extracted else None,
            "isolated": str(item.isolated) if item.isolated else None,
            "separated": str(item.separated) if item.separated else None,
            "ran_isolate": item.ran_isolate,
            "ran_gaudio": item.ran_gaudio,
            "isolate_mocked": item.isolate_mocked,
            "gaudio_mocked": item.gaudio_mocked,
            "separator_backend": item.separator_backend,
            "clips": [
                {
                    "path": str(dataset.output_dir / clip.path),
                    "label": f"{clip.id}  {clip.duration_sec:.1f}s",
                }
                for clip in clips
            ],
        }
    rejected = [
        {
            "source": item.source,
            "start": item.start_sec,
            "end": item.end_sec,
            "reason": item.reason,
            "contrast": item.pause_contrast_db,
        }
        for item in dataset.rejected
    ]
    banner = ""
    if not skip_gaudio and chosen == "demucs" and mock_demucs:
        banner = t(lang, "mock_demucs_banner")
    elif not skip_gaudio and chosen == "gaudio" and mock_gaudio:
        banner = t(lang, "mock_gaudio_banner")
    status = t(lang, "summary").format(
        files=len(paths),
        clips=len(dataset.clips),
        rejected=len(dataset.rejected),
        trimmed=f"{dataset.trimmed_silence_sec:.1f}",
    )
    times = timing_line(lang, dataset.timings)
    if times:
        status = status + "\n\n" + times
    if dataset.failures:
        lines = [t(lang, "errors_head")]
        for name, ja, en in dataset.failures:
            lines.append(f"- {name}: {ja if lang == 'ja' else en}")
        status = status + "\n\n" + "\n".join(lines)
    state = {
        "previews": previews,
        "sources": list(previews),
        "rejected": rejected,
        "banner": banner,
        "zip": str(dataset.zip_path) if dataset.zip_path else None,
    }
    return redact(status, *secrets), state


def _mode_choices(lang: str):
    return [(t(lang, "mode_dme"), "dme"), (t(lang, "mode_vocal"), "vocal")]


def language_updates(lang: str, mode: str, state: dict | None, status_text: str | None = None):
    """Label updates for the language toggle, plus rejected text in that language."""
    view = preview_for(state, None, None, lang)
    idle = {STRINGS["ja"]["idle"], STRINGS["en"]["idle"], "", None}
    if status_text in idle:
        status_update = gr.update(value=t(lang, "idle"))
    else:
        status_update = gr.update()
    return (
        gr.update(value=t(lang, "toggle")),
        gr.update(value=t(lang, "title")),
        gr.update(value=t(lang, "tagline")),
        gr.update(value=t(lang, "consent")),
        gr.update(value=t(lang, "order")),
        gr.update(label=t(lang, "why_title")),
        gr.update(value=t(lang, "why")),
        gr.update(label=t(lang, "drop")),
        gr.update(label=t(lang, "mode"), info=t(lang, "mode_info"), choices=_mode_choices(lang), value=mode or "dme"),
        gr.update(
            label=t(lang, "separator"),
            info=t(lang, "separator_info"),
            choices=[(t(lang, "separator_demucs"), "demucs"), (t(lang, "separator_gaudio"), "gaudio")],
        ),
        gr.update(label=t(lang, "demucs_model")),
        gr.update(label=t(lang, "mock_gaudio")),
        gr.update(label=t(lang, "mock_demucs")),
        gr.update(label=t(lang, "mock_isolate")),
        gr.update(label=t(lang, "api_key"), info=t(lang, "api_key_info")),
        gr.update(label=t(lang, "advanced")),
        gr.update(label=t(lang, "skip_isolate")),
        gr.update(label=t(lang, "skip_gaudio")),
        gr.update(label=t(lang, "skip_post")),
        gr.update(label=t(lang, "min_sec")),
        gr.update(label=t(lang, "max_sec")),
        gr.update(label=t(lang, "target_sec")),
        gr.update(label=t(lang, "pause_ms")),
        gr.update(label=t(lang, "sample_rate")),
        gr.update(label=t(lang, "mono")),
        gr.update(label=t(lang, "loudness")),
        gr.update(label=t(lang, "contrast"), info=t(lang, "contrast_info")),
        gr.update(label=t(lang, "device"), info=t(lang, "device_info")),
        gr.update(label=t(lang, "audio_stream")),
        gr.update(label=t(lang, "prefix"), info=t(lang, "prefix_info")),
        gr.update(value=t(lang, "run")),
        gr.update(value=t(lang, "limits")),
        gr.update(value=t(lang, "preview_title")),
        gr.update(label=t(lang, "preview_source")),
        gr.update(label=t(lang, "original_video")),
        gr.update(label=t(lang, "extract_before")),
        gr.update(label=t(lang, "extract_after")),
        gr.update(label=t(lang, "isolate_before")),
        gr.update(label=t(lang, "isolate_after")),
        gr.update(label=t(lang, "gaudio_before")),
        gr.update(label=t(lang, "gaudio_after")),
        gr.update(label=t(lang, "clip")),
        gr.update(label=t(lang, "download")),
        gr.update(value=view["rejected_md"]),
        gr.update(value=view["banner"], visible=bool(view["banner"])),
        gr.update(value=view["isolate_note"]),
        gr.update(value=view["gaudio_note"]),
        gr.update(label=t(lang, "clip")),
        status_update,
    )


def _ui_root(work_root: Path | None) -> Path:
    if work_root is not None:
        root = Path(work_root)
    else:
        env = os.environ.get("SUMIKOE_UI_ROOT", "").strip()
        root = Path(env) if env else Path.cwd() / ".sumikoe-ui"
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_demo(work_root: Path | None = None) -> gr.Blocks:
    root = _ui_root(work_root)
    s = STRINGS["ja"]
    with gr.Blocks(title="澄み声 Sumikoe") as demo:
        demo.sumikoe_root = root  # type: ignore[attr-defined]
        lang = gr.State("ja")
        state = gr.State({"previews": {}, "rejected": [], "banner": "", "zip": None, "sources": []})
        with gr.Column(elem_classes=["wrap"]):
            with gr.Row():
                title = gr.Markdown(s["title"])
                toggle = gr.Button(s["toggle"], elem_id="lang-toggle", scale=0)
            tagline = gr.Markdown(s["tagline"])
            consent = gr.Markdown(s["consent"], elem_classes=["consent"])
            order = gr.Markdown(s["order"])
            with gr.Accordion(s["why_title"], open=False) as why_box:
                why = gr.Markdown(s["why"])
            files = gr.File(
                label=s["drop"],
                file_count="multiple",
                file_types=["audio", "video", ".mkv", ".mp4", ".mov", ".webm", ".avi", ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"],
                elem_id="drop-files",
            )
            mode = gr.Radio(
                choices=_mode_choices("ja"),
                value="dme",
                label=s["mode"],
                info=s["mode_info"],
            )
            initial_separator = "gaudio" if key_status() != "missing" else "demucs"
            separator = gr.Radio(
                choices=[(s["separator_demucs"], "demucs"), (s["separator_gaudio"], "gaudio")],
                value=initial_separator,
                label=s["separator"],
                info=s["separator_info"],
            )
            demucs_model = gr.Dropdown(
                choices=["htdemucs", "htdemucs_ft"],
                value="htdemucs",
                label=s["demucs_model"],
            )
            limits = gr.Markdown(s["limits"])
            with gr.Row():
                mock_gaudio = gr.Checkbox(value=True, label=s["mock_gaudio"])
                mock_demucs = gr.Checkbox(value=True, label=s["mock_demucs"])
                mock_isolate = gr.Checkbox(value=True, label=s["mock_isolate"])
            api_key = gr.Textbox(label=s["api_key"], type="password", info=s["api_key_info"], interactive=False)
            with gr.Accordion(s["advanced"], open=False) as advanced:
                with gr.Row():
                    skip_isolate = gr.Checkbox(value=False, label=s["skip_isolate"])
                    skip_gaudio = gr.Checkbox(value=False, label=s["skip_gaudio"])
                    skip_post = gr.Checkbox(value=False, label=s["skip_post"])
                with gr.Row():
                    min_sec = gr.Number(value=3, label=s["min_sec"], precision=1)
                    max_sec = gr.Number(value=15, label=s["max_sec"], precision=1)
                    target_sec = gr.Number(value=8, label=s["target_sec"], precision=1)
                    pause_ms = gr.Number(value=350, label=s["pause_ms"], precision=0)
                with gr.Row():
                    sample_rate = gr.Dropdown(
                        choices=[22050, 24000, 44100, 48000],
                        value=44100,
                        label=s["sample_rate"],
                    )
                    loudness = gr.Number(value=-20, label=s["loudness"], precision=1)
                    contrast = gr.Number(value=6, label=s["contrast"], info=s["contrast_info"], precision=1)
                    mono = gr.Checkbox(value=True, label=s["mono"])
                with gr.Row():
                    device = gr.Dropdown(
                        choices=["auto", "cpu", "cuda", "mps"],
                        value="auto",
                        label=s["device"],
                        info=s["device_info"],
                    )
                    audio_stream = gr.Number(value=0, label=s["audio_stream"], precision=0)
                    prefix = gr.Textbox(label=s["prefix"], info=s["prefix_info"], value="")
            run = gr.Button(s["run"], variant="primary", elem_id="run-button")
            status = gr.Markdown(s["idle"])
            banner = gr.Markdown(visible=False, elem_classes=["mock-banner"])
            preview_title = gr.Markdown(s["preview_title"])
            source = gr.Dropdown(label=s["preview_source"], choices=[], value=None)
            with gr.Row():
                original_video = gr.Video(label=s["original_video"], visible=False)
                original_audio = gr.Audio(label=s["extract_before"], visible=False, type="filepath")
            extracted = gr.Audio(label=s["extract_after"], type="filepath")
            with gr.Row():
                isolate_before = gr.Audio(label=s["isolate_before"], type="filepath")
                isolate_after = gr.Audio(label=s["isolate_after"], type="filepath")
            isolate_note = gr.Markdown()
            with gr.Row():
                gaudio_before = gr.Audio(label=s["gaudio_before"], type="filepath")
                gaudio_after = gr.Audio(label=s["gaudio_after"], type="filepath")
            gaudio_note = gr.Markdown()
            clip = gr.Dropdown(label=s["clip"], choices=[], value=None)
            clip_audio = gr.Audio(label=s["clip"], type="filepath")
            rejected_md = gr.Markdown(s["rejected_none"])
            download = gr.File(label=s["download"])

        def on_toggle(current, mode_value, preview_state, status_text):
            nxt = "en" if current == "ja" else "ja"
            updates = language_updates(nxt, mode_value, preview_state, status_text)
            return (nxt, *updates)

        toggle.click(
            on_toggle,
            inputs=[lang, mode, state, status],
            outputs=[
                lang,
                toggle,
                title,
                tagline,
                consent,
                order,
                why_box,
                why,
                files,
                mode,
                separator,
                demucs_model,
                mock_gaudio,
                mock_demucs,
                mock_isolate,
                api_key,
                advanced,
                skip_isolate,
                skip_gaudio,
                skip_post,
                min_sec,
                max_sec,
                target_sec,
                pause_ms,
                sample_rate,
                mono,
                loudness,
                contrast,
                device,
                audio_stream,
                prefix,
                run,
                limits,
                preview_title,
                source,
                original_video,
                original_audio,
                extracted,
                isolate_before,
                isolate_after,
                gaudio_before,
                gaudio_after,
                clip,
                download,
                rejected_md,
                banner,
                isolate_note,
                gaudio_note,
                clip_audio,
                status,
            ],
        )

        def on_run(
            file_list,
            mode_value,
            separator_value,
            demucs_model_value,
            mock_g,
            mock_d,
            mock_i,
            key,
            sk_i,
            sk_g,
            sk_p,
            min_v,
            max_v,
            target_v,
            pause_v,
            sr_v,
            mono_v,
            loud_v,
            contrast_v,
            device_v,
            stream_v,
            prefix_v,
            lang_value,
            progress=gr.Progress(),
        ):
            def _stage(event) -> None:
                if not isinstance(event, StageEvent):
                    progress(0.5, desc=str(event))
                    return
                progress(progress_fraction(event), desc=format_event(lang_value or "ja", event))

            status_text, preview_state = execute(
                file_list,
                mode_value,
                bool(mock_g),
                bool(mock_i),
                key,
                bool(sk_i),
                bool(sk_g),
                bool(sk_p),
                min_v,
                max_v,
                target_v,
                pause_v,
                sr_v,
                bool(mono_v),
                loud_v,
                contrast_v,
                device_v,
                stream_v,
                lang_value or "ja",
                root,
                on_stage=_stage,
                prefix=prefix_v,
                separator_name=separator_value,
                demucs_model=demucs_model_value,
                mock_demucs=bool(mock_d),
            )
            first = (preview_state.get("sources") or [None])[0]
            view = preview_for(preview_state, first, None, lang_value or "ja")
            widgets = _widget_updates(view)
            return (
                status_text,
                preview_state,
                gr.update(choices=preview_state.get("sources") or [], value=first),
                *widgets,
                gr.update(value=preview_state.get("zip")),
            )

        run.click(
            on_run,
            inputs=[
                files,
                mode,
                separator,
                demucs_model,
                mock_gaudio,
                mock_demucs,
                mock_isolate,
                api_key,
                skip_isolate,
                skip_gaudio,
                skip_post,
                min_sec,
                max_sec,
                target_sec,
                pause_ms,
                sample_rate,
                mono,
                loudness,
                contrast,
                device,
                audio_stream,
                prefix,
                lang,
            ],
            outputs=[
                status,
                state,
                source,
                original_video,
                original_audio,
                extracted,
                isolate_before,
                isolate_after,
                isolate_note,
                gaudio_before,
                gaudio_after,
                gaudio_note,
                clip,
                clip_audio,
                rejected_md,
                banner,
                download,
            ],
        )

        def on_source(preview_state, source_name, lang_value):
            view = preview_for(preview_state, source_name, None, lang_value or "ja")
            return _widget_updates(view)

        source.change(
            on_source,
            inputs=[state, source, lang],
            outputs=[
                original_video,
                original_audio,
                extracted,
                isolate_before,
                isolate_after,
                isolate_note,
                gaudio_before,
                gaudio_after,
                gaudio_note,
                clip,
                clip_audio,
                rejected_md,
                banner,
            ],
        )

        def on_clip(clip_value):
            return gr.update(value=clip_value)

        clip.change(on_clip, inputs=[clip], outputs=[clip_audio])

        def on_mock_toggle(mocked, lang_value):
            if mocked:
                return gr.update(interactive=False, info=t(lang_value or "ja", "api_key_info"))
            return gr.update(interactive=True)

        mock_gaudio.change(on_mock_toggle, inputs=[mock_gaudio, lang], outputs=[api_key])
    return demo


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False, work_root: Path | None = None) -> None:
    demo = build_demo(work_root=work_root)
    root = str(demo.sumikoe_root)  # type: ignore[attr-defined]
    if hasattr(demo, "queue"):
        demo.queue()
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        allowed_paths=[root],
        css=CSS,
        footer_links=[],
        run_history=False,
    )
