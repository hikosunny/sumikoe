"""Gaudio Developers REST client.

Documented flow. A real account confirmed the dialogue product
``gsep_dme_dtrack_v1`` and the result stem ``dtrack``. Upload, complete,
create, and poll match ``gsep_music_hq_v1``. One 30 second job finished in
about 40 seconds. Tests use a fake transport and do not call the live API.

1. ``POST {base}/v1/files/upload-multipart/create`` with ``fileSize`` and ``fileName``.
2. ``PUT`` each chunk to the returned ``preSignedUrl`` (no API header; the URL is signed).
3. ``POST {base}/v1/files/upload-multipart/complete`` with ``uploadId`` and ``parts``
   (``awsETag``, ``partNumber`` starting at 1).
4. Create a job, then poll until ``success`` or ``failed`` and download the WAV.

Default product is dialogue separation for dramas:

- ``POST/GET {base}/v1/gsep_dme_dtrack_v1/jobs`` body ``{"audioUploadId": ...}``
- result stem key ``dtrack`` (dialogue, music and effects removed)

Optional music vocal stem:

- ``POST/GET {base}/v1/gsep_music_hq_v1/jobs`` body
  ``{"audioUploadId": ..., "type": "vocal"}``
- result stem key ``vocal``

Auth header on API calls only: ``x-ga-apikey``.

Docs:

- https://www.gaudiolab.com/docs/developers/guide/api_references/file-upload
- https://www.gaudiolab.com/docs/developers/guide/api_references/dme-separation/gsep_dme_dtrack_v1/job
- https://www.gaudiolab.com/docs/developers/guide/api_references/stem-separation/gsep_music_hq_v1/job
- https://www.gaudiolab.com/docs/developers/guide/api_references/authentication

Upload limits below are the ones published for those products (DME dtrack:
10 GB / 200 min, Music-HQ: 1 GB / 20 min).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from sumikoe.audioio import load_any, save_wav
from sumikoe.errors import SumikoeError
from sumikoe.secrets import redact

logger = logging.getLogger(__name__)


def _quiet_http_logs() -> None:
    """Stop httpx from logging presigned URLs. Those URLs are credentials."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

BASE_URL = "https://restapi.gaudiolab.io/developers/api"
SUCCESS_CODE = 1000

# Published limits. Duration is what usually bites on a TV episode.
LIMITS: dict[str, dict[str, float]] = {
    "dme": {"max_bytes": 10 * 1024**3, "max_sec": 200 * 60},
    "vocal": {"max_bytes": 1 * 1024**3, "max_sec": 20 * 60},
}

MODES: dict[str, dict[str, str]] = {
    "dme": {
        "product": "gsep_dme_dtrack_v1",
        "stem": "dtrack",
        "label": "GSEP-DME-DTrack dialogue",
    },
    "vocal": {
        "product": "gsep_music_hq_v1",
        "stem": "vocal",
        "label": "GSEP-Music-HQ vocal",
    },
}


def assert_within_limits(mode: str, nbytes: int, duration_sec: float | None) -> None:
    """Reject files the published product limits would refuse."""
    spec = LIMITS[mode]
    if nbytes > spec["max_bytes"]:
        raise SumikoeError(
            ja=f"ファイルが大きすぎます（{nbytes} バイト、上限 {int(spec['max_bytes'])}）。",
            en=f"File is too large ({nbytes} bytes; limit {int(spec['max_bytes'])}).",
        )
    if duration_sec is not None and duration_sec > spec["max_sec"]:
        minutes = spec["max_sec"] / 60
        raise SumikoeError(
            ja=(
                f"このモードの上限は約 {minutes:.0f} 分です。"
                f"今の音声は {duration_sec / 60:.1f} 分あります。"
                "ドラマの長い回は台詞（DME）を使ってください。"
            ),
            en=(
                f"This mode allows about {minutes:.0f} minutes. "
                f"This file is {duration_sec / 60:.1f} minutes. "
                "Use dialogue (DME) for a long episode."
            ),
        )


def clean_etag(value: str) -> str:
    token = value.strip()
    if token.lower().startswith("w/"):
        token = token[2:].strip()
    return token.replace('"', "").strip()


def _job_body(mode: str, upload_id: str) -> dict[str, str]:
    body = {"audioUploadId": upload_id}
    if mode == "vocal":
        body["type"] = "vocal"
    return body


def _pick_wav_url(download_url: dict, stem: str) -> str:
    node = download_url.get(stem)
    if isinstance(node, dict) and node.get("wav"):
        return str(node["wav"])
    for value in download_url.values():
        if isinstance(value, dict) and value.get("wav"):
            return str(value["wav"])
    raise SumikoeError(
        ja="完了したジョブに WAV の URL がありません。",
        en="The finished job did not include a WAV download URL.",
    )


@dataclass
class GaudioClient:
    """Talks to the real API. Pass a pre-built ``httpx.Client`` in tests."""

    api_key: str
    base_url: str = BASE_URL
    poll_interval: float = 8.0
    poll_timeout: float = 1800.0
    client: httpx.Client | None = None
    sleeper: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        self.name = "gaudio"
        self.backend = "gaudio"
        _quiet_http_logs()
        self.api_key = self.api_key.strip()
        if not self.api_key:
            raise SumikoeError(
                ja="Gaudio の API キーが空です。",
                en="The Gaudio API key is empty.",
            )
        self._owns_client = self.client is None
        if self.client is None:
            timeout = httpx.Timeout(connect=30.0, read=300.0, write=600.0, pool=30.0)
            self.client = httpx.Client(timeout=timeout, follow_redirects=True)

    def __repr__(self) -> str:
        return "GaudioClient(api_key='[REDACTED]')"

    def close(self) -> None:
        if self._owns_client and self.client is not None:
            self.client.close()

    def _scrub(self, text: str) -> str:
        return redact(text, self.api_key)

    def _headers(self) -> dict[str, str]:
        return {"x-ga-apikey": self.api_key}

    def _request(self, method: str, url: str, *, json_body: dict | None = None, headers: dict | None = None, content: bytes | None = None) -> httpx.Response:
        assert self.client is not None
        kwargs: dict[str, object] = {}
        if json_body is not None:
            kwargs["json"] = json_body
        if headers is not None:
            kwargs["headers"] = headers
        if content is not None:
            kwargs["content"] = content
        try:
            return self.client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise SumikoeError(
                ja=f"Gaudio への接続に失敗しました: {self._scrub(str(exc))}",
                en=f"Could not reach Gaudio: {self._scrub(str(exc))}",
            ) from None

    def _data(self, response: httpx.Response) -> dict:
        if response.status_code != 200:
            detail = self._scrub(response.text[:500])
            raise SumikoeError(
                ja=f"Gaudio API エラー: HTTP {response.status_code} {detail}",
                en=f"Gaudio API error: HTTP {response.status_code} {detail}",
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise SumikoeError(
                ja="Gaudio の応答が JSON ではありません。",
                en="Gaudio returned a response that was not JSON.",
            ) from exc
        code = body.get("resultCode")
        if code != SUCCESS_CODE:
            message = self._scrub(str(body.get("resultMessage") or ""))
            raise SumikoeError(
                ja=f"Gaudio API エラー: resultCode {code} {message}",
                en=f"Gaudio API error: resultCode {code} {message}",
            )
        data = body.get("resultData")
        return data if isinstance(data, dict) else {}

    def separate(
        self,
        src: Path,
        dest: Path,
        mode: str,
        *,
        duration_sec: float | None = None,
        on_progress=None,
    ) -> None:
        if mode not in MODES:
            raise SumikoeError(
                ja=f"未知の Gaudio モードです: {mode}",
                en=f"Unknown Gaudio mode: {mode}",
            )
        assert_within_limits(mode, src.stat().st_size, duration_sec)
        logger.info("Gaudio separate mode=%s bytes=%s", mode, src.stat().st_size)
        spec = MODES[mode]

        def report(stage: str, phase: str, started: float, detail: str = "") -> None:
            if on_progress is None:
                return
            on_progress(stage, phase, max(0.0, time.perf_counter() - started), detail)

        started = time.perf_counter()
        report("gaudio_upload", "start", started)
        upload_id, _chunk = self._upload(src)
        report("gaudio_upload", "done", started)
        started = time.perf_counter()
        report("gaudio_wait", "start", started)
        job_id = self._create_job(spec["product"], _job_body(mode, upload_id))

        def on_tick(status: str, elapsed: float) -> None:
            if on_progress is not None:
                on_progress("gaudio_wait", "tick", elapsed, status)

        result = self._poll(spec["product"], job_id, on_tick=on_tick)
        report("gaudio_wait", "done", started)
        url = _pick_wav_url(result.get("downloadUrl") or {}, spec["stem"])
        started = time.perf_counter()
        report("gaudio_download", "start", started)
        self._download(url, dest)
        report("gaudio_download", "done", started)
        logger.info("Gaudio result saved")

    def _upload(self, src: Path) -> tuple[str, int]:
        payload = {"fileSize": src.stat().st_size, "fileName": src.name or "audio.wav"}
        created = self._data(
            self._request(
                "POST",
                f"{self.base_url}/v1/files/upload-multipart/create",
                json_body=payload,
                headers=self._headers(),
            )
        )
        upload_id = str(created.get("uploadId") or "")
        chunk_size = int(created.get("chunkSize") or 0)
        urls = created.get("preSignedUrl") or []
        if not upload_id or chunk_size <= 0 or not isinstance(urls, list) or not urls:
            raise SumikoeError(
                ja="アップロード URL の応答が足りません。",
                en="The upload response was missing uploadId, chunkSize, or preSignedUrl.",
            )
        parts: list[dict[str, object]] = []
        with src.open("rb") as handle:
            for index, url in enumerate(urls):
                chunk = handle.read(chunk_size)
                if not chunk:
                    raise SumikoeError(
                        ja="チャンク数より先にファイルが終わりました。",
                        en="The file ended before every upload chunk was sent.",
                    )
                # Presigned PUT: do not attach the API key. The signature would break
                # and the URL itself is a credential, so it is not logged.
                response = self._request("PUT", str(url), content=chunk)
                if response.status_code not in (200, 201):
                    raise SumikoeError(
                        ja=f"チャンク {index + 1} のアップロードに失敗しました (HTTP {response.status_code})。",
                        en=f"Chunk {index + 1} failed to upload (HTTP {response.status_code}).",
                    )
                etag = clean_etag(response.headers.get("ETag") or response.headers.get("etag") or "")
                if not etag:
                    raise SumikoeError(
                        ja=f"チャンク {index + 1} の ETag がありません。",
                        en=f"Chunk {index + 1} did not return an ETag.",
                    )
                parts.append({"awsETag": etag, "partNumber": index + 1})
            leftover = handle.read(1)
        if leftover:
            raise SumikoeError(
                ja="署名付き URL の数よりファイルの方が長いです。",
                en="The file is longer than the presigned URL list.",
            )
        self._data(
            self._request(
                "POST",
                f"{self.base_url}/v1/files/upload-multipart/complete",
                json_body={"uploadId": upload_id, "parts": parts},
                headers=self._headers(),
            )
        )
        return upload_id, chunk_size

    def _create_job(self, product: str, body: dict[str, str]) -> str:
        data = self._data(
            self._request(
                "POST",
                f"{self.base_url}/v1/{product}/jobs",
                json_body=body,
                headers=self._headers(),
            )
        )
        job_id = str(data.get("jobId") or "")
        if not job_id:
            raise SumikoeError(
                ja="ジョブ ID が返りませんでした。",
                en="Gaudio did not return a job id.",
            )
        return job_id

    def _poll(self, product: str, job_id: str, on_tick=None) -> dict:
        deadline = time.monotonic() + self.poll_timeout
        started = time.perf_counter()
        while True:
            data = self._data(
                self._request(
                    "GET",
                    f"{self.base_url}/v1/{product}/jobs/{job_id}",
                    headers=self._headers(),
                )
            )
            status = str(data.get("status") or "")
            if status == "success":
                return data
            if on_tick is not None:
                on_tick(status, time.perf_counter() - started)
            if status == "failed":
                message = self._scrub(str(data.get("errorMessage") or "job failed"))
                raise SumikoeError(
                    ja=f"Gaudio のジョブが失敗しました: {message}",
                    en=f"Gaudio job failed: {message}",
                )
            if time.monotonic() >= deadline:
                raise SumikoeError(
                    ja="Gaudio のジョブが時間内に終わりませんでした。",
                    en="The Gaudio job did not finish before the timeout.",
                )
            self.sleeper(self.poll_interval)

    def _download(self, url: str, dest: Path) -> None:
        assert self.client is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.client.stream("GET", url, follow_redirects=True) as response:
                if response.status_code != 200:
                    body = self._scrub(response.read()[:500].decode("utf-8", "replace"))
                    raise SumikoeError(
                        ja=f"結果のダウンロードに失敗しました: HTTP {response.status_code} {body}",
                        en=f"Could not download the result: HTTP {response.status_code} {body}",
                    )
                with dest.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        handle.write(chunk)
        except SumikoeError:
            raise
        except httpx.HTTPError as exc:
            raise SumikoeError(
                ja=f"結果のダウンロードに失敗しました: {self._scrub(str(exc))}",
                en=f"Could not download the result: {self._scrub(str(exc))}",
            ) from None
        if dest.stat().st_size == 0:
            raise SumikoeError(
                ja="ダウンロードした音声が空です。",
                en="The downloaded audio file is empty.",
            )


class MockGaudio:
    """Local stand-in so a demo runs without a key.

    This does not separate dialogue. It rewrites the file so the rest of the
    pipeline has a real WAV to cut, and callers must tell the user it is a mock.
    """

    name = "mock"
    backend = "gaudio"

    def separate(
        self,
        src: Path,
        dest: Path,
        mode: str,
        *,
        duration_sec: float | None = None,
        on_progress=None,
    ) -> None:
        if mode not in MODES:
            raise SumikoeError(
                ja=f"未知の Gaudio モードです: {mode}",
                en=f"Unknown Gaudio mode: {mode}",
            )
        # Still enforce the published limits so a long episode is not a surprise
        # the first time someone turns the mock off.
        assert_within_limits(mode, src.stat().st_size, duration_sec)
        if on_progress is not None:
            for stage in ("gaudio_upload", "gaudio_wait", "gaudio_download"):
                on_progress(stage, "start", 0.0, "")
                on_progress(stage, "done", 0.0, "")
        audio, sample_rate = load_any(src)
        save_wav(dest, audio, sample_rate, subtype="FLOAT")
