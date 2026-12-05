import json
import math
from pathlib import Path

import httpx
import pytest

from sumikoe.errors import SumikoeError
from sumikoe.gaudio import GaudioClient, assert_within_limits, clean_etag
from sumikoe.secrets import redact


SECRET = "super-secret-key-xyz"


class Scripted(httpx.BaseTransport):
    def __init__(self, wav: bytes, *, fail_message: str | None = None) -> None:
        self.wav = wav
        self.fail_message = fail_message
        self.polls = 0
        self.seen: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        path = request.url.path
        if path.endswith("/upload-multipart/create"):
            meta = json.loads(request.content)
            count = max(1, math.ceil(meta["fileSize"] / 8))
            urls = [f"https://upload.example/part/{i}?X-Amz-Signature=secret" for i in range(count)]
            return httpx.Response(
                200,
                json={
                    "resultCode": 1000,
                    "resultData": {"uploadId": "up-1", "chunkSize": 8, "preSignedUrl": urls},
                },
            )
        if request.url.host == "upload.example" and request.method == "PUT":
            etag = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, headers={"ETag": f'"{etag}"'})
        if path.endswith("/upload-multipart/complete"):
            if self.fail_message is not None:
                return httpx.Response(200, json={"resultCode": 1102, "resultMessage": self.fail_message})
            return httpx.Response(200, json={"resultCode": 1000, "resultData": {}})
        if path.endswith("/jobs") and request.method == "POST":
            return httpx.Response(200, json={"resultCode": 1000, "resultData": {"jobId": "job-1"}})
        if "/jobs/" in path and request.method == "GET":
            self.polls += 1
            if self.polls == 1:
                data = {"jobId": "job-1", "status": "waiting"}
            else:
                stem = "vocal" if "gsep_music" in path else "dtrack"
                data = {
                    "jobId": "job-1",
                    "status": "success",
                    "downloadUrl": {stem: {"wav": "https://cdn.example/result.wav"}},
                }
            return httpx.Response(200, json={"resultCode": 1000, "resultData": data})
        if request.url.host == "cdn.example":
            return httpx.Response(200, content=self.wav)
        return httpx.Response(500, text=f"unexpected {request.method} {request.url}")


def _client(tmp_path: Path, transport: Scripted) -> tuple[GaudioClient, Path]:
    src = tmp_path / "episode.wav"
    src.write_bytes(b"0123456789abcdefghij")  # 20 bytes -> 3 chunks of 8
    http = httpx.Client(transport=transport, follow_redirects=True)
    client = GaudioClient(
        api_key=SECRET,
        client=http,
        sleeper=lambda _seconds: None,
        poll_interval=0,
        poll_timeout=30,
    )
    return client, src


def _by_method(transport: Scripted, method: str, suffix: str) -> list[httpx.Request]:
    return [item for item in transport.seen if item.method == method and item.url.path.endswith(suffix)]


def test_dme_is_the_dialogue_endpoint_and_the_key_stays_off_puts_and_logs(tmp_path, caplog):
    transport = Scripted(b"RIFFdownloaded")
    client, src = _client(tmp_path, transport)
    dest = tmp_path / "out.wav"

    notes = []
    with caplog.at_level("DEBUG"):
        client.separate(
            src,
            dest,
            "dme",
            duration_sec=12,
            on_progress=lambda stage, phase, elapsed, detail="": notes.append((stage, phase, detail)),
        )

    assert dest.read_bytes() == b"RIFFdownloaded"
    creates = _by_method(transport, "POST", "/upload-multipart/create")
    assert creates and creates[0].headers["x-ga-apikey"] == SECRET
    puts = [item for item in transport.seen if item.method == "PUT"]
    assert len(puts) == 3
    assert all(item.headers.get("x-ga-apikey") is None for item in puts)
    assert all("X-Amz-Signature" in str(item.url) for item in puts)
    complete = json.loads(_by_method(transport, "POST", "/upload-multipart/complete")[0].content)
    assert [part["partNumber"] for part in complete["parts"]] == [1, 2, 3]
    assert [part["awsETag"] for part in complete["parts"]] == ["0", "1", "2"]
    job = _by_method(transport, "POST", "/jobs")[0]
    assert job.url.path.endswith("/gsep_dme_dtrack_v1/jobs")
    assert json.loads(job.content) == {"audioUploadId": "up-1"}
    assert "type" not in json.loads(job.content)
    assert transport.polls == 2
    text = caplog.text
    assert SECRET not in text
    assert "X-Amz-Signature" not in text
    assert "super-secret" not in repr(client)
    assert [item[0] for item in notes if item[1] == "done"] == [
        "gaudio_upload",
        "gaudio_wait",
        "gaudio_download",
    ]
    assert ("gaudio_wait", "tick", "waiting") in notes
    progress_text = " ".join(str(item) for item in notes)
    assert SECRET not in progress_text
    assert "X-Amz" not in progress_text


def test_vocal_mode_posts_the_music_product(tmp_path):
    transport = Scripted(b"RIFFdownloaded")
    client, src = _client(tmp_path, transport)

    client.separate(src, tmp_path / "vocal.wav", "vocal", duration_sec=12)

    job = _by_method(transport, "POST", "/jobs")[0]
    assert job.url.path.endswith("/gsep_music_hq_v1/jobs")
    assert json.loads(job.content) == {"audioUploadId": "up-1", "type": "vocal"}


def test_api_error_text_is_scrubbed(tmp_path):
    transport = Scripted(b"RIFFdownloaded", fail_message=f"Insufficient credit {SECRET}")
    client, src = _client(tmp_path, transport)

    with pytest.raises(SumikoeError) as caught:
        client.separate(src, tmp_path / "out.wav", "dme", duration_sec=3)

    assert SECRET not in caught.value.en
    assert SECRET not in caught.value.ja
    assert "1102" in caught.value.en
    assert "[REDACTED]" in caught.value.en


def test_limits_match_the_published_product_caps():
    assert_within_limits("dme", nbytes=1000, duration_sec=45 * 60)
    with pytest.raises(SumikoeError):
        assert_within_limits("vocal", nbytes=1000, duration_sec=21 * 60)
    with pytest.raises(SumikoeError):
        assert_within_limits("dme", nbytes=1000, duration_sec=201 * 60)
    with pytest.raises(SumikoeError):
        assert_within_limits("vocal", nbytes=(1 * 1024**3) + 1, duration_sec=10)


def test_clean_etag_and_redact():
    assert clean_etag(' W/"abc" ') == "abc"
    assert redact(f"see {SECRET} here", SECRET) == "see [REDACTED] here"
