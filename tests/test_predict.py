"""Tests for the /predict endpoint — concurrent task execution, response format."""
import asyncio
import json

import pytest
import httpx
from fastapi.responses import JSONResponse

import src.main as main
from src.main import app


@pytest.fixture
def client():
    """Async test client against the FastAPI app (no real server needed)."""
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def _entries(*task_types):
    """Build an entries JSON for the given task types."""
    entries = {}
    if "clip" in task_types:
        entries["clip"] = {"visual": {"modelName": "ViT-B-32__openai"}}
    if "clip-text" in task_types:
        entries["clip"] = {"textual": {"modelName": "ViT-B-32__openai"}}
    if "facial-recognition" in task_types:
        entries["facial-recognition"] = {"detection": {}, "recognition": {}}
    if "ocr" in task_types:
        entries["ocr"] = {"detection": {}, "recognition": {}}
    return json.dumps(entries)


# --- Basic endpoint tests ---

@pytest.mark.asyncio
async def test_ping(client):
    resp = await client.get("/ping")
    assert resp.status_code == 200
    assert resp.text == "pong"


@pytest.mark.asyncio
async def test_root(client):
    resp = await client.get("/")
    assert resp.status_code == 200
    assert resp.json()["message"] == "Immich ML"


@pytest.mark.asyncio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["stub_mode"] is True


# --- Predict: single tasks ---

@pytest.mark.asyncio
async def test_predict_clip_visual(client, test_image_bytes):
    resp = await client.post(
        "/predict",
        data={"entries": _entries("clip")},
        files={"image": ("test.jpg", test_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "clip" in data
    embedding = json.loads(data["clip"])
    assert len(embedding) == 512
    assert "imageHeight" in data
    assert "imageWidth" in data


@pytest.mark.asyncio
async def test_predict_clip_text(client):
    resp = await client.post(
        "/predict",
        data={"entries": _entries("clip-text"), "text": "a photo of a cat"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "clip" in data
    embedding = json.loads(data["clip"])
    assert len(embedding) == 512


@pytest.mark.asyncio
async def test_predict_faces(client, test_image_bytes):
    resp = await client.post(
        "/predict",
        data={"entries": _entries("facial-recognition")},
        files={"image": ("test.jpg", test_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "facial-recognition" in data
    faces = data["facial-recognition"]
    assert isinstance(faces, list)
    # Stub mode returns 1 fake face
    assert len(faces) == 1
    assert "boundingBox" in faces[0]
    assert "embedding" in faces[0]
    assert "score" in faces[0]


@pytest.mark.asyncio
async def test_predict_ocr(client, test_image_bytes):
    resp = await client.post(
        "/predict",
        data={"entries": _entries("ocr")},
        files={"image": ("test.jpg", test_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "ocr" in data
    ocr = data["ocr"]
    assert "text" in ocr
    assert "box" in ocr
    assert "boxScore" in ocr
    assert "textScore" in ocr


# --- Predict: concurrent tasks ---

@pytest.mark.asyncio
async def test_predict_all_three_tasks(client, test_image_bytes):
    """All 3 tasks in one request — tests asyncio.gather path."""
    entries = json.dumps({
        "clip": {"visual": {"modelName": "ViT-B-32__openai"}},
        "facial-recognition": {"detection": {}, "recognition": {}},
        "ocr": {"detection": {}, "recognition": {}},
    })
    resp = await client.post(
        "/predict",
        data={"entries": entries},
        files={"image": ("test.jpg", test_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "clip" in data
    assert "facial-recognition" in data
    assert "ocr" in data
    assert "imageHeight" in data
    assert "imageWidth" in data


# --- Error handling ---

@pytest.mark.asyncio
async def test_predict_no_image_or_text(client):
    resp = await client.post("/predict", data={"entries": _entries("clip")})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_predict_invalid_json(client, test_image_bytes):
    resp = await client.post(
        "/predict",
        data={"entries": "not json"},
        files={"image": ("test.jpg", test_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_predict_empty_tasks(client, test_image_bytes):
    """Empty entries dict — should return 200 with just image dimensions."""
    resp = await client.post(
        "/predict",
        data={"entries": "{}"},
        files={"image": ("test.jpg", test_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "imageHeight" in data
    assert "clip" not in data


# --- Backpressure & timeout (ml-7j8.2) ---

@pytest.fixture
def reset_semaphore():
    """Isolate semaphore mutations so a test's custom sizing doesn't leak."""
    saved = main._request_semaphore
    main._request_semaphore = None
    try:
        yield
    finally:
        main._request_semaphore = saved


@pytest.mark.asyncio
async def test_slow_processing_is_not_cancelled_by_timeout(
    client, monkeypatch, reset_semaphore
):
    """Once a slot is acquired, processing must run to completion even if it
    exceeds request_timeout. The timeout only bounds queue wait — wrapping the
    uncancellable thread-pool work in it would orphan a pool thread.
    """
    monkeypatch.setattr(main.settings, "request_timeout", 0.3)

    async def slow_process(entries, image, text):
        # Far longer than request_timeout, but the semaphore was free so no
        # queue wait occurred — this should NOT be cancelled.
        await asyncio.sleep(1.0)
        return JSONResponse({"slow": "done"})

    monkeypatch.setattr(main, "_process_predict", slow_process)

    resp = await client.post("/predict", data={"entries": _entries("clip")})
    assert resp.status_code == 200
    assert resp.json() == {"slow": "done"}


@pytest.mark.asyncio
async def test_queue_wait_times_out_with_503(client, monkeypatch, reset_semaphore):
    """When all slots are busy, a request that waits longer than request_timeout
    for a slot gets 503 — backpressure still works.
    """
    monkeypatch.setattr(main.settings, "max_concurrent_requests", 1)
    monkeypatch.setattr(main.settings, "request_timeout", 0.3)

    release = asyncio.Event()

    async def blocking_process(entries, image, text):
        await release.wait()
        return JSONResponse({"ok": True})

    monkeypatch.setattr(main, "_process_predict", blocking_process)

    # First request grabs the only slot and parks inside processing.
    holder = asyncio.create_task(
        client.post("/predict", data={"entries": _entries("clip")})
    )
    await asyncio.sleep(0.05)  # let the holder acquire the slot

    # Second request must wait for the slot and time out → 503.
    resp = await client.post("/predict", data={"entries": _entries("clip")})
    assert resp.status_code == 503
    assert "overloaded" in resp.json()["detail"].lower()

    # Let the holder finish cleanly.
    release.set()
    holder_resp = await holder
    assert holder_resp.status_code == 200


@pytest.mark.asyncio
async def test_semaphore_not_leaked_on_queue_timeout(
    client, monkeypatch, reset_semaphore
):
    """After a queue-wait timeout, the slot must be reusable — no permit leak."""
    monkeypatch.setattr(main.settings, "max_concurrent_requests", 1)
    monkeypatch.setattr(main.settings, "request_timeout", 0.3)

    release = asyncio.Event()

    async def blocking_process(entries, image, text):
        await release.wait()
        return JSONResponse({"ok": True})

    monkeypatch.setattr(main, "_process_predict", blocking_process)

    holder = asyncio.create_task(
        client.post("/predict", data={"entries": _entries("clip")})
    )
    await asyncio.sleep(0.05)

    # This one times out waiting for the slot.
    timed_out = await client.post("/predict", data={"entries": _entries("clip")})
    assert timed_out.status_code == 503

    # Release the holder; the slot must be fully available again.
    release.set()
    assert (await holder).status_code == 200

    # A fresh request now sails through — proving the permit wasn't leaked.
    monkeypatch.setattr(main, "_process_predict", _passthrough_process)
    resp = await client.post("/predict", data={"entries": _entries("clip")})
    assert resp.status_code == 200


async def _passthrough_process(entries, image, text):
    return JSONResponse({"ok": True})
