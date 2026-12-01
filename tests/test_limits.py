import contextlib

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.limits import RateLimitMiddleware


def make_app(**limits):
    app = FastAPI()

    @app.get("/api/ping")
    def ping():
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        with contextlib.suppress(WebSocketDisconnect):
            await websocket.receive_text()

    app.add_middleware(RateLimitMiddleware, **limits)
    return app


def test_http_burst_then_429():
    client = TestClient(make_app(rate_per_second=0.001, burst=3))
    codes = [client.get("/api/ping").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    r = client.get("/api/ping")
    assert int(r.headers["retry-after"]) >= 1


def test_unlimited_routes_are_not_counted():
    client = TestClient(make_app(rate_per_second=0.001, burst=1))
    assert all(client.get("/health").status_code == 200 for _ in range(10))


def test_limits_are_per_client_ip():
    client = TestClient(make_app(rate_per_second=0.001, burst=1))
    assert client.get("/api/ping", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    assert client.get("/api/ping", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 429
    assert client.get("/api/ping", headers={"x-forwarded-for": "2.2.2.2, 10.0.0.1"}).status_code == 200


def test_websocket_connections_capped_per_ip():
    client = TestClient(make_app(ws_per_ip=2))
    with client.websocket_connect("/ws"), client.websocket_connect("/ws"):
        with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect("/ws"):
            pass
        assert refused.value.code == 1008
    # slots are released when connections close
    with client.websocket_connect("/ws"):
        pass
