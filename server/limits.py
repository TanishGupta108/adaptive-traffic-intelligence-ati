"""Per-client limits for a public deployment (ASGI middleware).

- HTTP: a token bucket per client IP on the routes that do work
  (/reset, /step, /api/*). Over the limit: 429 with a Retry-After header.
- WebSocket /ws: at most WS_PER_IP open connections per client IP; extra
  connections are refused before they are accepted.

The client IP is the first X-Forwarded-For entry when present (Hugging Face
Spaces and most PaaS hosts sit behind a proxy), otherwise the socket peer.
Limits are in-memory, so they apply per server process.
"""

import json
import threading
import time
from collections import defaultdict

LIMITED_PREFIXES = ("/reset", "/step", "/api/")


class RateLimitMiddleware:
    def __init__(self, app, rate_per_second: float = 20.0, burst: int = 100, ws_per_ip: int = 4):
        self.app = app
        self.rate = rate_per_second
        self.burst = burst
        self.ws_per_ip = ws_per_ip
        self._buckets: dict[str, tuple[float, float]] = {}
        self._sockets: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    @staticmethod
    def client_ip(scope) -> str:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                return value.decode("latin-1").split(",")[0].strip()
        client = scope.get("client")
        return client[0] if client else "unknown"

    def _take_token(self, ip: str) -> float:
        """Take one token; return 0 if allowed, else seconds until a token is free."""
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(ip, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[ip] = (tokens - 1, now)
                return 0.0
            self._buckets[ip] = (tokens, now)
            if len(self._buckets) > 10_000:  # forget idle clients
                self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < 60}
            return (1 - tokens) / self.rate

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith(LIMITED_PREFIXES):
            wait = self._take_token(self.client_ip(scope))
            if wait:
                body = json.dumps({"detail": "Too many requests; slow down."}).encode()
                await send(
                    {
                        "type": "http.response.start",
                        "status": 429,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"retry-after", str(max(1, round(wait))).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return

        if scope["type"] == "websocket" and scope["path"] == "/ws":
            ip = self.client_ip(scope)
            with self._lock:
                allowed = self._sockets[ip] < self.ws_per_ip
                if allowed:
                    self._sockets[ip] += 1
            if not allowed:
                await receive()  # the websocket.connect message
                reason = "Too many connections from this address"
                await send({"type": "websocket.close", "code": 1008, "reason": reason})
                return
            try:
                await self.app(scope, receive, send)
            finally:
                with self._lock:
                    self._sockets[ip] -= 1
                    if self._sockets[ip] <= 0:
                        del self._sockets[ip]
            return

        await self.app(scope, receive, send)
