"""Authentication and input limits for the Hunyuan3D HTTP API."""
import base64
import hashlib
import hmac
import ipaddress
import re
from io import BytesIO
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException
from PIL import Image
from starlette.datastructures import Headers
from starlette.middleware.cors import CORSMiddleware
from starlette.routing import get_route_path
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


_KEY = re.compile(r"[A-Za-z0-9._~-]{32,}")  # RFC 3986 unreserved characters
_ORIGIN = re.compile(
    r"(https?)://(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?", re.ASCII | re.I
)
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_BASE64_WHITESPACE = str.maketrans('', '', ' \t\r\n\v\f')
_DATA_IMAGE = re.compile(r"data:image/[a-z0-9][a-z0-9.+-]*;base64,", re.ASCII | re.I)
# Only raster decoders used for input photos; do not dispatch to document or external renderers.
_IMAGE_FORMATS = ("BMP", "GIF", "JPEG", "PNG", "TIFF", "WEBP")


def validate_api_key(key: str) -> str:
    """Validate a configured bearer key without including it in diagnostics."""
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError("Set HY3D_API_KEY to at least 32 URL-safe ASCII characters (A-Z, a-z, 0-9, '.', '_', '~', '-').")
    return key


def _normalize_origin(origin: str) -> str:
    match = _ORIGIN.fullmatch(origin) if isinstance(origin, str) else None
    if not match:
        raise ValueError("Expected an explicit HTTP(S) origin without a path or credentials.")
    scheme, host, port = match.groups()
    scheme, host = scheme.lower(), host.lower()
    if host.startswith("["):
        try:
            host = f"[{ipaddress.IPv6Address(host[1:-1])}]"
        except ValueError:
            raise ValueError("Invalid IPv6 address in CORS origin.") from None
    else:
        labels = host.removesuffix(".").split(".")
        if len(host.removesuffix(".")) > 253 or not all(_HOST_LABEL.fullmatch(label) for label in labels):
            raise ValueError("Invalid hostname in CORS origin.")
        if all(label.isdecimal() for label in labels):
            try:
                host = str(ipaddress.IPv4Address(host.removesuffix(".")))
            except ValueError:
                raise ValueError("Invalid IPv4 address in CORS origin.") from None
    if port is not None:
        number = int(port)
        if not 1 <= number <= 65535:
            raise ValueError("Invalid port in CORS origin.")
        if number != (443 if scheme == "https" else 80):
            return f"{scheme}://{host}:{number}"
    return f"{scheme}://{host}"


class _SecurityMiddleware:
    def __init__(self, app: ASGIApp, key_digest: bytes, origins: list[str], max_body_bytes: int,
                 docs_paths: frozenset[str], max_inflight_requests: int) -> None:
        self.app = app
        self.key_digest = key_digest
        self.max_body_bytes = max_body_bytes
        self.body_slots = BoundedSemaphore(max_inflight_requests)
        self.docs_paths = docs_paths
        # CORS terminates preflights itself; it never forwards them as authenticated requests.
        self.http = CORSMiddleware(
            self._guard, allow_origins=origins, allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"], allow_credentials=False,
        ) if origins else self._guard

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":  # This API exposes HTTP endpoints only.
            await send({"type": "websocket.close", "code": 1008})
        elif scope["type"] != "http":
            await self.app(scope, receive, send)
        elif get_route_path(scope) in self.docs_paths:
            await self._guard(scope, receive, send)  # Documentation never grants cross-origin access.
        else:
            await self.http(scope, receive, send)

    async def _guard(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = Headers(scope=scope)
        path = get_route_path(scope)
        public = scope["method"] == "GET" and (path == "/health" or path in self.docs_paths)
        if not public:
            auth = headers.getlist("authorization")
            scheme, _, token = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                self.key_digest, hashlib.sha256(token.encode("latin-1")).digest()
            ):
                response = JSONResponse({"detail": "Unauthorized"}, 401, headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
            scope.setdefault("state", {})["owner"] = self.key_digest.hex()

        lengths = headers.getlist("content-length")
        length = None
        if lengths:
            if (len(lengths) != 1 or "transfer-encoding" in headers or not lengths[0].isascii()
                    or not lengths[0].isdigit()):
                await JSONResponse({"detail": "Invalid Content-Length"}, 400)(scope, receive, send)
                return
            # Compare decimal strings before conversion: an untrusted header can exceed int's digit limit.
            length = lengths[0].lstrip("0") or "0"
            maximum = str(self.max_body_bytes)
            if (len(length), length) > (len(maximum), maximum):
                await JSONResponse({"detail": "Request body too large"}, 413)(scope, receive, send)
                return

        if scope["method"] in ("GET", "HEAD"):
            if length not in (None, "0") or "transfer-encoding" in headers:
                await JSONResponse({"detail": "Unexpected request body"}, 400)(scope, receive, send)
                return
            # These endpoints never consume a body. Do not wait for or buffer anonymous GET uploads.
            await self.app(scope, receive, send)
            return

        if not self.body_slots.acquire(blocking=False):
            await JSONResponse({"detail": "Too many in-flight requests"}, 429)(scope, receive, send)
            return
        try:
            await self._bounded_request(scope, receive, send, int(length) if length is not None else None)
        finally:
            self.body_slots.release()

    async def _bounded_request(self, scope: Scope, receive: Receive, send: Send, length: int | None) -> None:
        # A bounded buffer makes the limit independent of Content-Length, parser and route behavior.
        # Never append an oversize chunk, and avoid keeping one Python object per tiny chunk.
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(chunk) > self.max_body_bytes - len(body):
                await JSONResponse({"detail": "Request body too large"}, 413)(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        if length is not None and len(body) != length:
            await JSONResponse({"detail": "Invalid Content-Length"}, 400)(scope, receive, send)
            return

        buffered = True

        async def replay() -> Message:
            nonlocal buffered
            if buffered:
                buffered = False
                data = bytes(body)
                body.clear()
                return {"type": "http.request", "body": data, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def install_security(app: FastAPI, api_key: str, origins: list[str], max_body_bytes: int,
                     docs_enabled: bool = False, *, max_inflight_requests: int = 5) -> None:
    """Install before serving. Public docs, if requested, use the app's configured GET paths."""
    key_digest = hashlib.sha256(validate_api_key(api_key).encode("ascii")).digest()
    if type(max_body_bytes) is not int or max_body_bytes <= 0:
        raise ValueError("max_body_bytes must be a positive integer.")
    if type(max_inflight_requests) is not int or max_inflight_requests <= 0:
        raise ValueError("max_inflight_requests must be a positive integer.")
    if not isinstance(origins, list):
        raise ValueError("CORS origins must be a list of explicit HTTP(S) origins.")
    allowed_origins = [_normalize_origin(origin) for origin in origins]
    docs_paths = set()
    if docs_enabled and app.openapi_url:
        docs_paths.update(path for path in (app.openapi_url, app.docs_url, app.redoc_url) if path)
        if app.docs_url and app.swagger_ui_oauth2_redirect_url:
            docs_paths.add(app.swagger_ui_oauth2_redirect_url)
    app.add_middleware(_SecurityMiddleware, key_digest=key_digest, origins=allowed_origins,
                       max_body_bytes=max_body_bytes, docs_paths=frozenset(docs_paths),
                       max_inflight_requests=max_inflight_requests)


def normalize_image(encoded: str, max_pixels: int) -> str:
    """Validate the input raster before enqueueing; the worker expects bare base64."""
    if type(max_pixels) is not int or max_pixels <= 0:
        raise ValueError("max_pixels must be a positive integer.")
    if not isinstance(encoded, str):
        raise HTTPException(422, "Invalid image")
    prefix = _DATA_IMAGE.match(encoded)
    if prefix:
        encoded = encoded[prefix.end():]
    # MIME encoders wrap lines; discard ASCII whitespace, not arbitrary non-alphabet bytes.
    encoded = encoded.translate(_BASE64_WHITESPACE)
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(data), formats=_IMAGE_FORMATS) as image:
            if image.width * image.height > max_pixels:
                raise HTTPException(413, "Image pixel limit exceeded")
            image.verify()
        # verify() checks container integrity, but may not decode pixels (e.g. JPEG).
        with Image.open(BytesIO(data), formats=_IMAGE_FORMATS) as image:
            image.load()
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Image pixel limit exceeded") from None
    except MemoryError:
        raise
    except Exception:  # Different Pillow format plugins raise different errors for malformed data.
        raise HTTPException(422, "Invalid image") from None
    return encoded
