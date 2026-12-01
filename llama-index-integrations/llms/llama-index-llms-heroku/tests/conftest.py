import os
import pytest
from typing import Generator


@pytest.fixture(autouse=True)
def clean_env() -> Generator[None, None, None]:
    """Clean up environment variables before and after each test."""
    # Store original environment variables
    original_env = {}
    for key in ["INFERENCE_KEY", "INFERENCE_URL", "INFERENCE_MODEL_ID"]:
        if key in os.environ:
            original_env[key] = os.environ[key]
            del os.environ[key]

    yield

    # Restore original environment variables
    for key, value in original_env.items():
        os.environ[key] = value


@pytest.fixture()
def masked_env_var() -> str:
    """Return a masked environment variable for testing."""
    return "test-key-12345"


@pytest.fixture(autouse=True)
def _httpx2_through_httpx_mock(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Let httpx_mock see requests sent with httpx2.

    openai>=3 sends requests with httpx2, which pytest_httpx does not patch.
    In tests that use httpx_mock, replay each httpx2 request through httpx's
    (mocked) transport and convert the response back.
    """
    if "httpx_mock" not in request.fixturenames:
        return
    try:
        import httpx2
    except ImportError:  # openai<3 still sends requests with httpx
        return
    import httpx

    request.getfixturevalue("httpx_mock")
    # The body is already decoded, so drop headers that describe the wire form.
    skip_headers = (b"content-encoding", b"content-length", b"transfer-encoding")

    def to_httpx(req: "httpx2.Request", content: bytes) -> httpx.Request:
        # httpx2 lowercases header names; restore the casing httpx kept, since
        # httpx_mock's match_headers compares names case-sensitively.
        headers = [
            (b"-".join(part.capitalize() for part in k.split(b"-")), v)
            for k, v in req.headers.raw
        ]
        return httpx.Request(req.method, str(req.url), headers=headers, content=content)

    def to_httpx2(
        resp: httpx.Response, req: "httpx2.Request", content: bytes
    ) -> "httpx2.Response":
        headers = [(k, v) for k, v in resp.headers.raw if k.lower() not in skip_headers]
        return httpx2.Response(
            resp.status_code, headers=headers, content=content, request=req
        )

    def handle_request(
        self: "httpx2.HTTPTransport", req: "httpx2.Request"
    ) -> "httpx2.Response":
        with httpx.HTTPTransport() as transport:
            resp = transport.handle_request(to_httpx(req, req.read()))
            return to_httpx2(resp, req, resp.read())

    async def handle_async_request(
        self: "httpx2.AsyncHTTPTransport", req: "httpx2.Request"
    ) -> "httpx2.Response":
        async with httpx.AsyncHTTPTransport() as transport:
            resp = await transport.handle_async_request(
                to_httpx(req, await req.aread())
            )
            return to_httpx2(resp, req, await resp.aread())

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setattr(
        httpx2.AsyncHTTPTransport, "handle_async_request", handle_async_request
    )
