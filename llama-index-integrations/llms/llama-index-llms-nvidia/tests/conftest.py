# pants requires this import to recognize the dep
import pytest_asyncio  # noqa: F401

import pytest
import os


from typing import Generator


# this fixture is used to mask the NVIDIA_API_KEY environment variable and restore it
# after the test. it also returns the value of the NVIDIA_API_KEY environment variable
# before it was masked so that it can be used in the test.
@pytest.fixture()
def masked_env_var() -> Generator[str, None, None]:
    var = "NVIDIA_API_KEY"
    # Save the current value of the environment variable, if it exists
    val = os.environ.get(var, None)

    # Remove the environment variable to simulate it being masked during the test
    if val is not None:
        del os.environ[var]

    try:
        # Yield the original value so it can be used in the test
        yield val
    finally:
        # Restore the original environment variable if it was set
        if val is not None:
            os.environ[var] = val
        else:
            # If the variable was not originally set, ensure it's removed
            if var in os.environ:
                del os.environ[var]


def pytest_collection_modifyitems(config, items):
    for item in items:
        # pytest-httpx >= 0.35 asserts that every registered mock is requested;
        # these tests register broad mocks that individual cases don't all hit.
        item.add_marker(
            pytest.mark.httpx_mock(
                assert_all_responses_were_requested=False,
                assert_all_requests_were_expected=False,
                can_send_already_matched_responses=True,
            )
        )
    if "NVIDIA_API_KEY" not in os.environ:
        skip_marker = pytest.mark.skip(
            reason="requires NVIDIA_API_KEY environment variable or --nim-endpoint option"
        )
        for item in items:
            if "integration" in item.keywords and not config.getoption(
                "--nim-endpoint"
            ):
                item.add_marker(skip_marker)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--all-models",
        action="store_true",
        help="Run tests across all models",
    )
    parser.addoption(
        "--model-id",
        action="store",
        help="Run tests for a specific chat model",
    )
    parser.addoption(
        "--nim-endpoint",
        type=str,
        help="Run tests using NIM mode",
    )


def get_mode(config: pytest.Config) -> dict:
    nim_endpoint = config.getoption("--nim-endpoint")
    if nim_endpoint:
        return {"base_url": nim_endpoint}
    return {}


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    from llama_index.llms.nvidia import NVIDIA
    from llama_index.llms.nvidia.base import DEFAULT_MODEL

    mode = get_mode(metafunc.config)

    if "chat_model" in metafunc.fixturenames:
        models = [DEFAULT_MODEL]
        if model := metafunc.config.getoption("--model-id"):
            models = [model]
        elif metafunc.config.getoption("--all-models"):
            models = [model.id for model in NVIDIA(**mode).available_models]
        metafunc.parametrize("chat_model", models, ids=models)


@pytest.fixture()
def mode(request: pytest.FixtureRequest) -> dict:
    return get_mode(request.config)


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
