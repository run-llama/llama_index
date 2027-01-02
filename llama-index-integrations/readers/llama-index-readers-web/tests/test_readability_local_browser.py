from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from llama_index.core.node_parser.interface import TextSplitter
from llama_index.readers.web import ReadabilityWebPageReader

LOCAL_URL = "http://127.0.0.1:8080/article"
ARTICLE = {
    "title": "Local guide",
    "length": 12,
    "excerpt": "A test guide",
    "byline": "Fixture",
    "dir": "ltr",
    "lang": "en",
    "siteName": "Local Docs",
    "textContent": "Ａ local text",
}


@pytest.fixture
def playwright_manager(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    manager = MagicMock()
    monkeypatch.setattr("playwright.async_api.async_playwright", lambda: manager)
    return manager


@pytest.fixture
def launch_browser(playwright_manager: MagicMock) -> AsyncMock:
    page = AsyncMock(set_default_timeout=Mock())
    page.evaluate.return_value = ARTICLE.copy()
    browser = AsyncMock()
    browser.new_page.return_value = page
    launch = AsyncMock(return_value=browser)
    playwright_manager.__aenter__.return_value = SimpleNamespace(
        chromium=SimpleNamespace(launch=launch)
    )
    return launch


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("proxy", "launch_kwargs"),
    [
        (None, {}),
        ("http://127.0.0.1:3128", {"proxy": {"server": "http://127.0.0.1:3128"}}),
    ],
)
async def test_existing_launch_options_unchanged(
    launch_browser: AsyncMock, proxy: str | None, launch_kwargs: dict
) -> None:
    reader = ReadabilityWebPageReader(proxy=proxy)
    documents = await reader.async_load_data("https://example.test/article")

    launch_browser.assert_awaited_once_with(headless=True, **launch_kwargs)
    launch_browser.return_value.new_page.assert_awaited_once_with(
        ignore_https_errors=True
    )
    launch_browser.return_value.close.assert_awaited_once()
    assert documents[0].text == "A local text"


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [LOCAL_URL, "http://[::1]/article"])
async def test_local_executable_is_used_only_for_the_explicit_call(
    launch_browser: AsyncMock, tmp_path: Path, url: str
) -> None:
    reader = ReadabilityWebPageReader()
    executable = tmp_path / "browser"

    documents = await reader.async_load_local_data(url, executable_path=executable)

    launch_browser.assert_awaited_once_with(headless=True, executable_path=executable)
    browser = launch_browser.return_value
    browser.new_page.return_value.goto.assert_awaited_once_with(
        url, wait_until="domcontentloaded"
    )
    browser.new_page.return_value.close.assert_awaited_once()
    browser.close.assert_awaited_once()
    assert documents[0].text == "A local text"
    assert documents[0].metadata == {
        key: value for key, value in ARTICLE.items() if key != "textContent"
    }

    launch_browser.reset_mock()
    await reader.async_load_data(LOCAL_URL)
    launch_browser.assert_awaited_once_with(headless=True)


@pytest.mark.asyncio
async def test_local_executable_splits_normalized_text(
    launch_browser: AsyncMock, tmp_path: Path
) -> None:
    class FixtureSplitter(TextSplitter):
        def split_text(self, text: str) -> list[str]:
            return text.split(" ", 1)

    reader = ReadabilityWebPageReader(text_splitter=FixtureSplitter())

    documents = await reader.async_load_local_data(
        LOCAL_URL, executable_path=tmp_path / "browser"
    )

    assert [document.text for document in documents] == ["A", "local text"]
    expected_metadata = {
        key: value for key, value in ARTICLE.items() if key != "textContent"
    }
    assert [document.metadata for document in documents] == [
        expected_metadata,
        expected_metadata,
    ]


@pytest.mark.asyncio
async def test_local_parse_failure_exits_playwright_context(
    launch_browser: AsyncMock, playwright_manager: MagicMock, tmp_path: Path
) -> None:
    error = RuntimeError("parse failed")
    page = launch_browser.return_value.new_page.return_value
    page.evaluate.side_effect = error
    executable = tmp_path / "browser"

    with pytest.raises(RuntimeError, match="parse failed") as raised:
        await ReadabilityWebPageReader().async_load_local_data(
            LOCAL_URL, executable_path=executable
        )

    assert raised.value is error
    launch_browser.assert_awaited_once_with(headless=True, executable_path=executable)
    playwright_manager.__aexit__.assert_awaited_once()
    assert playwright_manager.__aexit__.await_args.args[:2] == (RuntimeError, error)


@pytest.mark.asyncio
async def test_local_executable_rejects_a_configured_proxy(
    launch_browser: AsyncMock, tmp_path: Path
) -> None:
    reader = ReadabilityWebPageReader(proxy="http://127.0.0.1:3128")

    with pytest.raises(ValueError, match="proxy"):
        await reader.async_load_local_data(
            LOCAL_URL, executable_path=tmp_path / "browser"
        )

    launch_browser.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/article",
        "http://localhost/article",
        "http://127.0.0.1.example.test/article",
        "http://127.0.0.1\\example.test/article",
        "http://127.0.0.1@example.test/article",
        "http://user@127.0.0.1/article",
        "http://127.0.0.1:65536/article",
        "http://127.0.0.1:0/article",
        "http://[::1]suffix/article",
        "\nhttp://127.0.0.1/article",
        "file:///article.html",
    ],
)
async def test_local_executable_rejects_non_loopback_http_input(
    launch_browser: AsyncMock, tmp_path: Path, url: str
) -> None:
    with pytest.raises(ValueError, match="loopback"):
        await ReadabilityWebPageReader().async_load_local_data(
            url, executable_path=tmp_path / "browser"
        )

    launch_browser.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_executable_must_be_an_absolute_path(
    launch_browser: AsyncMock,
) -> None:
    with pytest.raises(ValueError, match="absolute"):
        await ReadabilityWebPageReader().async_load_local_data(
            LOCAL_URL, executable_path=Path("browser")
        )

    launch_browser.assert_not_awaited()


@pytest.mark.asyncio
async def test_string_path_is_not_implicitly_converted(
    launch_browser: AsyncMock, tmp_path: Path
) -> None:
    with pytest.raises(TypeError, match="Path"):
        await ReadabilityWebPageReader().async_load_local_data(
            LOCAL_URL,
            executable_path=str(tmp_path / "browser"),  # type: ignore[arg-type]
        )

    launch_browser.assert_not_awaited()


@pytest.mark.asyncio
async def test_ordinary_reader_entry_points_do_not_take_executable_paths(
    launch_browser: AsyncMock, tmp_path: Path
) -> None:
    kwargs = {"executable_path": tmp_path / "browser"}

    with pytest.raises(TypeError, match="executable_path"):
        ReadabilityWebPageReader(**kwargs)  # type: ignore[arg-type]
    reader = ReadabilityWebPageReader()
    with pytest.raises(TypeError, match="executable_path"):
        reader.load_data(LOCAL_URL, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="executable_path"):
        await reader.async_load_data(LOCAL_URL, **kwargs)  # type: ignore[arg-type]

    launch_browser.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_launch_error_does_not_fall_back(
    launch_browser: AsyncMock, tmp_path: Path
) -> None:
    executable = tmp_path / "browser"
    launch_browser.side_effect = RuntimeError("launch failed")

    with pytest.raises(RuntimeError, match="launch failed"):
        await ReadabilityWebPageReader().async_load_local_data(
            LOCAL_URL, executable_path=executable
        )

    launch_browser.assert_awaited_once_with(headless=True, executable_path=executable)
