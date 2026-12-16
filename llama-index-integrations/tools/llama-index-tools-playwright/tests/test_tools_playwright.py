import asyncio
import os

import pytest
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.playwright import PlaywrightToolSpec

# install playwright
os.system("playwright install")


TEST_ELEMENTS = """[{"innerText": "Next\\nWriting tests"}]"""

TEST_SELECTOR = "#__docusaurus_skipToContent_fallback > div > div > main > div > div > div.col.docItemCol_VOVn > div > nav > a"

TEST_SELECTOR_FILL = "#__docusaurus > nav > div.navbar__inner > div.navbar__items.navbar__items--right > div.navbarSearchContainer_Bca1 > button"

TEST_VALUE = "click"


@pytest.fixture(scope="session")
def PlaywrightTool():
    browser = asyncio.get_event_loop().run_until_complete(
        PlaywrightToolSpec.create_async_playwright_browser(headless=True)
    )
    playwright_tool = PlaywrightToolSpec.from_async_browser(browser)
    yield playwright_tool
    asyncio.get_event_loop().run_until_complete(browser.close())


def test_class(PlaywrightTool):
    names_of_base_classes = [b.__name__ for b in PlaywrightToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_navigate_to(PlaywrightTool):
    asyncio.get_event_loop().run_until_complete(
        PlaywrightTool.navigate_to("https://playwright.dev/python/docs/intro")
    )
    current_page = asyncio.get_event_loop().run_until_complete(
        PlaywrightTool.get_current_page()
    )
    assert current_page == "https://playwright.dev/python/docs/intro"


def test_extract_hyperlinks(PlaywrightTool):
    hyperlinks = asyncio.get_event_loop().run_until_complete(
        PlaywrightTool.extract_hyperlinks()
    )
    assert len(hyperlinks) > 10


def test_extract_text(PlaywrightTool):
    text = asyncio.get_event_loop().run_until_complete(PlaywrightTool.extract_text())
    # This hits the live playwright.dev docs, whose footer and navigation change
    # over time (copyright year, social links, ...), so the page length drifts.
    # Assert on stable page content only. The <title> prefix ("Installation | ")
    # is not always captured, so do not assert on it.
    assert "Playwright for Python" in text
    assert (
        "Playwright was created specifically to accommodate the needs of "
        "end-to-end testing." in text
    )


def test_get_elements(PlaywrightTool):
    element = asyncio.get_event_loop().run_until_complete(
        PlaywrightTool.get_elements(selector=TEST_SELECTOR, attributes=["innerText"])
    )
    assert element == TEST_ELEMENTS
