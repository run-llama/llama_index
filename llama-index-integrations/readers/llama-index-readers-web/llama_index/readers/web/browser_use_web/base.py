import logging
import os
from typing import Any, Dict, Iterator, Optional, Sequence

import httpx
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

logger = logging.getLogger(__name__)

BROWSER_USE_API_URL = "https://api.browser-use.com/api/v4"


class BrowserUseWebReader(BaseReader):
    """
    Browser Use Web Reader.

    Load JavaScript-rendered web pages using a cloud browser from Browser Use,
    controlled over CDP with Playwright. The browser is stopped after loading.
    Get your API key from https://cloud.browser-use.com

    Args:
        api_key: The Browser Use API key, can be set as an environment variable `BROWSER_USE_API_KEY` or passed directly
        proxy_country_code: Optional country code for the browser's proxy (e.g. "us", "de").
        profile_id: Optional ID of a Browser Use profile to load cookies and logins from.
        timeout: Optional session timeout in minutes. The browser is stopped when loading finishes either way.
        api_url: Base URL of the Browser Use API.

    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        proxy_country_code: Optional[str] = None,
        profile_id: Optional[str] = None,
        timeout: Optional[int] = None,
        api_url: str = BROWSER_USE_API_URL,
    ) -> None:
        api_key = api_key or os.getenv("BROWSER_USE_API_KEY")
        if not api_key:
            raise ValueError(
                "`api_key` is required, please set the `BROWSER_USE_API_KEY` environment variable or pass it directly"
            )
        self.api_key = api_key
        self.proxy_country_code = proxy_country_code
        self.profile_id = profile_id
        self.timeout = timeout
        self.api_url = api_url.rstrip("/")

    def _create_browser(self, client: httpx.Client) -> Dict[str, Any]:
        body: Dict[str, Any] = {}
        if self.proxy_country_code is not None:
            body["proxyCountryCode"] = self.proxy_country_code
        if self.profile_id is not None:
            body["profileId"] = self.profile_id
        if self.timeout is not None:
            body["timeout"] = self.timeout
        response = client.post(f"{self.api_url}/browsers", json=body)
        if response.is_error:
            raise httpx.HTTPStatusError(
                f"Failed to create Browser Use browser: HTTP {response.status_code}: {response.text}",
                request=response.request,
                response=response,
            )
        return response.json()

    def _stop_browser(self, client: httpx.Client, browser_id: str) -> None:
        try:
            response = client.patch(
                f"{self.api_url}/browsers/{browser_id}", json={"action": "stop"}
            )
            response.raise_for_status()
        except httpx.HTTPError as e:
            logger.warning(
                f"Failed to stop Browser Use browser {browser_id}: {e}. "
                "It keeps running until its session timeout."
            )

    def lazy_load_data(
        self,
        urls: Sequence[str],
        text_content: bool = False,
    ) -> Iterator[Document]:
        """
        Load pages from URLs.

        Args:
            urls: List of URLs to load.
            text_content: Return the visible text of each page instead of its HTML.

        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise ImportError(
                "`playwright` package not found, please run `pip install playwright`"
            )

        with httpx.Client(
            headers={"X-Browser-Use-API-Key": self.api_key}, timeout=60
        ) as client:
            session = self._create_browser(client)
            try:
                with sync_playwright() as p:
                    browser = p.chromium.connect_over_cdp(session["cdpUrl"])
                    context = (
                        browser.contexts[0]
                        if browser.contexts
                        else browser.new_context()
                    )
                    try:
                        page = context.pages[0] if context.pages else context.new_page()
                        for url in urls:
                            page.goto(url)
                            text = (
                                page.inner_text("body")
                                if text_content
                                else page.content()
                            )
                            yield Document(
                                text=text,
                                metadata={"url": url, "title": page.title()},
                            )
                    finally:
                        browser.close()
            finally:
                self._stop_browser(client, session["id"])
