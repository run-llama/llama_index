# Browser Use Web Reader

[Browser Use](https://browser-use.com) provides cloud browsers that you control over the Chrome DevTools Protocol (CDP).

`BrowserUseWebReader` starts a cloud browser, loads each URL with Playwright, returns the rendered pages as documents and stops the browser when it is done.

## Installation and setup

- Get an API key from [cloud.browser-use.com](https://cloud.browser-use.com) and set it as the `BROWSER_USE_API_KEY` environment variable.
- Install the reader:

```bash
pip install llama-index-readers-web
```

## Loading documents

```python
from llama_index.readers.web import BrowserUseWebReader

reader = BrowserUseWebReader()
docs = reader.load_data(
    urls=["https://example.com"],
    # Return the visible text instead of HTML
    text_content=True,
)
```

### Parameters

`BrowserUseWebReader(...)`:

- `api_key` Optional. Defaults to the `BROWSER_USE_API_KEY` environment variable.
- `proxy_country_code` Optional. Country code for the browser's proxy, e.g. `"us"` or `"de"`.
- `profile_id` Optional. ID of a Browser Use profile to reuse cookies and logins.
- `timeout` Optional. Session timeout in minutes.

`load_data(...)`:

- `urls` Required. A list of URLs to load.
- `text_content` Return only the visible text. Default is `False` (HTML).
