# Readability Webpage Loader

```bash
pip install llama-index-readers-web
```

Extracting relevant information from a fully rendered web page.
During the processing, it is always assumed that web pages used as data sources contain textual content.

It is particularly effective for websites that use client-side rendering.

1. Load the page and wait for it rendered. (playwright)
2. Inject Readability.js to extract the main content.

## Usage

To use this loader, you need to pass in a single of URL.

```python
from llama_index.readers.web import ReadabilityWebPageReader

# or set proxy server for playwright: loader = ReadabilityWebPageReader(proxy="http://your-proxy-server:port")
# For some specific web pages, you may need to set "wait_until" to "networkidle". loader = ReadabilityWebPageReader(wait_until="networkidle")
loader = ReadabilityWebPageReader()

documents = loader.load_data(
    url="https://support.squarespace.com/hc/en-us/articles/206795137-Pages-and-content-basics"
)
```

### Test a local documentation preview with Blood Browser

If you already manage a Playwright `Browser`, use `scrape_page(browser, url)` to
get the raw Readability result. For a trusted local documentation preview,
`async_load_local_data` instead launches the selected executable, returns
`Document` objects with the reader's metadata, normalization and optional
splitting, and manages the browser lifetime. This does not change `load_data`
or `async_load_data`.

The fixture below is for Blood Browser v0.1.14 with Python Playwright 1.66.0 on
Linux x86-64. It does not imply broader browser compatibility. Before running
it, provision and verify the official Blood Browser executable yourself. Run
the script and the browser together inside an isolated environment with
loopback only and no external network access or host credentials. Do not
accept the executable path or page contents from untrusted input.

Save this example as `local_docs.py`:

```python
import asyncio
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from llama_index.readers.web import ReadabilityWebPageReader

PAGE = b"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Workshop Preview</title>
<link rel="icon" href="data:,">
</head><body><main><article id="guide"></article></main>
<script>
const paragraph = document.createElement("p");
paragraph.textContent = "The preview loads its guide with JavaScript. "
  + "Before the workshop, check that the sample gauge, printed checklist, "
  + "and reference cards are on the same table. After the demonstration, "
  + "return the checklist to the binder and leave a note for the next group.";
document.getElementById("guide").append(paragraph);
</script></body></html>"""


class Fixture(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/article":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)


with HTTPServer(("127.0.0.1", 0), Fixture) as server:
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        documents = asyncio.run(
            ReadabilityWebPageReader().async_load_local_data(
                f"http://127.0.0.1:{server.server_port}/article",
                executable_path=Path(sys.argv[1]),
            )
        )
    finally:
        server.shutdown()
        thread.join()

assert len(documents) == 1
assert documents[0].metadata["title"] == "Workshop Preview"
assert documents[0].metadata["lang"] == "en"
print(documents[0].text.strip())
```

In the isolated environment, pass the absolute path to the verified binary:

```bash
python local_docs.py /path/to/verified/blood-browser
```

The output includes `The preview loads its guide with JavaScript.` The server
does not put that text in the article until the script runs. The method accepts
only HTTP URLs on literal `127.0.0.1` or `[::1]` and cannot be combined with a
proxy. It does not install a browser or fall back to another executable. The
URL check does not restrict redirects or subresources.

## Examples

This loader is designed to be used as a way to load data into [LlamaIndex](https://github.com/run-llama/llama_index/).

### LlamaIndex

```python
from llama_index.readers.web import ReadabilityWebPageReader

loader = ReadabilityWebPageReader()
documents = loader.load_data(
    url="https://support.squarespace.com/hc/en-us/articles/206795137-Pages-and-content-basics"
)

index = VectorStoreIndex.from_documents(documents)
print(index.query("What is pages?"))
```

### LangChain

Note: Make sure you change the description of the `Tool` to match your use-case.

```python
from llama_index.core import VectorStoreIndex, download_loader
from langchain.agents import initialize_agent, Tool
from langchain.llms import OpenAI
from langchain.chains.conversation.memory import ConversationBufferMemory

from llama_index.readers.web import ReadabilityWebPageReader

loader = ReadabilityWebPageReader()
documents = loader.load_data(
    url="https://support.squarespace.com/hc/en-us/articles/206795137-Pages-and-content-basics"
)

index = VectorStoreIndex.from_documents(documents)

tools = [
    Tool(
        name="Website Index",
        func=lambda q: index.query(q),
        description=f"Useful when you want answer questions about the text on websites.",
    ),
]
llm = OpenAI(temperature=0)
memory = ConversationBufferMemory(memory_key="chat_history")
agent_chain = initialize_agent(
    tools, llm, agent="zero-shot-react-description", memory=memory
)

output = agent_chain.run(input="What is pages?")
```
