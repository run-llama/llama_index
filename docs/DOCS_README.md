# Contributing to the documentation

Edit the [framework pages](src/content/docs/framework/) for guides and tutorials, or the [example notebooks](examples/) for runnable examples. The [MkDocs configuration](api_reference/mkdocs.yml) controls the API reference.

When changes under `docs/` land on `main`, the [sync workflow](../.github/workflows/sync-docs.yml) copies framework pages, converts notebooks to Markdown, and builds the API reference for the [LlamaIndex Developer Hub](https://developers.llamaindex.ai/python/framework/).

## Check a framework page locally

From the repository root, use Bash and `rsync` to run the [sync script](../scripts/sync-docs-to-developer-hub.sh) against an empty temporary directory. To check a different guide, set `page` to its path under `docs/src/content/docs/framework/`.

```bash
docs_dest=$(mktemp -d)
page=getting_started/async_python.md
bash scripts/sync-docs-to-developer-hub.sh "$docs_dest" --skip-api-docs --skip-examples
cmp "docs/src/content/docs/framework/$page" "$docs_dest/src/content/docs/python/framework/$page"
```

`cmp` exits successfully without output when the copied page matches the source. You can inspect the synced files in `$docs_dest` and remove that temporary directory when you are done.
