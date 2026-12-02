import re
from textwrap import dedent

from llama_index.vector_stores.postgres import PGVectorStore


def test_class_docstring_example_runs() -> None:
    """The published example must run; building the store does not connect."""
    match = re.search(r"```python\n(.*?)```", PGVectorStore.__doc__, re.S)
    assert match is not None
    namespace: dict = {}

    exec(dedent(match.group(1)), namespace)

    store = namespace["vector_store"]
    assert isinstance(store, PGVectorStore)
    assert store.table_name == "paul_graham_essay"
    assert store.embed_dim == 1536
    assert store.use_halfvec is True
