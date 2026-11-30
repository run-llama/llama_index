import json
from unittest.mock import AsyncMock, Mock

import pytest

from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.milvus import MilvusVectorStore


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("field", ["doc_ids", "node_ids"])
@pytest.mark.parametrize(
    "identifier",
    [
        "ordinary",
        'chapter "intro"',
        "folder\\new",
        "line\nbreak",
        "中文",
        "it's a document",
    ],
)
async def test_query_preserves_id_literals(
    asynchronous: bool, field: str, identifier: str
) -> None:
    store = MilvusVectorStore.model_construct(search_config={})
    client = Mock()
    client.search = (
        AsyncMock(return_value=[[]]) if asynchronous else Mock(return_value=[[]])
    )
    if asynchronous:
        store._async_milvusclient = client
    else:
        store._milvusclient = client
    query = VectorStoreQuery(query_embedding=[1.0, 0.0], **{field: [identifier]})

    if asynchronous:
        await store.aquery(query)
    else:
        store.query(query)

    expression = client.search.call_args.kwargs["filter"]
    expected_field = store.doc_id_field if field == "doc_ids" else "id"
    prefix = f"{expected_field} in "
    assert expression.startswith(prefix)
    assert json.loads(expression[len(prefix) :]) == [identifier]
