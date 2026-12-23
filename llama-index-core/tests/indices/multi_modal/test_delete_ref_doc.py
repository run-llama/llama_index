from llama_index.core.embeddings import MockMultiModalEmbedding
from llama_index.core.indices.multi_modal import MultiModalVectorStoreIndex
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode


def test_delete_ref_doc_with_store_nodes_override() -> None:
    embed_model = MockMultiModalEmbedding(embed_dim=4)
    node = TextNode(
        id_="node",
        text="hello world",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc")},
    )
    index = MultiModalVectorStoreIndex(
        [node],
        embed_model=embed_model,
        image_embed_model=embed_model,
        store_nodes_override=True,
    )

    index.delete_ref_doc("doc", delete_from_docstore=True)

    assert "node" not in index.index_struct.nodes_dict
    assert not index.docstore.document_exists("node")
