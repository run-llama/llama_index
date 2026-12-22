"""Test embedding utility functions."""

import numpy as np
from llama_index.core.indices.query.embedding_utils import (
    get_top_k_embeddings,
    get_top_k_mmr_embeddings,
)


def test_get_top_k_mmr_embeddings() -> None:
    """Test Maximum Marginal Relevance."""
    # Results score should follow from the mmr algorithm
    query_embedding = [5.0, 0.0, 0.0]
    embeddings = [[4.0, 3.0, 0.0], [3.0, 4.0, 0.0], [-4.0, 3.0, 0.0]]
    result_similarities, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, mmr_threshold=0.8
    )

    assert np.isclose(0.8 * 4 / 5, result_similarities[0], atol=0.00001)
    assert np.isclose(
        0.8 * 3 / 5 - (1 - 0.8) * (3 * 4 / 25 + 3 * 4 / 25),
        result_similarities[1],
        atol=0.00001,
    )
    assert np.isclose(
        0.8 * -4 / 5 - (1 - 0.8) * (3 * -4 / 25 + 4 * 3 / 25),
        result_similarities[2],
        atol=0.00001,
    )
    assert result_ids == [0, 1, 2]

    # Tests that if the first embedding vector is close to the second,
    # it will return the third
    query_embedding = [1.0, 0.0, 1.0]
    embeddings = [[1.0, 0.0, 0.9], [1.0, 0.0, 0.8], [0.7, 0.0, 1.0]]

    _, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, mmr_threshold=0.5
    )
    assert result_ids == [0, 2, 1]

    # Tests that embedding ids map properly to results
    _, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, embedding_ids=["A", "B", "C"], mmr_threshold=0.5
    )
    assert result_ids == ["A", "C", "B"]
    # Test that it will go back to the original order under a high threshold
    _, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, mmr_threshold=1
    )
    assert result_ids == [0, 1, 2]

    # Test similarity_top_k works
    _, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, mmr_threshold=1, similarity_top_k=2
    )
    assert result_ids == [0, 1]

    # Test the results for get_top_k_embeddings and get_top_k_mmr_embeddings are the
    # same for threshold = 1
    query_embedding = [10, 23, 90, 78]
    embeddings = [[1, 23, 89, 68], [1, 74, 144, 23], [0.23, 0.0, 1.0, 9]]
    result_similarities_no_mmr, result_ids_no_mmr = get_top_k_embeddings(
        query_embedding, embeddings
    )
    result_similarities, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, mmr_threshold=1
    )

    for result_no_mmr, result_with_mmr in zip(
        result_similarities_no_mmr, result_similarities
    ):
        assert np.isclose(result_no_mmr, result_with_mmr, atol=0.00001)


def test_get_top_k_mmr_embeddings_threshold_zero() -> None:
    """
    An explicit mmr_threshold of 0 must request maximum diversity.

    The docstring promises that "a mmr_threshold of 0 will strongly avoid
    similarity to previous results". Because 0 is falsy, ``mmr_threshold or 0.5``
    silently discarded the value and fell back to 0.5, so the parameter was
    ignored whenever a caller explicitly asked for full diversity.
    """
    query_embedding = [1.0, 0.0]
    # index 0: relevant to the query
    # index 1: a near-duplicate of index 0 (redundant)
    # index 2: orthogonal to the query (maximally diverse)
    embeddings = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]

    # With full diversity (threshold=0) the second pick must be the orthogonal
    # node, not the duplicate of the first pick.
    _, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, similarity_top_k=2, mmr_threshold=0.0
    )
    assert result_ids == [0, 2]

    # A threshold of 0 must behave differently from the 0.5 default, which keeps
    # the redundant high-similarity node.
    _, default_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, similarity_top_k=2, mmr_threshold=0.5
    )
    assert default_ids == [0, 1]
    assert result_ids != default_ids

    # Leaving mmr_threshold unset still applies the 0.5 default.
    _, unset_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, similarity_top_k=2
    )
    assert unset_ids == [0, 1]


def test_get_top_k_mmr_embeddings_penalizes_all_selected_results() -> None:
    """The redundancy term uses every selected result, not only the latest one."""
    query_embedding = [2.0, 1.0, 1.0]
    embeddings = [
        [-2.0, 1.0, 2.0],
        [1.0, -2.0, 0.0],
        [-1.0, 2.0, 2.0],
        [-2.0, 0.0, 2.0],
    ]

    _, result_ids = get_top_k_mmr_embeddings(
        query_embedding, embeddings, similarity_top_k=3, mmr_threshold=0.5
    )

    # 2 and 1 are selected first. Candidate 0 is a near-duplicate of 2
    # (cosine 8/9) but not of 1, so penalizing only the latest selection (1)
    # wrongly prefers 0 over 3.
    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    selected = [2, 1]
    scores = {
        i: 0.5 * cos(query_embedding, embeddings[i])
        - 0.5 * max(cos(embeddings[i], embeddings[s]) for s in selected)
        for i in (0, 3)
    }
    assert scores[3] > scores[0]
    assert result_ids == [2, 1, 3]


def _reference_mmr(query_embedding, embeddings, top_k, threshold):
    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    relevance = [cos(query_embedding, e) for e in embeddings]
    selected = [int(np.argmax(relevance))]
    while len(selected) < top_k:
        candidates = [i for i in range(len(embeddings)) if i not in selected]
        selected.append(
            max(
                candidates,
                key=lambda i: threshold * relevance[i]
                - (1 - threshold)
                * max(cos(embeddings[i], embeddings[s]) for s in selected),
            )
        )
    return selected


def test_get_top_k_mmr_embeddings_matches_reference() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        query_embedding = rng.normal(size=6).tolist()
        embeddings = rng.normal(size=(12, 6)).tolist()
        for threshold in (0.2, 0.5, 0.8):
            _, result_ids = get_top_k_mmr_embeddings(
                query_embedding,
                embeddings,
                similarity_top_k=5,
                mmr_threshold=threshold,
            )
            assert result_ids == _reference_mmr(
                query_embedding, embeddings, 5, threshold
            )
