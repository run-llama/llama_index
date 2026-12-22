"""Tests for SimilarityPostprocessor, in particular NaN-score handling."""

import math
from typing import List, Optional

import pytest

from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore, TextNode


def _kept_texts(cutoff: float, scores: List[Optional[float]]) -> List[str]:
    nodes = [
        NodeWithScore(node=TextNode(text=f"node-{i}"), score=score)
        for i, score in enumerate(scores)
    ]
    out = SimilarityPostprocessor(similarity_cutoff=cutoff).postprocess_nodes(nodes)
    return [n.node.text for n in out]


@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [
        # score 0.9 passes, NaN and None are dropped
        (0.5, ["node-0"]),
        # nothing passes a cutoff above every real score; in particular
        # the NaN-scored node must not be the sole survivor
        (1.5, []),
        (float("inf"), []),
        # a NaN cutoff fails closed rather than keeping everything
        (float("nan"), []),
        # -inf keeps every finite score but still drops NaN/None
        (float("-inf"), ["node-0"]),
    ],
)
def test_nan_and_none_scores_are_filtered(cutoff: float, expected: List[str]) -> None:
    assert _kept_texts(cutoff, [0.9, float("nan"), None]) == expected


def test_score_equal_to_cutoff_is_kept() -> None:
    assert _kept_texts(0.5, [0.5]) == ["node-0"]


def test_score_below_cutoff_is_dropped() -> None:
    assert _kept_texts(0.5, [0.4]) == []


def test_nan_score_never_survives() -> None:
    for cutoff in (-1.0, 0.0, 0.5, 1.5):
        out = SimilarityPostprocessor(similarity_cutoff=cutoff).postprocess_nodes(
            [NodeWithScore(node=TextNode(text="nan-node"), score=math.nan)]
        )
        assert out == []
