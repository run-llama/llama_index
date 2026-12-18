"""
HuggingFaceEmbedding must not overwrite prompts saved with a Sentence Transformers model.

The models are tiny, randomly initialised BERTs written to tmp_path, so nothing is downloaded.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from sentence_transformers import SentenceTransformer

VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "query",
    "passage",
    ":",
    "hello",
    "world",
]


def _tiny_model(tmp_path: Path, prompts: Optional[Dict[str, str]]) -> str:
    torch = pytest.importorskip("torch")
    from transformers import BertConfig, BertModel, BertTokenizerFast

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "vocab.txt").write_text("\n".join(VOCAB) + "\n")
    BertTokenizerFast(vocab_file=str(hf_dir / "vocab.txt")).save_pretrained(hf_dir)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(hf_dir)

    # Loading a plain transformers checkpoint adds mean pooling.
    st_dir = tmp_path / "st"
    SentenceTransformer(str(hf_dir), device="cpu", prompts=prompts or {}).save(
        str(st_dir)
    )
    return str(st_dir)


def _encode(embed_model: HuggingFaceEmbedding, text: str) -> np.ndarray:
    return embed_model._model.encode(text, prompt="", normalize_embeddings=True)


def test_saved_query_prompt_is_kept(tmp_path: Path) -> None:
    path = _tiny_model(tmp_path, {"query": "query: ", "document": ""})
    embed_model = HuggingFaceEmbedding(model_name=path, device="cpu")

    assert embed_model._model.prompts["query"] == "query: "
    np.testing.assert_allclose(
        embed_model.get_query_embedding("hello world"),
        _encode(embed_model, "query: hello world"),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        embed_model.get_text_embedding("hello world"),
        _encode(embed_model, "hello world"),
        atol=1e-6,
    )


def test_saved_passage_prompt_is_used_for_text(tmp_path: Path) -> None:
    path = _tiny_model(tmp_path, {"query": "query: ", "passage": "passage: "})
    embed_model = HuggingFaceEmbedding(model_name=path, device="cpu")

    assert embed_model._model.prompts["text"] == "passage: "
    np.testing.assert_allclose(
        embed_model.get_text_embedding("hello world"),
        _encode(embed_model, "passage: hello world"),
        atol=1e-6,
    )


def test_explicit_instructions_override_saved_prompts(tmp_path: Path) -> None:
    path = _tiny_model(tmp_path, {"query": "query: ", "passage": "passage: "})
    embed_model = HuggingFaceEmbedding(
        model_name=path,
        device="cpu",
        query_instruction="hello: ",
        text_instruction="world: ",
    )

    assert embed_model._model.prompts["query"] == "hello: "
    assert embed_model._model.prompts["text"] == "world: "


def test_model_without_saved_prompts(tmp_path: Path) -> None:
    path = _tiny_model(tmp_path, None)
    embed_model = HuggingFaceEmbedding(model_name=path, device="cpu")

    assert embed_model._model.prompts["query"] == ""
    assert embed_model._model.prompts["text"] == ""
    np.testing.assert_allclose(
        embed_model.get_query_embedding("hello world"),
        _encode(embed_model, "hello world"),
        atol=1e-6,
    )
