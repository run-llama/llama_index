from typing import Any, Callable, Dict, List

from llama_index.core.postprocessor.pii import NERPIINodePostprocessor


def _make_ner(entities: List[Dict[str, Any]]) -> Callable[[str], List[Dict[str, Any]]]:
    def _ner(_text: str) -> List[Dict[str, Any]]:
        return entities

    return _ner


def test_mask_pii_replaces_exact_spans_without_corrupting_substrings() -> None:
    processor = NERPIINodePostprocessor()
    text = "Al met Alice in Alabama. Email Al."
    ner = _make_ner(
        [
            {"entity_group": "PER", "word": "Al", "start": 0, "end": 2},
            {"entity_group": "PER", "word": "Alice", "start": 7, "end": 12},
            {"entity_group": "PER", "word": "Al", "start": 31, "end": 33},
        ]
    )

    masked, mapping = processor.mask_pii(ner, text)

    assert masked == "[PER_0] met [PER_7] in Alabama. Email [PER_31]."
    assert mapping == {
        "[PER_0]": "Al",
        "[PER_7]": "Alice",
        "[PER_31]": "Al",
    }


def test_mask_pii_handles_out_of_order_and_overlapping_spans() -> None:
    processor = NERPIINodePostprocessor()
    text = "Contact Jane Doe at jane@example.com."
    ner = _make_ner(
        [
            {
                "entity_group": "EMAIL",
                "word": "jane@example.com",
                "start": 20,
                "end": 36,
            },
            {"entity_group": "PER", "word": "Jane", "start": 8, "end": 12},
            {"entity_group": "PER", "word": "Jane Doe", "start": 8, "end": 16},
            {"entity_group": "PER", "word": "Doe", "start": 13, "end": 16},
        ]
    )

    masked, mapping = processor.mask_pii(ner, text)

    assert masked == "Contact [PER_8] at [EMAIL_20]."
    assert mapping == {
        "[PER_8]": "Jane Doe",
        "[EMAIL_20]": "jane@example.com",
    }


def test_mask_pii_preserves_surrounding_whitespace() -> None:
    processor = NERPIINodePostprocessor()
    text = "  Hello Al  "
    ner = _make_ner([{"entity_group": "PER", "word": "Al", "start": 8, "end": 10}])

    masked, mapping = processor.mask_pii(ner, text)

    assert masked == "  Hello [PER_8]  "
    assert mapping == {"[PER_8]": "Al"}


def test_mask_pii_ignores_out_of_bounds_or_invalid_offsets() -> None:
    processor = NERPIINodePostprocessor()
    text = "Hello Bob"
    ner = _make_ner(
        [
            {"entity_group": "PER", "word": "Bob", "start": -1, "end": 3},
            {"entity_group": "PER", "word": "Bob", "start": 6, "end": 99},
            {"entity_group": "PER", "word": "Bob", "start": 7, "end": 7},
            {"entity_group": "PER", "word": "Bob", "start": True, "end": 9},
            {"entity_group": "PER", "word": "Bob", "start": 6, "end": 9},
        ]
    )

    masked, mapping = processor.mask_pii(ner, text)

    assert masked == "Hello [PER_6]"
    assert mapping == {"[PER_6]": "Bob"}


def test_mask_pii_merges_same_entity_partial_overlap() -> None:
    processor = NERPIINodePostprocessor()
    text = "Call Alice Smith now"
    entities = [
        {"entity_group": "PER", "word": "Alice", "start": 5, "end": 10},
        {"entity_group": "PER", "word": "e Smith", "start": 9, "end": 16},
    ]

    masked, mapping = processor.mask_pii(_make_ner(entities), text)

    assert masked == "Call [PER_5] now"
    assert mapping == {"[PER_5]": "Alice Smith"}
    # Input entry dicts should not be mutated.
    assert entities[0]["end"] == 10


def test_mask_pii_clips_different_entity_partial_overlap() -> None:
    processor = NERPIINodePostprocessor()
    text = "Call Alice Smith now"
    entities = [
        {"entity_group": "PER", "word": "Alice", "start": 5, "end": 10},
        {"entity_group": "ORG", "word": "e Smith", "start": 9, "end": 16},
    ]

    masked, mapping = processor.mask_pii(_make_ner(entities), text)

    assert masked == "Call [PER_5][ORG_10] now"
    assert mapping == {"[PER_5]": "Alice", "[ORG_10]": " Smith"}
    assert entities[1]["start"] == 9


def test_mask_pii_breaks_identical_span_ties_deterministically() -> None:
    processor = NERPIINodePostprocessor()
    text = "Reach Alex"
    first = [
        {"entity_group": "PER", "word": "Alex", "start": 6, "end": 10},
        {"entity_group": "EMAIL", "word": "Alex", "start": 6, "end": 10},
    ]
    second = list(reversed(first))

    assert processor.mask_pii(_make_ner(first), text) == (
        "Reach [EMAIL_6]",
        {"[EMAIL_6]": "Alex"},
    )
    assert processor.mask_pii(_make_ner(second), text) == (
        "Reach [EMAIL_6]",
        {"[EMAIL_6]": "Alex"},
    )
