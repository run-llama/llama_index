import builtins
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from llama_index.core.evaluation.benchmarks import hotpotqa


class _Response:
    def iter_content(self, chunk_size: int) -> list[bytes]:
        return [b'{"answer": ', b'"ok"}']


def test_download_datasets_closes_download_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened_files: list[Any] = []
    real_open = builtins.open

    def tracking_open(*args: Any, **kwargs: Any) -> Any:
        file_obj = real_open(*args, **kwargs)
        opened_files.append(file_obj)
        return file_obj

    monkeypatch.setattr(hotpotqa, "get_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(hotpotqa.requests, "get", lambda *_, **__: _Response())
    monkeypatch.setattr(builtins, "open", tracking_open)

    paths = hotpotqa.HotpotQAEvaluator()._download_datasets()

    assert Path(paths["hotpot_dev_distractor"]).read_text() == '{"answer": "ok"}'
    assert opened_files
    assert all(file_obj.closed for file_obj in opened_files)


@pytest.fixture
def dataset_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "dev_distractor.json"
    monkeypatch.setattr(
        hotpotqa.HotpotQAEvaluator,
        "_download_datasets",
        lambda self: {"hotpot_dev_distractor": str(path)},
    )
    return path


@pytest.mark.parametrize(
    ("size", "queries", "fraction"),
    [
        (0, 1, None),
        (2, 0, None),
        (2, -1, None),
        (2, 1, 0.0),
        (2, 1, -0.5),
        (2, 1, 1.5),
        (2, 1, 0.1),
    ],
)
def test_run_rejects_invalid_samples(
    dataset_path: Path, size: int, queries: int, fraction: float | None
) -> None:
    dataset_path.write_text(
        json.dumps([{"question": str(i), "answer": "Here"} for i in range(size)])
    )
    engine = Mock(spec=hotpotqa.RetrieverQueryEngine)

    with pytest.raises(ValueError, match="queries_fraction|at least one query"):
        hotpotqa.HotpotQAEvaluator().run(
            engine, queries=queries, queries_fraction=fraction
        )
    engine.with_retriever.assert_not_called()


@pytest.mark.parametrize(
    ("queries", "fraction", "expected"),
    [(1, None, 1), (1, 0.5, 2), (1, 1.0, 4), (10, None, 4)],
)
def test_run_sample_size(
    dataset_path: Path, queries: int, fraction: float | None, expected: int
) -> None:
    dataset_path.write_text(
        json.dumps([{"question": str(i), "answer": "Here"} for i in range(4)])
    )
    engine = Mock(spec=hotpotqa.RetrieverQueryEngine)
    engine.with_retriever.return_value.query.return_value = "Here"

    hotpotqa.HotpotQAEvaluator().run(engine, queries=queries, queries_fraction=fraction)

    assert engine.with_retriever.return_value.query.call_count == expected


def test_run_closes_dataset_file_before_query_engine_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset_path = tmp_path / "dev_distractor.json"
    dataset_path.write_text(
        json.dumps([{"question": "Where?", "answer": "Here", "context": []}])
    )
    opened_files: list[Any] = []
    real_open = builtins.open

    def tracking_open(*args: Any, **kwargs: Any) -> Any:
        file_obj = real_open(*args, **kwargs)
        opened_files.append(file_obj)
        return file_obj

    class Evaluator(hotpotqa.HotpotQAEvaluator):
        def _download_datasets(self) -> dict[str, str]:
            return {"hotpot_dev_distractor": str(dataset_path)}

    monkeypatch.setattr(builtins, "open", tracking_open)

    with pytest.raises(AssertionError, match="query_engine must be"):
        Evaluator().run(query_engine=object())  # type: ignore[arg-type]

    assert opened_files
    assert all(file_obj.closed for file_obj in opened_files)
