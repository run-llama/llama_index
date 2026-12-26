from unittest.mock import Mock, call

import pytest

from llama_index.core.base.response.schema import Response
from llama_index.core.callbacks import CallbackManager
from llama_index.core.query_engine.multistep_query_engine import (
    MultiStepQueryEngine,
    default_stop_fn,
)
from llama_index.core.schema import QueryBundle


@pytest.mark.parametrize(
    "signal", ["None", "  nOnE\n", "None.", "'None'", '"None"', "New question: None"]
)
def test_default_stop_accepts_none_signal(signal: str) -> None:
    assert default_stop_fn({"query_bundle": QueryBundle(signal)})


def test_multistep_queries_containing_none_are_answered() -> None:
    questions = [
        QueryBundle("Why does dict.get return None?"),
        QueryBundle("Which values are nonempty?"),
    ]
    transform = Mock(side_effect=[*questions, QueryBundle("None")])
    backend = Mock(callback_manager=CallbackManager([]))
    backend.query.return_value = Response("answer")
    synthesizer = Mock()
    synthesizer.synthesize.return_value = Response("summary")
    engine = MultiStepQueryEngine(
        query_engine=backend,
        query_transform=transform,
        response_synthesizer=synthesizer,
    )

    engine.query("Explain the lookup results.")

    assert backend.query.call_args_list == [call(question) for question in questions]
