import pytest
from llama_index.core.evaluation.correctness import CorrectnessEvaluator
from llama_index.core.llms.mock import MockLLM


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", [None, "", "   "])
async def test_correctness_evaluator_requires_reference(reference):
    evaluator = CorrectnessEvaluator(llm=MockLLM())

    with pytest.raises(ValueError, match="reference must be provided"):
        await evaluator.aevaluate(
            query="What is the capital of France?",
            response="Paris",
            reference=reference,
        )


@pytest.mark.asyncio
async def test_correctness_evaluator_with_reference():
    evaluator = CorrectnessEvaluator(llm=MockLLM())

    result = await evaluator.aevaluate(
        query="What is the capital of France?",
        response="Paris",
        reference="Paris",
    )

    assert result.query == "What is the capital of France?"
    assert result.response == "Paris"
