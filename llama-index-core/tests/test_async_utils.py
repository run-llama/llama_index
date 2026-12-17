import asyncio
import contextvars
import pytest
from llama_index.core.async_utils import batch_gather, asyncio_run, run_jobs


def test_batch_gather_indivisible_task_list() -> None:
    """
    Test that batch_gather works with an task list of a
    length that is not cleanly divisible by the batch size.
    """

    async def async_method(n: int) -> int:
        return n

    coroutines = [async_method(n) for n in range(5)]
    results = asyncio.run(batch_gather(coroutines, batch_size=2))
    assert results == list(range(len(coroutines)))


@pytest.mark.asyncio
async def test_asyncio_run_copies_contextvars_when_loop_running() -> None:
    """
    Validate that context vars are copied when loop.is_running() is True.
    """
    test_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "test_var", default=""
    )
    token = test_var.set("sentinel_value")
    try:

        async def read_context() -> str:
            return test_var.get()

        # Calling from inside a running loop triggers the loop.is_running() path
        result = asyncio_run(read_context())
        assert result == "sentinel_value"
    finally:
        test_var.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [0, -1])
@pytest.mark.parametrize("show_progress", [False, True])
@pytest.mark.parametrize("empty", [False, True])
async def test_run_jobs_rejects_nonpositive_workers(
    workers: int, show_progress: bool, empty: bool
) -> None:
    async def job() -> int:
        return 1

    jobs = [] if empty else [job()]
    try:
        with pytest.raises(
            ValueError, match=f"workers must be greater than 0, got {workers}"
        ):
            await asyncio.wait_for(
                run_jobs(jobs, workers=workers, show_progress=show_progress),
                timeout=1,
            )
    finally:
        for coroutine in jobs:
            coroutine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("show_progress", [False, True])
async def test_run_jobs_positive_workers(workers: int, show_progress: bool) -> None:
    async def job(value: int) -> int:
        await asyncio.sleep(0)
        return value

    results = await asyncio.wait_for(
        run_jobs(
            [job(value) for value in range(3)],
            workers=workers,
            show_progress=show_progress,
        ),
        timeout=1,
    )
    assert results == [0, 1, 2]
    assert await run_jobs([], workers=workers, show_progress=show_progress) == []
