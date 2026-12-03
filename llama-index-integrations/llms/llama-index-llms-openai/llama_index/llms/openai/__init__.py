from typing import TYPE_CHECKING, Any

from llama_index.llms.openai.base import AsyncOpenAI, OpenAI, SyncOpenAI, Tokenizer
from llama_index.llms.openai.responses import OpenAIResponses

if TYPE_CHECKING:  # pragma: no cover - for static type checkers only
    from llama_index.llms.openai.batch import OpenAIBatchProcessor

__all__ = [
    "OpenAI",
    "OpenAIBatchProcessor",
    "OpenAIResponses",
    "Tokenizer",
    "SyncOpenAI",
    "AsyncOpenAI",
]

# ``OpenAIBatchProcessor`` is the only export that needs
# ``llama_index.core.llms.batch``, which only ships in newer ``llama-index-core``
# releases than the ``>=0.14.5`` floor this package supports. Importing it at
# module level made ``import llama_index.llms.openai`` fail for everyone on an
# older core, so it is resolved on first access instead (PEP 562).
def __getattr__(name: str) -> Any:
    """Resolve the Batch API export on first access.

    Only ``OpenAIBatchProcessor`` is optional; every other name in ``__all__`` is
    imported eagerly, so the package stays importable on every core version its
    dependency range allows. Requesting the optional export on an older core
    surfaces the ``ImportError`` raised by :mod:`llama_index.llms.openai.batch`,
    which explains how to upgrade. For the same reason ``from
    llama_index.llms.openai import *`` raises on such a core: import the batch
    processor explicitly when you need it.
    """
    if name == "OpenAIBatchProcessor":
        from llama_index.llms.openai.batch import OpenAIBatchProcessor

        # Cache so later lookups reuse the imported class.
        globals()[name] = OpenAIBatchProcessor
        return OpenAIBatchProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
