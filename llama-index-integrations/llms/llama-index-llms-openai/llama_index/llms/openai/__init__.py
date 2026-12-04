import importlib.util
from typing import TYPE_CHECKING, Any

from llama_index.llms.openai.base import AsyncOpenAI, OpenAI, SyncOpenAI, Tokenizer
from llama_index.llms.openai.responses import OpenAIResponses

if TYPE_CHECKING:  # pragma: no cover - for static type checkers only
    from llama_index.llms.openai.batch import OpenAIBatchProcessor

__all__ = [
    "OpenAI",
    "OpenAIResponses",
    "Tokenizer",
    "SyncOpenAI",
    "AsyncOpenAI",
]

# ``OpenAIBatchProcessor`` is the only export that needs
# ``llama_index.core.llms.batch``, which only ships in newer ``llama-index-core``
# releases than the ``>=0.14.5`` floor this package supports. Importing it at
# module level made ``import llama_index.llms.openai`` fail for everyone on an
# older core, so it is resolved on first access instead (PEP 562), and it only
# joins ``__all__`` when the installed core actually provides the batch API, so
# ``from llama_index.llms.openai import *`` works on either core.
try:
    _batch_available = (
        importlib.util.find_spec("llama_index.core.llms.batch") is not None
    )
except ImportError:
    _batch_available = False
if _batch_available:
    __all__.append("OpenAIBatchProcessor")
del _batch_available


def __getattr__(name: str) -> Any:
    """Resolve the Batch API export on first access.

    Only ``OpenAIBatchProcessor`` is optional; every other name in ``__all__`` is
    imported eagerly, so the package stays importable on every core version its
    dependency range allows. Requesting the optional export on an older core
    surfaces the ``ImportError`` raised by :mod:`llama_index.llms.openai.batch`,
    which explains how to upgrade.
    """
    if name == "OpenAIBatchProcessor":
        from llama_index.llms.openai.batch import OpenAIBatchProcessor

        # Cache so later lookups reuse the imported class.
        globals()[name] = OpenAIBatchProcessor
        return OpenAIBatchProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
