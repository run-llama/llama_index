"""The integration must stay importable on cores without batch support.

``OpenAIBatchProcessor`` is the only export that needs
``llama_index.core.llms.batch``, which ships in newer ``llama-index-core``
releases than the ``>=0.14.5`` floor this package declares. Importing it eagerly
made ``import llama_index.llms.openai`` fail for users on an older but still
supported core, so the export is resolved lazily (PEP 562) and the batch module is
only imported when it is actually requested.
"""

import subprocess
import sys
import textwrap

import pytest


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )


def test_importing_the_package_does_not_import_the_batch_module() -> None:
    result = _run(
        """
        import sys

        import llama_index.llms.openai  # noqa: F401

        print("llama_index.llms.openai.batch" in sys.modules)
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_plain_exports_work_without_a_core_batch_module() -> None:
    result = _run(
        """
        import importlib.abc
        import sys

        # Load the real core first, then hide its batch module so the rest of the
        # process sees the surface an older, still supported core provides.
        import llama_index.core.llms  # noqa: F401

        sys.modules.pop("llama_index.core.llms.batch", None)

        class BlockBatch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "llama_index.core.llms.batch":
                    raise ImportError("simulated older llama-index-core")
                return None

        sys.meta_path.insert(0, BlockBatch())

        from llama_index.llms.openai import (  # noqa: F401
            AsyncOpenAI,
            OpenAI,
            OpenAIResponses,
            SyncOpenAI,
            Tokenizer,
        )

        try:
            from llama_index.llms.openai import OpenAIBatchProcessor  # noqa: F401
        except ImportError as exc:
            message = str(exc)
            assert "llama-index-core" in message, message
            assert "llama_index.core.llms.batch" in message, message
        else:
            raise AssertionError("batch export should not resolve without core support")

        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_star_import_works_without_a_core_batch_module() -> None:
    result = _run(
        """
        import importlib.abc
        import sys

        # Hide the batch module before the package is imported so __all__ is
        # built the way an older, still supported core would build it.
        import llama_index.core.llms  # noqa: F401

        sys.modules.pop("llama_index.core.llms.batch", None)

        class BlockBatch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "llama_index.core.llms.batch":
                    raise ImportError("simulated older llama-index-core")
                return None

        sys.meta_path.insert(0, BlockBatch())

        # ``import *`` follows __all__; the batch export must not be in it here.
        namespace = {}
        exec("from llama_index.llms.openai import *", namespace)
        assert "OpenAIBatchProcessor" not in namespace
        assert "OpenAI" in namespace

        import llama_index.llms.openai as pkg

        assert "OpenAIBatchProcessor" not in pkg.__all__

        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_batch_export_resolves_when_core_supports_it() -> None:
    pytest.importorskip("llama_index.core.llms.batch")
    import llama_index.llms.openai as pkg
    from llama_index.llms.openai import OpenAIBatchProcessor

    assert OpenAIBatchProcessor.__name__ == "OpenAIBatchProcessor"
    assert "OpenAIBatchProcessor" in pkg.__all__
