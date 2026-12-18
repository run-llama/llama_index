"""Tests for the CodeInterpreterToolSpec approval gate.

Covers run-llama/llama_index #24353: the spec ran arbitrary code via a
bare host subprocess.run with no approval hook, while its docstring
claimed the code was "executed in isolation".

NOTE: the test path is proposed; adjust it to the integration's test
layout at PR time. The allow-path tests execute only `print("EXECUTED")`
via the interpreter itself, which is the behavior under test.
"""

from llama_index.tools.code_interpreter.base import CodeInterpreterToolSpec


def test_no_callback_no_opt_in_refuses_without_executing():
    spec = CodeInterpreterToolSpec()
    result = spec.code_interpreter('print("EXECUTED")')
    assert "refused" in result
    assert "EXECUTED" not in result


def test_callback_deny_refuses_without_executing():
    seen = []

    def deny(code: str) -> bool:
        seen.append(code)
        return False

    spec = CodeInterpreterToolSpec(approval_callback=deny)
    result = spec.code_interpreter('print("EXECUTED")')
    assert "refused" in result
    assert "EXECUTED" not in result
    assert seen == ['print("EXECUTED")']


def test_callback_allow_runs():
    spec = CodeInterpreterToolSpec(approval_callback=lambda code: True)
    result = spec.code_interpreter('print("EXECUTED")')
    assert "EXECUTED" in result


def test_opt_in_runs_without_callback():
    spec = CodeInterpreterToolSpec(allow_code_execution=True)
    result = spec.code_interpreter('print("EXECUTED")')
    assert "EXECUTED" in result


def test_callback_is_asked_for_each_call():
    asked = []

    def approve(code: str) -> bool:
        asked.append(code)
        return True

    spec = CodeInterpreterToolSpec(approval_callback=approve)
    spec.code_interpreter('print("ONE")')
    spec.code_interpreter('print("TWO")')
    assert asked == ['print("ONE")', 'print("TWO")']


def test_docstring_no_longer_claims_isolation():
    doc = CodeInterpreterToolSpec.code_interpreter.__doc__ or ""
    assert "is executed in isolation" not in doc
    assert "NOT sandboxed" in doc
