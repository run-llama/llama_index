"""Code Interpreter tool spec."""

import subprocess
import sys
from collections.abc import Callable

from llama_index.core.tools.tool_spec.base import BaseToolSpec


class CodeInterpreterToolSpec(BaseToolSpec):
    """
    Code Interpreter tool spec.

    WARNING: This tool provides the Agent access to the `subprocess.run` command.
    Arbitrary code execution is possible on the machine running this tool.
    This tool is not recommended to be used in a production setting, and would require heavy sandboxing or virtual machines

    """

    spec_functions = ["code_interpreter"]

    def __init__(
        self,
        approval_callback: Callable[[str], bool] | None = None,
        allow_code_execution: bool = False,
    ) -> None:
        """Create a code-interpreter spec with an approval gate.

        Args:
            approval_callback: Optional callable asked to approve each code
                snippet before it runs; receives the code string and returns
                True to allow execution. When provided, it is the only gate:
                a snippet runs only if the callback returns True.
            allow_code_execution: Explicit opt-in to run code without an
                approval callback. Defaults to False: with no callback and
                no opt-in, code is refused and never executed.
        """
        super().__init__()
        self.approval_callback = approval_callback
        self.allow_code_execution = allow_code_execution

    def code_interpreter(self, code: str):
        """
        A function to execute python code, and return the stdout and stderr.

        You should import any libraries that you wish to use. You have access to any libraries the user has installed.

        The code passed to this function runs on the host machine via subprocess; it is NOT sandboxed or executed in isolation. It runs only after approval: either the configured approval_callback approves it, or allow_code_execution was explicitly set to True. It should be complete at the time it is passed to this function.

        You should interpret the output and errors returned from this function, and attempt to fix any problems.
        If you cannot fix the error, show the code to the user and ask for help

        It is not possible to return graphics or other complicated data from this function. If the user cannot see the output, save it to a file and tell the user.
        """
        if self.approval_callback is not None:
            if not self.approval_callback(code):
                return (
                    "Code execution refused: the approval callback did not "
                    "approve this code. The code was not executed."
                )
        elif not self.allow_code_execution:
            return (
                "Code execution refused: no approval callback is configured "
                "and allow_code_execution is False. Pass an approval_callback "
                "or set allow_code_execution=True to run code. "
                "The code was not executed."
            )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        return f"StdOut:\n{result.stdout}\nStdErr:\n{result.stderr}"
