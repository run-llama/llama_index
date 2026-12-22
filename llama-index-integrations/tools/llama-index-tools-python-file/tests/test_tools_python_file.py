from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.python_file import PythonFileToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in PythonFileToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


_SOURCE = '''
def sync_function(a, b):
    """Add numbers."""
    return a + b


async def async_function(url):
    """Fetch a url."""
    return url
'''


def _tool_spec(tmp_path) -> PythonFileToolSpec:
    path = tmp_path / "module.py"
    path.write_text(_SOURCE)
    return PythonFileToolSpec(str(path))


def test_async_functions_are_included(tmp_path):
    tool_spec = _tool_spec(tmp_path)

    assert "name: async_function" in tool_spec.function_definitions()
    assert "Fetch a url." in tool_spec.get_function("async_function")


def test_get_functions_with_unknown_name(tmp_path):
    tool_spec = _tool_spec(tmp_path)

    result = tool_spec.get_functions(["sync_function", "missing_function"])

    assert "name: sync_function" in result
    assert "Function 'missing_function' not found." in result
