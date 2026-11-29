from typing import Dict, List, Optional
import re

from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.base.llms.types import ContentBlock, TextBlock
from llama_index.core.utils import resolve_binary


# "{{" and "}}" escapes, or a "{key}" placeholder (key captured in group 1).
_TOKEN_PATTERN = re.compile(r"\{\{|\}\}|\{([^{}]+)\}")


class SafeFormatter:
    """Safe string formatter that does not raise KeyError if key is missing."""

    def __init__(self, format_dict: Optional[Dict[str, str]] = None):
        self.format_dict = format_dict or {}

    def format(self, format_string: str) -> str:
        # Single left-to-right pass so substituted values are never re-scanned.
        # "{{" / "}}" are `str.format` escapes and collapse to "{" / "}".
        # A "}}" only collapses when a "{{" is open: unescaped nested JSON such as
        # '{"a": {"b": {"c": 1}}}' must keep its closing braces.
        open_escapes = 0

        def replace(match: re.Match) -> str:
            nonlocal open_escapes
            token = match.group(0)
            if token == "{{":
                open_escapes += 1
                return "{"
            if token == "}}":
                if open_escapes:
                    open_escapes -= 1
                    return "}"
                return token
            return self._replace_match(match)

        return _TOKEN_PATTERN.sub(replace, format_string)

    def parse(self, format_string: str) -> List[str]:
        # Tokenize like `format` so escaped "{{x}}" is not reported as a variable.
        variable = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*")
        return [
            match.group(1)
            for match in _TOKEN_PATTERN.finditer(format_string)
            if match.group(1) is not None and variable.fullmatch(match.group(1))
        ]

    def _replace_match(self, match: re.Match) -> str:
        key = match.group(1)
        value = self.format_dict.get(key, match.group(0))
        if isinstance(value, bytes):
            return resolve_binary(value, as_base64=True).read().decode("utf-8")

        return str(value)


def format_string(string_to_format: str, **kwargs: str) -> str:
    """Format a string with kwargs."""
    formatter = SafeFormatter(format_dict=kwargs)
    return formatter.format(string_to_format)


def format_content_blocks(
    content_blocks: List[ContentBlock], **kwargs: str
) -> List[ContentBlock]:
    """Format content blocks with kwargs."""
    formatter = SafeFormatter(format_dict=kwargs)
    formatted_blocks: List[ContentBlock] = []
    for block in content_blocks:
        if isinstance(block, TextBlock):
            formatted_blocks.append(TextBlock(text=formatter.format(block.text)))
        else:
            formatted_blocks.append(block)

    return formatted_blocks


def get_template_vars(template_str: str) -> List[str]:
    """Get template variables from a template string."""
    variables = []
    formatter = SafeFormatter()

    for variable_name in formatter.parse(template_str):
        if variable_name:
            variables.append(variable_name)

    return variables


def is_chat_model(llm: BaseLLM) -> bool:
    return llm.metadata.is_chat_model
