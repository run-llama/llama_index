import logging
import re
from typing import Any, Callable, List

from llama_index.core.node_parser.interface import TextSplitter
from llama_index.core.utils import globals_helper

logger = logging.getLogger(__name__)


def truncate_text(text: str, text_splitter: TextSplitter) -> str:
    """
    Truncate text to fit within the chunk size.

    Args:
        text (str): The text to truncate.
        text_splitter (TextSplitter): The splitter to use for chunking.

    Returns:
        str: The first chunk of the split text that fits within the chunk size.

    """
    chunks = text_splitter.split_text(text)
    return chunks[0]


def split_text_keep_separator(text: str, separator: str) -> List[str]:
    """
    Split text with separator and keep the separator at the end of each split.

    Args:
        text (str): The text to split.
        separator (str): The separator to split on.

    Returns:
        List[str]: List of text segments with separators preserved at the end of each split.

    """
    parts = text.split(separator)
    result = [separator + s if i > 0 else s for i, s in enumerate(parts)]
    return [s for s in result if s]


def split_by_sep(sep: str, keep_sep: bool = True) -> Callable[[str], List[str]]:
    """
    Create a function that splits text by a separator.

    Args:
        sep (str): The separator to split on.
        keep_sep (bool, optional): Whether to keep the separator in the output. Defaults to True.

    Returns:
        Callable[[str], List[str]]: A function that takes a string and returns a list of split strings.

    """
    if keep_sep:
        return lambda text: split_text_keep_separator(text, sep)
    else:
        return lambda text: text.split(sep)


def split_by_char() -> Callable[[str], List[str]]:
    """
    Create a function that splits text into individual characters.

    Returns:
        Callable[[str], List[str]]: A function that takes a string and returns a list of individual characters.

    """
    return lambda text: list(text)


# CJK sentence terminators. Punkt cannot split on these even when they are
# added to ``sent_end_chars``: it also requires whitespace after the
# terminator, and CJK text does not put spaces between sentences. They are
# therefore handled by post-processing each punkt sentence below.
# Ellipsis (……/…) is deliberately not a terminator: it ends a sentence
# only about half the time, so splitting on it would break as much as fix.
# Half-width terminators (!?.) only count when a CJK character follows,
# so English text like "e.g." or "3.14" is never split by this.
_CJK_SENTENCE_END = re.compile(
    r"(?:[。！？｡．]+|[!?.]+(?=[」』）】》”’]*[\u3040-\u30ff\u4e00-\u9fff]))[」』）】》”’]*"
)


def _split_cjk_sentences(sentence: str) -> List[str]:
    """
    Split a punkt sentence further on CJK sentence terminators.

    The terminator (plus any closing quotes/brackets and trailing whitespace)
    stays with the sentence it ends, mirroring how punkt sentences keep
    their trailing whitespace. Text without CJK terminators is returned
    unchanged. Empty input returns ``[""]``.
    """
    parts = []
    start = 0
    for match in _CJK_SENTENCE_END.finditer(sentence):
        end = match.end()
        while end < len(sentence) and sentence[end].isspace():
            end += 1
        if end < len(sentence):
            parts.append(sentence[start:end])
            start = end
    if start < len(sentence):
        parts.append(sentence[start:])
    return parts or [sentence]


def split_by_sentence_tokenizer_internal(text: str, tokenizer: Any) -> List[str]:
    """
    Get the spans and then return the sentences.

    Using the start index of each span
    Instead of using end, use the start of the next span if available
    """
    spans = list(tokenizer.span_tokenize(text))
    sentences = []
    for i, span in enumerate(spans):
        start = span[0]
        if i < len(spans) - 1:
            end = spans[i + 1][0]
        else:
            end = len(text)
        sentences.extend(_split_cjk_sentences(text[start:end]))
    return sentences


def split_by_sentence_tokenizer() -> Callable[[str], List[str]]:
    return lambda text: split_by_sentence_tokenizer_internal(
        text, globals_helper.punkt_tokenizer
    )


def split_by_regex(regex: str) -> Callable[[str], List[str]]:
    """
    Create a function that splits text using a regular expression pattern.

    Args:
        regex (str): The regular expression pattern to use for splitting.

    Returns:
        Callable[[str], List[str]]: A function that takes a string and returns a list of matches based on the regex pattern.

    """
    import re

    return lambda text: re.findall(regex, text)


def split_by_phrase_regex() -> Callable[[str], List[str]]:
    """
    Split text by phrase regex.

    This regular expression will split the sentences into phrases,
    where each phrase is a sequence of one or more non-comma,
    non-period, and non-semicolon characters, followed by an optional comma,
    period, or semicolon. The regular expression will also capture the
    delimiters themselves as separate items in the list of phrases.
    """
    regex = "[^,.;。]+[,.;。]?"
    return split_by_regex(regex)
