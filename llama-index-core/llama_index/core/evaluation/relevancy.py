"""Relevancy evaluation."""

from __future__ import annotations

import asyncio
import logging
import re
import string
from typing import Any, Optional, Sequence, Union

from llama_index.core.evaluation.base import BaseEvaluator, EvaluationResult
from llama_index.core.indices import SummaryIndex
from llama_index.core.llms.llm import LLM
from llama_index.core.prompts import BasePromptTemplate, PromptTemplate
from llama_index.core.prompts.mixin import PromptDictType
from llama_index.core.schema import Document
from llama_index.core.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_EVAL_TEMPLATE = PromptTemplate(
    "Your task is to evaluate if the response for the query \
    is in line with the context information provided.\n"
    "You have two options to answer. Either YES/ NO.\n"
    "Answer - YES, if the response for the query \
    is in line with context information otherwise NO.\n"
    "Query and Response: \n {query_str}\n"
    "Context: \n {context_str}\n"
    "Answer: "
)

DEFAULT_REFINE_TEMPLATE = PromptTemplate(
    "We want to understand if the following query and response is"
    "in line with the context information: \n {query_str}\n"
    "We have provided an existing YES/NO answer: \n {existing_answer}\n"
    "We have the opportunity to refine the existing answer "
    "(only if needed) with some more context below.\n"
    "------------\n"
    "{context_msg}\n"
    "------------\n"
    "If the existing answer was already YES, still answer YES. "
    "If the information is present in the new context, answer YES. "
    "Otherwise answer NO.\n"
)

# Punctuation that may surround a verdict. "/" and "?" are excluded because they
# are meaningful to the ambiguity checks below ("YES/NO", "YES?").
_VERDICT_DECORATION = (
    string.punctuation.replace("/", "").replace("?", "") + " \t\r\n–—•“”‘’"
)

_VERDICT_LABEL_PATTERN = re.compile(
    r"^(?:(?:the\s+)?final\s+)?(?:the\s+)?(?:answer|verdict)\b\s*[*_`~]*\s*"
    r"(?:(?:is\s*)?[:\-–—]|is\b)\s*",
    re.IGNORECASE,
)
_VERDICT_PATTERN = re.compile(r"^(?P<verdict>yes|no)\b", re.IGNORECASE)
_ALTERNATIVE_VERDICT_PATTERN = re.compile(
    r"^(?:(?:/\s*|(?:or|versus|vs\.?)\s+)(?:yes|no)\b"
    r"|and\s+(?:yes|no)(?=\s*(?:[.,;:!]|$)))",
    re.IGNORECASE,
)


def _parse_verdict(raw_response_txt: str) -> Optional[bool]:
    """
    Parse the leading YES/NO verdict in a judge response.

    Returns True for YES, False for NO, and None when the response does not
    start with a recognizable verdict. Leading markdown, punctuation, and an
    optional "Answer:" or "Verdict:" label are allowed, as is an explanation
    after the verdict. An ambiguous answer such as "YES or NO" is not a verdict.
    """
    text = raw_response_txt.strip(_VERDICT_DECORATION)

    label_match = _VERDICT_LABEL_PATTERN.match(text)
    if label_match is not None:
        text = text[label_match.end() :].lstrip(_VERDICT_DECORATION)

    verdict_match = _VERDICT_PATTERN.match(text)
    if verdict_match is None:
        # A reasoning-first judge prompt may put the verdict on its last line.
        # Fall back to a clearly labelled Answer:/Verdict: line there, but do
        # not search arbitrary prose for a yes/no word.
        lines = [
            line.strip(_VERDICT_DECORATION)
            for line in raw_response_txt.splitlines()
            if line.strip()
        ]
        if len(lines) > 1 and _VERDICT_LABEL_PATTERN.match(lines[-1]):
            return _parse_verdict(lines[-1])
        return None

    remainder = text[verdict_match.end() :].lstrip(_VERDICT_DECORATION)
    if remainder.startswith("?") or _ALTERNATIVE_VERDICT_PATTERN.match(remainder):
        return None

    return verdict_match.group("verdict").lower() == "yes"


class RelevancyEvaluator(BaseEvaluator):
    """
    Relenvancy evaluator.

    Evaluates the relevancy of retrieved contexts and response to a query.
    This evaluator considers the query string, retrieved contexts, and response string.

    The judge reply is read from its start: leading markdown, punctuation or an
    ``Answer:``/``Verdict:`` label may precede an explicit YES or NO verdict,
    and an explanation may follow it. Ambiguous replies and replies without a
    leading verdict are non-passing.

    Args:
        raise_error(Optional[bool]):
            Whether to raise an error if the response is invalid.
            Defaults to False.
        eval_template(Optional[Union[str, BasePromptTemplate]]):
            The template to use for evaluation.
        refine_template(Optional[Union[str, BasePromptTemplate]]):
            The template to use for refinement.

    """

    def __init__(
        self,
        llm: Optional[LLM] = None,
        raise_error: bool = False,
        eval_template: Optional[Union[str, BasePromptTemplate]] = None,
        refine_template: Optional[Union[str, BasePromptTemplate]] = None,
    ) -> None:
        """Init params."""
        self._llm = llm or Settings.llm
        self._raise_error = raise_error

        self._eval_template: BasePromptTemplate
        if isinstance(eval_template, str):
            self._eval_template = PromptTemplate(eval_template)
        else:
            self._eval_template = eval_template or DEFAULT_EVAL_TEMPLATE

        self._refine_template: BasePromptTemplate
        if isinstance(refine_template, str):
            self._refine_template = PromptTemplate(refine_template)
        else:
            self._refine_template = refine_template or DEFAULT_REFINE_TEMPLATE

    def _get_prompts(self) -> PromptDictType:
        """Get prompts."""
        return {
            "eval_template": self._eval_template,
            "refine_template": self._refine_template,
        }

    def _update_prompts(self, prompts: PromptDictType) -> None:
        """Update prompts."""
        if "eval_template" in prompts:
            self._eval_template = prompts["eval_template"]
        if "refine_template" in prompts:
            self._refine_template = prompts["refine_template"]

    async def aevaluate(
        self,
        query: str | None = None,
        response: str | None = None,
        contexts: Sequence[str] | None = None,
        sleep_time_in_seconds: int = 0,
        **kwargs: Any,
    ) -> EvaluationResult:
        """Evaluate whether the contexts and response are relevant to the query."""
        del kwargs  # Unused

        if query is None or contexts is None or response is None:
            raise ValueError("query, contexts, and response must be provided")

        docs = [Document(text=context) for context in contexts]
        index = SummaryIndex.from_documents(docs)

        query_response = f"Question: {query}\nResponse: {response}"

        await asyncio.sleep(sleep_time_in_seconds)

        query_engine = index.as_query_engine(
            llm=self._llm,
            text_qa_template=self._eval_template,
            refine_template=self._refine_template,
        )
        response_obj = await query_engine.aquery(query_response)

        raw_response_txt = str(response_obj)

        verdict = _parse_verdict(raw_response_txt)

        if verdict is None:
            logger.warning(
                "RelevancyEvaluator could not parse a YES/NO verdict from response: %s",
                raw_response_txt,
            )

        passing = verdict is True
        if not passing and self._raise_error:
            raise ValueError("The response is invalid")

        return EvaluationResult(
            query=query,
            response=response,
            passing=passing,
            score=1.0 if passing else 0.0,
            feedback=raw_response_txt,
            contexts=contexts,
        )


QueryResponseEvaluator = RelevancyEvaluator
