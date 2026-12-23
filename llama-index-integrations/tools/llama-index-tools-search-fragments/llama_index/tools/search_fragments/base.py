"""Search Fragments tool spec."""

import json
from typing import Any, List, Optional

from llama_index.core.tools.tool_spec.base import BaseToolSpec

DEFAULT_ENDPOINT = "https://searchfragments.com/api/mcp"


class SearchFragmentsToolSpec(BaseToolSpec):
    """
    Search Fragments tool spec: the verdict engine.

    Cross-check answers and research all in one place. Each tool returns a
    verdict with sources: a sourced answer, leads worth chasing, or not
    reachable. Free, no API key needed.
    """

    spec_functions = [
        "scan_document",
        "verify_claim",
        "resolve_fragment",
        "gate_probe",
    ]

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        token: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        """
        Initialize with parameters.

        Args:
            endpoint: The Search Fragments MCP endpoint.
            token: Optional bearer token. Not needed for the free tier.
            timeout: Seconds to wait for each call.

        """
        from searchfragments import SearchFragments

        self.client = SearchFragments(endpoint=endpoint, token=token, timeout=timeout)

    @staticmethod
    def _out(result: Any) -> str:
        return (
            result
            if isinstance(result, str)
            else json.dumps(result, ensure_ascii=False)
        )

    def scan_document(
        self,
        document: Optional[str] = None,
        references: Optional[List[str]] = None,
        offset: Optional[int] = None,
    ) -> str:
        """
        Check a whole document or reference list against every AI and source.

        Use when the user asks to check a document, an essay, a report, an AI
        answer or a list of citations ("check this document", "fact-check this",
        "check my citations"). Each checkable point gets its own verdict with
        sources: Found (supported), Leads (worth chasing), Contradicted (sources
        say otherwise) or Not reachable. At most 25 points per call; pass offset
        for the next 25.

        Args:
            document: The document text: prose, a reference list, or both.
            references: Optional reference list, one citation per item.
            offset: Skip this many extracted points (for the next page).

        Returns:
            JSON with each point, its verdict and its sources.

        """
        return self._out(
            self.client.scan_document(
                document=document, references=references, offset=offset
            )
        )

    def verify_claim(self, claim: str) -> str:
        """
        Check one specific factual claim, AI answer or citation against current sources.

        Use when the user asks whether a statement holds up ("is this true?",
        "check this claim", "verify this citation"). Pass one specific, checkable
        statement. Verdicts: supported (cite the quotes), partially_supported
        (show as leads), insufficient_evidence, or unsupported (a credible source
        contradicts it).

        Args:
            claim: One specific, checkable statement.

        Returns:
            JSON with the verdict, quotes and sources.

        """
        return self._out(self.client.verify_claim(claim))

    def resolve_fragment(
        self,
        fragment: str,
        my_guess: Optional[str] = None,
        skip_gate: Optional[bool] = None,
    ) -> str:
        """
        Find what the user half-remembers from indirect clues, across sources.

        A paper, study, book, film, song, quote, person or event described by a
        scene, a line, a finding or roughly when. Pass the user's own words.
        Verdicts: ORIGIN_OF_TRUTH (a sourced answer; cite the sources),
        PARTIAL_ORIGIN (leads to follow; show them, do not assert them) or
        NOT_REACHABLE (the search reached nothing; not a claim it does not exist).

        Args:
            fragment: The half-remembered description, in the user's own words.
            my_guess: Optional best guess to check (adds guess_check to the result).
            skip_gate: Run the full search even when a quick answer exists.

        Returns:
            JSON with the verdict, the answer or leads, and sources.

        """
        return self._out(
            self.client.resolve_fragment(
                fragment, my_guess=my_guess, skip_gate=skip_gate
            )
        )

    def gate_probe(self, fragment: str, my_guess: Optional[str] = None) -> str:
        """
        A few-second check: can this half-remembered question be answered?

        Returns QUICK_LOOKUP (a sourced answer with a quote), NEEDS_FULL_JOB
        (call resolve_fragment) or NOT_WORTH_IT (say you cannot place it). With
        my_guess, guess_check says CONFIRMED, FOUND_DIFFERENT or CANNOT_TELL.

        Args:
            fragment: The question or half-remembered thing, in the user's words.
            my_guess: Optional best guess to check.

        Returns:
            JSON with the gate decision, any answer and quote, and guess_check.

        """
        return self._out(self.client.gate_probe(fragment, my_guess=my_guess))
