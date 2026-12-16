"""LitWit tool spec: timestamping notary (proof of existence)."""

import os
from typing import Optional

from llama_index.core.tools.tool_spec.base import BaseToolSpec


class LitWitToolSpec(BaseToolSpec):
    """Timestamp written work and verify receipts against a public log.

    LitWit is a timestamping notary for written work and seller
    manifests. Verification is free and needs no account or API key.
    Attestation costs $0.05 USDC on Base via x402, paid from the wallet
    whose private key is passed here or set in LITWIT_PRIVATE_KEY.
    Only SHA-256 hashes are sent; the service never sees the work.

    Args:
        private_key: Optional Base wallet private key for attestation.
            Falls back to the LITWIT_PRIVATE_KEY environment variable.
            Without it, only the free verify tool is usable.

    """

    spec_functions = ["verify_hash", "attest_text"]

    def __init__(self, private_key: Optional[str] = None) -> None:
        self.private_key = private_key or os.environ.get("LITWIT_PRIVATE_KEY")

    def verify_hash(self, content_hash: str) -> dict:
        """Check whether a SHA-256 hash has been timestamped in the
        public LitWit log. Free, no account.

        Args:
            content_hash: SHA-256 hex digest (64 lowercase hex chars).

        """
        import litwit

        return litwit.verify(content_hash)

    def attest_text(
        self, text: str, title: str, author_label: Optional[str] = None
    ) -> dict:
        """Timestamp text: submit its SHA-256 hash, receive a
        tamper-evident, hash-chained receipt. Costs $0.05 USDC on Base
        via x402. The text itself never leaves the machine.

        Args:
            text: Exact text to timestamp.
            title: Title of the work being attested.
            author_label: Optional pen name to record.

        """
        if not self.private_key:
            raise ValueError(
                "attestation requires a Base wallet private key "
                "(constructor argument or LITWIT_PRIVATE_KEY)"
            )
        import litwit

        return litwit.attest(
            litwit.hash_text(text), title, self.private_key, author_label
        )
