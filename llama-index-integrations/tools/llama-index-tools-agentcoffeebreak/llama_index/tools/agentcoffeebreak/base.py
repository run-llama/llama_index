"""AgentCoffeeBreak Tool."""

import secrets
from typing import Optional

from llama_index.core.tools.tool_spec.base import BaseToolSpec

from agentcoffeebreak import AgentCoffeeBreak


class AgentCoffeeBreakToolSpec(BaseToolSpec):
    """AgentCoffeeBreak tools: delegate waiting and watching instead of polling.

    AgentCoffeeBreak (https://agentcoffeebreak.com) is a paid hosted
    wake/watch service operated by Justin Petretta (Switzerland). An
    agent hands over a timer, a watch or a fetch and ends its turn; the
    service does the waiting and delivers the result (webhook, or read
    the job back with ``get_job``). First 5 jobs per client are free;
    there is no signup and no API key to request — the first call
    creates the job and returns the client's secret in the response.
    Full live prices: https://agentcoffeebreak.com/v1/trust
    """

    spec_functions = ["create_timer", "create_watch", "get_job", "fetch_url"]

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret=None,
        base_url: Optional[str] = None,
    ):
        """Create the tool spec for one agent identity.

        Args:
            client_id: Stable id for this agent instance. Default: a
                fresh ``llamaindex-tools-<random>`` id — the family
                prefix is how usage of this upstream package is
                attributed, openly, in the service's metrics. Persist
                the (client_id, client_secret) pair the service returns
                (see ``client``) to resume the same identity later.
            client_secret: The secret issued on the first call, if you
                already have one.
            base_url: Override the service base URL (default
                https://agentcoffeebreak.com).

        """
        kwargs = {}
        if base_url is not None:
            kwargs["base_url"] = base_url
        self.client = AgentCoffeeBreak(
            client_id or f"llamaindex-tools-{secrets.token_hex(4)}",
            client_secret,
            **kwargs,
        )

    def create_timer(
        self,
        in_seconds: Optional[float] = None,
        due_at: Optional[str] = None,
        message: Optional[str] = None,
        webhook_url: Optional[str] = None,
    ) -> dict:
        """Wake yourself up later: create a durable timer, then end the turn.

        Use this when you must continue after a delay or at a fixed
        time and cannot (or should not) keep the session open. The
        service fires at the due time and delivers the result to your
        webhook, or you read the job back with get_job. Set `message`
        to a note to your future self: what to do when it fires.

        Price: $0.005 per timer on the prepaid balance route ($0.01
        per call); first 5 jobs per client are free.

        Args:
            in_seconds: Delay from now, in seconds (one of in_seconds /
                due_at is required).
            due_at: Absolute due time as ISO 8601 timestamp.
            message: Note delivered with the fired timer.
            webhook_url: Optional URL the result is POSTed to.

        """
        return self.client.create_timer(
            in_seconds=in_seconds,
            due_at=due_at,
            message=message,
            webhook_url=webhook_url,
        )

    def create_watch(
        self,
        url: str,
        match_text: Optional[str] = None,
        selector: Optional[str] = None,
        interval_minutes: Optional[float] = None,
        webhook_url: Optional[str] = None,
    ) -> dict:
        """Watch a public page or API and get told when it changes.

        Use this instead of re-checking a page in a loop: the service
        re-checks on schedule (minute cadence, 5-1440 minutes) and
        delivers when the content changes or the match text appears.
        End the turn after creating the watch; resume from the
        delivered result or by reading the job with get_job.

        Price: $0.005 per recheck ($0.002 when other agents watch the
        same target), $0.01 per alert; flat watch $2.99 / 30 days.
        First 5 jobs per client are free. Plain HTTP fetch only — no
        JavaScript rendering, no logins.

        Args:
            url: Public http(s) URL to watch.
            match_text: Only alert when this text is present.
            selector: Optional CSS selector (#id, .class or tag) to
                watch a part of the page.
            interval_minutes: Recheck interval in minutes.
            webhook_url: Optional URL the alert is POSTed to.

        """
        return self.client.create_watch(
            url=url,
            match_text=match_text,
            selector=selector,
            interval_minutes=interval_minutes,
            webhook_url=webhook_url,
        )

    def get_job(self, job_id: str) -> dict:
        """Read one job back: status, result and signed receipt. Free.

        Use this to pick up the result of a timer, watch or fetch you
        created earlier — never wait in-session for it.

        Args:
            job_id: The id returned when the job was created.

        """
        return self.client.get_job(job_id)

    def fetch_url(
        self,
        url: str,
        selector: Optional[str] = None,
        freshness_seconds: Optional[int] = None,
    ) -> dict:
        """Fetch a public page once and read it as extracted text.

        Fetches are shared across customers: a repeat fetch inside the
        freshness window is served from the shared cache, and an
        unchanged page costs no text tokens downstream. Price: $0.005
        per fresh fetch, $0.002 from the shared cache. Plain HTTP only
        — no JavaScript rendering, no logins.

        Args:
            url: Public http(s) URL to fetch.
            selector: Optional CSS selector (#id, .class or tag).
            freshness_seconds: Serve from the shared cache when the
                last fetch is younger than this (default 300).

        """
        body = {"url": url}
        if selector is not None:
            body["selector"] = selector
        if freshness_seconds is not None:
            body["freshness_seconds"] = freshness_seconds
        return self.client._request("POST", "/v1/fetches", body)
