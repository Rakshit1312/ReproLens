from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class SourcegraphResult:
    path: str
    repository: str | None
    preview: str
    raw: dict[str, Any]


SEARCH_TIMEOUT = "15s"  # passed to Sourcegraph in the query
HTTP_TIMEOUT = 25  # seconds; the connection itself


class SourcegraphService:
    """Adapter for Sourcegraph's supported Streaming Search API."""

    def __init__(
        self,
        endpoint: str | None = None,
        token: str | None = None,
        repository: str | None = None,
        allow_anonymous: bool | None = None,
    ):
        self.endpoint = endpoint or os.getenv("SRC_ENDPOINT", "https://sourcegraph.com")
        self.token = token or os.getenv("SRC_ACCESS_TOKEN")
        self.repository = repository or os.getenv("SRC_REPOSITORY")
        # Anonymous public-code search on sourcegraph.com is opt-in, so that
        # an analysis never sends a query to an external service unasked.
        if allow_anonymous is None:
            allow_anonymous = os.getenv("REPROLENS_SOURCEGRAPH_ANONYMOUS", "").strip().lower() in (
                "1", "true", "yes", "on")
        self.allow_anonymous = allow_anonymous
        self.status = "not_run"

    def search(
        self, query: str, repo: str | None = None, limit: int = 10
    ) -> list[SourcegraphResult]:
        repository = repo or self.repository
        sg_query = query if not repository else f"repo:{repository} {query}"
        results, state = self._stream_search(sg_query, limit)
        if results is not None:
            self.status = self._success_status(results)
            return results
        self.status = state
        return []

    @property
    def is_public_instance(self) -> bool:
        """True for sourcegraph.com, which allows anonymous public-code search."""
        host = urllib.parse.urlparse(self.endpoint).hostname or ""
        return host in ("sourcegraph.com", "www.sourcegraph.com")

    def file_url(self, repository: str | None, path: str) -> str:
        """A browser link to a matched file on this Sourcegraph instance."""
        if not repository:
            return ""
        return f"{self.endpoint.rstrip('/')}/{repository}/-/blob/{path}"

    @staticmethod
    def _success_status(results: list[SourcegraphResult]) -> str:
        return "success_with_results" if results else "success_empty"

    def _stream_search(
        self, query: str, limit: int
    ) -> tuple[list[SourcegraphResult] | None, str]:
        # sourcegraph.com searches public code anonymously; any other
        # (self-hosted) instance requires an access token.
        if not self.token and not (self.allow_anonymous and self.is_public_instance):
            return None, "unavailable"

        # Sourcegraph stops the search itself after SEARCH_TIMEOUT, so a slow
        # query returns partial results instead of stalling the analysis.
        if "timeout:" not in query:
            query = f"{query} timeout:{SEARCH_TIMEOUT}"
        params = urllib.parse.urlencode(
            {
                "q": f"{query} count:{limit}",
                "v": "V3",
                "display": str(limit),
            }
        )
        endpoint = self.endpoint.rstrip("/") + "/.api/search/stream?" + params
        # sourcegraph.com rejects the default Python user agent with 403.
        headers = {"Accept": "text/event-stream", "User-Agent": "reprolens-sourcegraph-client/0.2"}
        if self.token:
            headers["Authorization"] = f"token {self.token}"
        request = urllib.request.Request(endpoint, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                body = response.read().decode("utf-8")
            return self._parse_stream(body, limit), "success"
        except urllib.error.HTTPError:
            return None, "failed"
        except (TimeoutError, urllib.error.URLError):
            return None, "failed"
        except OSError:
            return None, "unavailable"
        except (UnicodeDecodeError, ValueError, TypeError):
            return None, "failed"

    def _parse_stream(self, body: str, limit: int) -> list[SourcegraphResult]:
        results: list[SourcegraphResult] = []
        event_name = ""
        data_lines: list[str] = []

        def consume_event() -> None:
            if event_name != "matches" or not data_lines:
                return
            payload = json.loads("\n".join(data_lines))
            if not isinstance(payload, list):
                raise ValueError("Sourcegraph matches event was invalid.")
            results.extend(self._parse_matches(payload, limit - len(results)))

        for line in body.splitlines() + [""]:
            if line:
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                continue
            consume_event()
            event_name = ""
            data_lines = []
            if len(results) >= limit:
                break
        return results[:limit]

    def _parse_matches(
        self, payload: list[Any], limit: int
    ) -> list[SourcegraphResult]:
        results: list[SourcegraphResult] = []
        for item in payload[:limit]:
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or "")
            repository = item.get("repository")
            if repository is not None:
                repository = str(repository)
            line_matches = item.get("lineMatches") or []
            preview_parts = []
            for match in line_matches:
                if isinstance(match, dict):
                    preview_parts.append(
                        str(match.get("preview") or match.get("line") or "")
                    )
            results.append(
                SourcegraphResult(
                    path=path,
                    repository=repository,
                    preview="\n".join(preview_parts)[:2000],
                    raw=item,
                )
            )
        return results
