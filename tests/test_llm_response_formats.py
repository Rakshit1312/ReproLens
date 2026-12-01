"""The LLM client reads plain, gzip-compressed and streamed (SSE) replies."""
import gzip
import json
import sys
from email.message import Message
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens.services import llm_service  # noqa: E402

COMPLETION = {"choices": [{"message": {"content": "Answer: Yes."}}]}


class _Response:
    def __init__(self, body: bytes, headers: dict[str, str]):
        self.body = body
        self.headers = Message()
        for key, value in headers.items():
            self.headers[key] = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("REPROLENS_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("REPROLENS_LLM_MODEL", "openai/gpt-4.1-mini")
    monkeypatch.setenv("REPROLENS_LLM_API_KEY", "token-value")
    monkeypatch.setenv("REPROLENS_LLM_BASE_URL", "https://models.github.ai/inference")
    return llm_service.LLMService()


def _serve(monkeypatch, body, headers=None):
    captured = {}

    def urlopen(request, timeout=None):
        captured["headers"] = dict(request.header_items())
        return _Response(body, headers or {"Content-Type": "application/json"})

    monkeypatch.setattr(llm_service.urllib.request, "urlopen", urlopen)
    return captured


def test_plain_json_and_github_models_headers(service, monkeypatch):
    captured = _serve(monkeypatch, json.dumps(COMPLETION).encode())
    assert service.generate("p") == "Answer: Yes."
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["accept"] == "application/vnd.github+json"
    assert headers["x-github-api-version"] == "2022-11-28"
    assert headers["accept-encoding"] == "identity"


def test_other_providers_get_plain_json_accept(monkeypatch):
    monkeypatch.setenv("REPROLENS_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("REPROLENS_LLM_MODEL", "m")
    monkeypatch.setenv("REPROLENS_LLM_API_KEY", "k")
    monkeypatch.setenv("REPROLENS_LLM_BASE_URL", "https://api.openai.com/v1")
    captured = _serve(monkeypatch, json.dumps(COMPLETION).encode())
    assert llm_service.LLMService().generate("p") == "Answer: Yes."
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["accept"] == "application/json"
    assert "x-github-api-version" not in headers


def test_unreadable_reply_names_host_and_path_without_userinfo(monkeypatch):
    monkeypatch.setenv("REPROLENS_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("REPROLENS_LLM_MODEL", "m")
    monkeypatch.setenv("REPROLENS_LLM_API_KEY", "k")
    monkeypatch.setenv("REPROLENS_LLM_BASE_URL", "https://user:pw@llm.example/v1?key=x")
    _serve(monkeypatch, b"OK\r\n", {"Content-Type": "text/plain"})
    with pytest.raises(llm_service.LLMProviderError) as error:
        llm_service.LLMService().generate("p")
    detail = error.value.safe_detail
    assert "from llm.example/v1" in detail
    assert "user" not in detail and "pw" not in detail and "key=x" not in detail


@pytest.mark.parametrize("headers", [
    {"Content-Type": "application/json", "Content-Encoding": "gzip"},
    {"Content-Type": "application/json"},  # gzip without the header (magic bytes)
])
def test_gzip_reply(service, monkeypatch, headers):
    _serve(monkeypatch, gzip.compress(json.dumps(COMPLETION).encode()), headers)
    assert service.generate("p") == "Answer: Yes."


def test_streamed_reply(service, monkeypatch):
    events = [
        {"choices": [{"delta": {"content": "Answer: "}}]},
        {"choices": [{"delta": {"content": "Yes."}}]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n"
    _serve(monkeypatch, body.encode(), {"Content-Type": "text/event-stream"})
    assert service.generate("p") == "Answer: Yes."


def test_list_wrapped_error_detail_is_shown(service, monkeypatch):
    import io
    import urllib.error

    body = json.dumps([{"error": {"code": 400, "message": "API key not valid.",
                                  "status": "INVALID_ARGUMENT"}}]).encode()

    def fail(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(body))

    monkeypatch.setattr(llm_service.urllib.request, "urlopen", fail)
    with pytest.raises(llm_service.LLMProviderError) as error:
        service.generate("p")
    assert error.value.safe_detail == "HTTP 400 (400: API key not valid.)"


def test_tiny_plain_reply_is_shown(service, monkeypatch):
    _serve(monkeypatch, b"OK\r\n", {"Content-Type": "text/plain"})
    with pytest.raises(llm_service.LLMProviderError) as error:
        service.generate("p")
    assert "body 'OK\\r\\n'" in error.value.safe_detail


def test_unreadable_reply_reports_its_shape_not_its_content(service, monkeypatch):
    _serve(monkeypatch, b"<html>not json</html>", {"Content-Type": "text/html"})
    with pytest.raises(llm_service.LLMProviderError) as error:
        service.generate("p")
    detail = error.value.safe_detail
    assert "malformed JSON" in detail and "content-type text/html" in detail
    assert "not json" not in detail and "token-value" not in detail


def _flaky(monkeypatch, codes, retry_after=None):
    """urlopen fails with each code in ``codes`` once, then succeeds."""
    import io
    import urllib.error

    calls, waits = [], []
    monkeypatch.setattr(llm_service, "_sleep", waits.append)

    def urlopen(request, timeout=None):
        calls.append(1)
        if len(calls) <= len(codes):
            hdrs = Message()
            if retry_after is not None:
                hdrs["Retry-After"] = retry_after
            raise urllib.error.HTTPError(request.full_url, codes[len(calls) - 1], "busy",
                                         hdrs, io.BytesIO(b"{}"))
        return _Response(json.dumps(COMPLETION).encode(), {"Content-Type": "application/json"})

    monkeypatch.setattr(llm_service.urllib.request, "urlopen", urlopen)
    return calls, waits


def test_transient_overload_is_retried(service, monkeypatch):
    calls, waits = _flaky(monkeypatch, [503, 429])
    assert service.generate("p") == "Answer: Yes."
    assert len(calls) == 3 and waits == [5, 15]


def test_retry_after_is_honoured_and_capped(service, monkeypatch):
    _, waits = _flaky(monkeypatch, [503], retry_after="600")
    assert service.generate("p") == "Answer: Yes."
    assert waits == [60]


def test_retries_give_up_with_the_provider_error(service, monkeypatch):
    calls, waits = _flaky(monkeypatch, [503] * 10)
    with pytest.raises(llm_service.LLMProviderError) as error:
        service.generate("p")
    assert len(calls) == 4 and len(waits) == 3
    assert error.value.safe_detail.startswith("HTTP 503")


def test_client_errors_are_not_retried(service, monkeypatch):
    calls, waits = _flaky(monkeypatch, [400, 400])
    with pytest.raises(llm_service.LLMProviderError):
        service.generate("p")
    assert len(calls) == 1 and waits == []


@pytest.mark.parametrize("raw", [
    "  AIzaSyD-example-key-0123456789abcdefghi \r\n",
    '"AIzaSyD-example-key-0123456789abcdefghi"',
    "Bearer AIzaSyD-example-key-0123456789abcdefghi",
])
def test_pasted_key_is_cleaned(raw):
    assert llm_service.clean_api_key(raw) == "AIzaSyD-example-key-0123456789abcdefghi"


def test_key_shape_never_reveals_the_key():
    assert llm_service.api_key_shape("AIza" + "x" * 35) == "google"
    assert llm_service.api_key_shape("AIza x") == "invalid-characters"
    assert llm_service.api_key_shape("sk-123") == "other"
    assert llm_service.api_key_shape(None) == "missing"


def test_non_json_error_reply_is_described(service, monkeypatch):
    import io
    import urllib.error

    def fail(request, timeout=None):
        headers = Message()
        headers["Content-Type"] = "text/html; charset=UTF-8"
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", headers,
                                     io.BytesIO(b"<html>Error 400 (Bad Request)</html>"))

    monkeypatch.setattr(llm_service.urllib.request, "urlopen", fail)
    with pytest.raises(llm_service.LLMProviderError) as error:
        service.generate("p")
    detail = error.value.safe_detail
    assert detail.startswith("HTTP 400 (non-JSON text/html reply")
    assert "<html>" not in detail and "token-value" not in detail


def test_control_characters_from_a_terminal_paste_are_removed():
    key = "AIza" + "k" * 35
    assert llm_service.clean_api_key("\x16" + key) == key
    assert llm_service.clean_api_key(key[:10] + "​" + key[10:] + "\x16") == key
    assert llm_service.api_key_shape(llm_service.clean_api_key("\x16" + key)) == "google"
