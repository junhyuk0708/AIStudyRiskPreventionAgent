from unittest.mock import Mock

import pytest

from app.config import Settings
from app.services.api_connection import check_connection, safe_error

GATEWAY_URL = "https://gateway.example.com/v1"


def test_env_reload_does_not_persist_credentials(monkeypatch, tmp_path):
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "STRUCTURED_OUTPUT_METHOD"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"OPENAI_API_KEY=first-test-credential\nOPENAI_BASE_URL={GATEWAY_URL}\n", encoding="utf-8")
    first = Settings.from_env("api", root=tmp_path)
    assert first.api_key == "first-test-credential" and first.base_url == GATEWAY_URL
    env.write_text("OPENAI_API_KEY=second-test-credential\nSTRUCTURED_OUTPUT_METHOD=json_schema\n", encoding="utf-8")
    second = Settings.from_env("api", root=tmp_path)
    assert second.api_key == "second-test-credential" and second.base_url is None
    assert second.structured_output_method == "json_schema"


def test_invalid_structured_output_method_is_rejected():
    with pytest.raises(ValueError):
        Settings(structured_output_method="unsupported")


@pytest.mark.parametrize("base,model,use_responses", [
    (None, "gpt-6.2-sol", True),
    ("https://api.openai.com/v1/", "gpt-6.2-sol", True),
    (GATEWAY_URL, "gpt-6.2-sol", None),
    (None, "gpt-5-mini", None),
])
def test_chat_api_for_structured_tools(base, model, use_responses):
    from app.services.api_connection import chat_client
    client = chat_client(Settings(mode="api", model=model, api_key="test-key", base_url=base))
    assert client.use_responses_api is use_responses


def test_connection_probe_checks_both_clients(monkeypatch):
    from app.services.api_connection import ConnectionReply
    embeddings, chat = Mock(), Mock()
    embeddings.embed_query.return_value = [.1, .2]
    chat.with_structured_output.return_value.invoke.return_value = ConnectionReply(result="OK")
    monkeypatch.setattr("app.services.api_connection.embedding_client", lambda settings: embeddings)
    monkeypatch.setattr("app.services.api_connection.chat_client", lambda settings: chat)
    result = check_connection(Settings())
    assert result["ok"] and len(result["checks"]) == 2


@pytest.mark.parametrize("status,code", [(401, "authentication"), (403, "permission"), (429, "rate_limit_or_quota"), (400, "model_or_schema")])
def test_api_errors_are_actionable_without_leaking_response(status, code):
    error = RuntimeError("private-credential-and-request-body")
    error.status_code = status
    result = safe_error(error)
    assert result["code"] == code
    assert "private-credential" not in str(result)


def test_connection_probe_preserves_partial_failure(monkeypatch):
    from app.services.api_connection import ConnectionReply
    embeddings, chat = Mock(), Mock()
    embeddings.embed_query.side_effect = RuntimeError("private-credential")
    chat.with_structured_output.return_value.invoke.return_value = ConnectionReply(result="OK")
    monkeypatch.setattr("app.services.api_connection.embedding_client", lambda settings: embeddings)
    monkeypatch.setattr("app.services.api_connection.chat_client", lambda settings: chat)
    result = check_connection(Settings())
    assert not result["ok"] and result["checks"][1]["ok"]
    assert "private-credential" not in str(result)


@pytest.mark.parametrize("kind", ["OpenAIConnectionError", "OpenAITimeoutError"])
def test_langchain_connection_wrappers_are_classified_without_raw_errors(kind):
    error = type(kind, (Exception,), {})("private-response")
    assert safe_error(error)["code"] == "connection"
    assert "private-response" not in str(safe_error(error))
