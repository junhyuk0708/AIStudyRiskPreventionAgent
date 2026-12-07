"""Small connection probes with useful errors and no credentials or raw responses in logs."""
import math

from pydantic import BaseModel, Field


def chat_client(settings, *, timeout=60, max_retries=1):
    from langchain_openai import ChatOpenAI
    official = not settings.base_url or settings.base_url.rstrip("/") == "https://api.openai.com/v1"
    # GPT-6.2 Sol requires the Responses endpoint for reasoning with function tools.
    responses = True if official and settings.model == "gpt-6.2-sol" else None
    return ChatOpenAI(model=settings.model, api_key=settings.api_key, base_url=settings.base_url,
                      use_responses_api=responses, timeout=timeout, max_retries=max_retries)


def embedding_client(settings):
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.api_key,
                            base_url=settings.base_url, check_embedding_ctx_length=False,
                            request_timeout=45, max_retries=1)


def safe_error(exc: Exception) -> dict:
    """Return only allowlisted categories; exception bodies may contain secrets."""
    status = getattr(exc, "status_code", None)
    kind = type(exc).__name__
    if status == 401 or kind == "AuthenticationError":
        return {"code": "authentication", "message": "API 키가 거부되었습니다. 키와 연결 주소가 같은 서비스용인지 확인하세요."}
    if status == 403:
        return {"code": "permission", "message": "API 사용 권한이 없습니다. 계정과 모델 접근 권한을 확인하세요."}
    if status == 429:
        return {"code": "rate_limit_or_quota", "message": "요청 한도 또는 사용량 제한에 도달했습니다. 서비스의 잔여 사용량을 확인하세요."}
    if status in {400, 404, 422}:
        return {"code": "model_or_schema", "message": "모델, API 주소 또는 구조화 출력 방식이 지원되지 않습니다. 연결 설정을 확인하세요."}
    if kind in {"APIConnectionError", "APITimeoutError", "OpenAIConnectionError", "OpenAITimeoutError",
                "ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutError"}:
        return {"code": "connection", "message": "API에 연결하지 못했습니다. 네트워크와 API 주소를 확인하세요."}
    if kind in {"ValidationError", "OutputParserException", "EvidenceError"}:
        return {"code": "unverified_output", "message": "응답 형식이나 인용 근거를 확인하지 못했습니다. 자료를 확인하고 다시 시도하세요."}
    return {"code": "service_error", "message": "요청을 완료하지 못했습니다. API 연결 점검 명령으로 상태를 확인하세요."}


class ConnectionReply(BaseModel):
    result: str = Field(description="Return exactly OK")


def check_connection(settings) -> dict:
    """Use one tiny embedding input and one structured chat input, no student data."""
    checks = []
    try:
        vector = embedding_client(settings).embed_query("API connection check")
        if not vector or not all(math.isfinite(float(v)) for v in vector):
            raise ValueError("Invalid embedding response")
        checks.append({"check": "embedding", "ok": True, "dimensions": len(vector)})
    except Exception as exc:
        checks.append({"check": "embedding", "ok": False, **safe_error(exc)})
    try:
        chain = chat_client(settings).with_structured_output(ConnectionReply, method=settings.structured_output_method)
        reply = ConnectionReply.model_validate(chain.invoke("Return the structured field result with value OK."))
        if reply.result != "OK":
            raise ValueError("Unexpected connection reply")
        checks.append({"check": "structured_chat", "ok": True})
    except Exception as exc:
        checks.append({"check": "structured_chat", "ok": False, **safe_error(exc)})
    return {"ok": all(check["ok"] for check in checks), "checks": checks}
