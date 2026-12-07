from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MASTERY = 0.50
DEFAULT_CHAT_MODEL = "gpt-6.2-sol"
MASTERY_PASS_THRESHOLD = 0.75
CORRECT_BONUS = 0.10
WRONG_PENALTY = 0.12
REPEATED_WRONG_PENALTY = 0.05
MAX_TOPIC_ATTEMPTS = 4
MAX_SESSION_TOPICS = 3
RECENT_WINDOW = 20
RISK_STABLE_THRESHOLD = 0.30
RISK_HIGH_THRESHOLD = 0.60
RISK_WEIGHTS = (0.50, 0.30, 0.20)
RETRIEVER_K = 4
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
DIFFICULTY_LEVELS = ("basic", "intermediate", "advanced")

TOPICS = {
    "prompt_engineering": "프롬프트 엔지니어링",
    "transformer": "Transformer",
    "rlhf": "RLHF · 선호도 정렬",
    "decoding": "디코딩 전략",
    "top_k_top_p": "Top-K와 Top-P",
    "llm_evaluation": "LLM 평가",
}
TOPIC_KEYWORDS = {
    "top_k_top_p": ("top-k", "top-p", "top k", "top p", "nucleus"),
    "rlhf": ("rlhf", "보상 모델", "reward model", "dpo", "ppo", "인간 피드백"),
    "llm_evaluation": ("perplexity", "퍼플렉", "bleu", "rouge", "mmlu", "평가 지표", "llm 평가"),
    "prompt_engineering": ("프롬프트", "prompt", "few-shot", "zero-shot", "chain-of-thought"),
    "transformer": ("transformer", "트랜스포머", "attention", "어텐션", "positional", "위치 인코딩"),
    "decoding": ("디코딩", "decoding", "greedy", "beam search", "temperature", "샘플링", "sampling"),
}


@dataclass(frozen=True)
class Settings:
    root: Path = PROJECT_ROOT
    mode: str = "offline"
    api_key: str = field(default="", repr=False)
    base_url: str | None = None
    model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = "text-embedding-3-small"
    structured_output_method: str = "function_calling"
    max_topic_attempts: int = MAX_TOPIC_ATTEMPTS
    max_session_topics: int = MAX_SESSION_TOPICS

    def __post_init__(self):
        if self.mode not in {"offline", "api"}:
            raise ValueError("mode must be offline or api")
        if self.structured_output_method not in {"function_calling", "json_schema"}:
            raise ValueError("STRUCTURED_OUTPUT_METHOD는 function_calling 또는 json_schema여야 합니다.")
        if self.max_topic_attempts < 1 or self.max_session_topics < 1:
            raise ValueError("Attempt and topic limits must be positive")
        if self.mode == "api" and not self.api_key:
            raise ValueError("API 모드에는 OPENAI_API_KEY가 필요합니다.")

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "students" / "study.sqlite3"

    @classmethod
    def from_env(cls, mode: str | None = None, root: Path = PROJECT_ROOT):
        # Read fresh values without mutating process-wide credentials during UI reruns.
        values = {**dotenv_values(root / ".env"), **os.environ}
        get = lambda name, default="": (values.get(name) or default).strip()
        # OPENAI_BASE_URL selects an OpenAI-compatible gateway; empty means the official endpoint.
        return cls(
            root=root, mode=mode or get("STUDY_MODE", "offline"),
            api_key=get("OPENAI_API_KEY"),
            base_url=get("OPENAI_BASE_URL") or None,
            model=get("OPENAI_MODEL", DEFAULT_CHAT_MODEL),
            embedding_model=get("EMBEDDING_MODEL", "text-embedding-3-small"),
            structured_output_method=get("STRUCTURED_OUTPUT_METHOD", "function_calling"),
        )
