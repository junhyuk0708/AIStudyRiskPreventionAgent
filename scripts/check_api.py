"""Verify the configured embedding and structured chat endpoints without uploading materials."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Settings
from app.services.api_connection import check_connection


def main():
    try:
        settings = Settings.from_env("api")
    except ValueError:
        print(json.dumps({"ok": False, "code": "configuration", "message": ".env에 API 키와 올바른 출력 방식을 설정하세요. OPENAI_API_KEY가 필요합니다."}, ensure_ascii=False))
        return 2
    result = check_connection(settings)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
