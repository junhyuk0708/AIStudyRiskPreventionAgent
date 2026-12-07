import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Settings
from app.services.content import load_questions
from app.services.rag import MaterialIndex


def material_paths(settings: Settings) -> list[Path]:
    return [settings.data_dir / "materials", *sorted(settings.root.glob("*.pdf"))]


def main():
    parser = argparse.ArgumentParser(description="PDF/MD/TXT와 문제은행을 Chroma에 색인합니다.")
    parser.add_argument("--mode", choices=["offline", "api"], default="offline")
    parser.add_argument("--materials", type=Path, nargs="+", help="지정한 경로들로 색인 전체를 갱신합니다.")
    args = parser.parse_args()
    settings = Settings.from_env(args.mode)
    index = MaterialIndex(settings)
    result = index.build(args.materials or material_paths(settings), load_questions(settings.data_dir / "questions"))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
