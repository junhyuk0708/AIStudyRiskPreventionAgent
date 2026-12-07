"""Local Windows OCR for a scanned PDF containing one full-page image per page."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pypdf import PdfReader
from app.config import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description="Windows 한국어 OCR로 원본 PDF 옆에 페이지별 텍스트 캐시를 만듭니다.")
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("이 OCR 도우미는 Windows 한국어 OCR 언어팩이 필요합니다. 다른 OS에서는 텍스트 PDF를 사용하세요.")
    pdf = args.pdf.resolve()
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    work = PROJECT_ROOT / "artifacts" / "ocr-pages" / digest[:16]
    work.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(pdf)
    for number, page in enumerate(reader.pages, 1):
        target = work / f"page-{number:04d}.jpg"
        if target.exists():
            continue
        if len(page.images) != 1:
            raise ValueError(f"Page {number}: 단일 전체 페이지 이미지 PDF만 지원합니다. 별도 렌더링이 필요합니다.")
        bitmap = page.images[0].image.convert("RGB")
        bitmap.thumbnail((2400, 2400))
        bitmap.save(target, quality=94)
    raw = work / "recognized.json"
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    str(PROJECT_ROOT / "scripts" / "windows_ocr.ps1"),
                    "-InputDirectory", str(work), "-OutputJson", str(raw)], check=True)
    pages = json.loads(raw.read_text(encoding="utf-8-sig"))
    if len(pages) != len(reader.pages):
        raise ValueError("OCR page count mismatch")
    cache = {"source": pdf.name, "source_sha256": digest, "method": "windows_ocr_ko", "pages": pages}
    pdf.with_suffix(".ocr.json").write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(pages)} pages to {pdf.with_suffix('.ocr.json').name}")


if __name__ == "__main__":
    main()
