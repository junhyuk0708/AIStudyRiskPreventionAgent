from pypdf import PdfWriter

from app.config import Settings
from app.services.rag import MaterialIndex, load_materials
from app.services.content import validate_evidence, EvidenceError
import pytest


def test_chroma_index_search_and_reload(tmp_path):
    material = tmp_path / "notes.md"
    material.write_text("Top-K는 확률 상위 K개 토큰을 후보로 선택한다. Top-P는 누적 확률을 사용한다.", encoding="utf-8")
    settings = Settings(root=tmp_path)
    index = MaterialIndex(settings)
    assert index.build([material])["chunks"] == 1
    assert index.build([material])["added"] == 0
    result = MaterialIndex(settings).search("Top-K 후보", "top_k_top_p")
    assert result and result[0]["source"] == "notes.md" and result[0]["page"] == 0
    assert index.search("no_related_zqxv", "rlhf") == []
    material.write_text("Top-K는 상위 K개에서 샘플링하는 전략이다.", encoding="utf-8")
    assert index.build([material])["removed"] == 1
    assert index.count() == 1


def test_blank_pdf_reported_and_txt_loaded(tmp_path):
    pdf = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(pdf)
    (tmp_path / "notes.txt").write_text("RLHF는 사람의 선호 피드백을 이용합니다.", encoding="utf-8")
    docs, warnings = load_materials([tmp_path])
    assert len(docs) == 1 and docs[0].metadata["topic"] == "rlhf"
    assert "page 1" in warnings[0]


def test_grounding_requires_actual_quote():
    with pytest.raises(EvidenceError):
        validate_evidence([], 0, "invented source quote")
    with pytest.raises(EvidenceError):
        validate_evidence([{"text": "real text", "source": "a", "page": 1}], 0, "invented source quote")


def test_text_pdf_retains_one_based_page(tmp_path):
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 200 Td (Top-K selects K tokens.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    path = tmp_path / "lecture.pdf"
    writer.write(path)
    docs, warnings = load_materials([path])
    assert not warnings
    assert docs[0].metadata["page"] == 1
    assert "Top-K" in docs[0].page_content


def test_near_duplicate_pages_do_not_crowd_out_other_evidence(tmp_path):
    text = "RLHF 보상 모델은 사람의 선호를 추정한다. 사람이 선호하는 응답에 더 높은 점수를 부여하도록 학습한다."
    (tmp_path / "first.md").write_text(text, encoding="utf-8")
    (tmp_path / "duplicate.md").write_text(text + "\n51", encoding="utf-8")
    (tmp_path / "different.md").write_text("RLHF에서 PPO는 정책을 최적화한다. 기준 모델에서 과도한 이탈을 억제하기 위해 KL 패널티를 사용한다.", encoding="utf-8")
    index = MaterialIndex(Settings(root=tmp_path))
    index.build([tmp_path])
    docs = index.search("RLHF 보상 모델 사람 선호", "rlhf")
    assert len(docs) == 2
    assert "different.md" in {d["source"] for d in docs}
