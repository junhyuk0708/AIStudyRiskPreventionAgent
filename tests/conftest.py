import pytest

from app.config import PROJECT_ROOT, Settings
from app.graph import StudyAgent
from app.repositories.student_repository import SQLiteStudentRepository
from app.services.content import ContentService, load_questions
from app.services.rag import MaterialIndex


@pytest.fixture(scope="session")
def questions():
    return [q for q in load_questions(PROJECT_ROOT / "data" / "questions") if q["origin"] == "seed"]


@pytest.fixture(scope="session")
def demo_index(tmp_path_factory, questions):
    settings = Settings(root=tmp_path_factory.mktemp("chroma"))
    index = MaterialIndex(settings)
    index.build([PROJECT_ROOT / "data" / "materials" / "markdown"], questions)
    return index


@pytest.fixture
def agent(tmp_path, demo_index, questions):
    settings = Settings(root=tmp_path)
    repo = SQLiteStudentRepository(settings.database_path, PROJECT_ROOT / "data" / "students" / "sample_student.json")
    return StudyAgent(settings, repo, demo_index, ContentService(settings, questions))
