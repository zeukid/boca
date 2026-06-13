from sqlalchemy import create_engine, Column, String, Text, DateTime, Integer, Float, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from datetime import datetime, timezone
from pathlib import Path
import enum
import uuid

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_URL = f"sqlite:///{(BASE_DIR / 'boca.db').as_posix()}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class ProjectStatus(str, enum.Enum):
    draft = "draft"
    running_ba = "running_ba"
    awaiting_approval = "awaiting_approval"
    running_architect = "running_architect"
    awaiting_architecture = "awaiting_architecture"
    running_dev = "running_dev"
    running_qa = "running_qa"
    completed = "completed"
    failed = "failed"


class Project(Base):
    __tablename__ = "projects"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    requirement = Column(Text, nullable=False)
    status = Column(String, default=ProjectStatus.draft)
    user_stories = Column(Text, nullable=True)
    architecture = Column(Text, nullable=True)
    generated_code = Column(Text, nullable=True)
    qa_review = Column(Text, nullable=True)
    preview_port = Column(String, nullable=True)
    repair_attempts = Column(Integer, nullable=False, default=0)
    error_details = Column(Text, nullable=True)
    context_documents = Column(Text, nullable=False, default="[]")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class Comparison(Base):
    __tablename__ = "comparisons"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String, nullable=False, index=True)
    model = Column(String, nullable=False)
    agent = Column(String, nullable=False)
    output = Column(Text, nullable=False)
    score = Column(Float, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class AgentFeedback(Base):
    __tablename__ = "agent_feedback"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    agent = Column(String, nullable=False, index=True)
    system_prompt = Column(Text, nullable=False)
    input_prompt = Column(Text, nullable=False)
    output = Column(Text, nullable=False)
    rating = Column(String, nullable=True, index=True)
    corrected_output = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)
    columns = {column["name"] for column in inspect(engine).get_columns("projects")}
    with engine.begin() as connection:
        if "repair_attempts" not in columns:
            connection.execute(
                text(
                    "ALTER TABLE projects ADD COLUMN "
                    "repair_attempts INTEGER NOT NULL DEFAULT 0"
                )
            )
        if "error_details" not in columns:
            connection.execute(
                text("ALTER TABLE projects ADD COLUMN error_details TEXT")
            )
        if "context_documents" not in columns:
            connection.execute(
                text(
                    "ALTER TABLE projects ADD COLUMN "
                    "context_documents TEXT NOT NULL DEFAULT '[]'"
                )
            )
        if "qa_review" not in columns:
            connection.execute(
                text("ALTER TABLE projects ADD COLUMN qa_review TEXT")
            )
