import asyncio
import io
import json
import unittest
import zipfile

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.admin import DATASET_FILES, export_dataset
from app.database import AgentFeedback, Base


class DatasetExportTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(engine)
        self.db = sessionmaker(bind=engine)()

    def tearDown(self):
        self.db.close()

    def add_feedback(
        self,
        agent,
        rating=None,
        corrected_output=None,
        output="model output",
    ):
        self.db.add(
            AgentFeedback(
                agent=agent,
                system_prompt=f"{agent} system",
                input_prompt=f"{agent} input",
                output=output,
                rating=rating,
                corrected_output=corrected_output,
            )
        )
        self.db.commit()

    def read_archive(self):
        response = export_dataset(self.db)

        async def collect_body():
            return b"".join([chunk async for chunk in response.body_iterator])

        body = asyncio.run(collect_body())
        return response, zipfile.ZipFile(io.BytesIO(body))

    def test_exports_only_eligible_rows_and_prefers_correction(self):
        self.add_feedback("ba", rating="good", output="approved")
        self.add_feedback(
            "architect",
            rating="bad",
            corrected_output="human correction",
            output="rejected",
        )
        self.add_feedback("dev", rating="bad", output="excluded")

        response, archive = self.read_archive()

        self.assertEqual(response.media_type, "application/zip")
        self.assertEqual(set(archive.namelist()), set(DATASET_FILES.values()))

        ba_record = json.loads(
            archive.read("dataset_ba.jsonl").decode("utf-8").strip()
        )
        architect_record = json.loads(
            archive.read("dataset_architect.jsonl").decode("utf-8").strip()
        )

        self.assertEqual(
            [message["role"] for message in ba_record["messages"]],
            ["system", "user", "assistant"],
        )
        self.assertEqual(ba_record["messages"][2]["content"], "approved")
        self.assertEqual(
            architect_record["messages"][2]["content"],
            "human correction",
        )
        self.assertEqual(archive.read("dataset_dev.jsonl"), b"")

    def test_keeps_unicode_as_utf8_jsonl(self):
        self.add_feedback("dev", rating="good", output="caf\u00e9")

        _, archive = self.read_archive()
        content = archive.read("dataset_dev.jsonl").decode("utf-8")

        self.assertIn("caf\u00e9", content)
        self.assertTrue(content.endswith("\n"))
