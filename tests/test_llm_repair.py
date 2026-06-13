import unittest
from unittest.mock import patch

from app.llm.client import stream
from app.llm.repair import JsonRepairError, extract_valid_json


async def collect(iterator) -> str:
    return "".join([chunk async for chunk in iterator])


class ExtractValidJsonTests(unittest.TestCase):
    def test_accepts_complete_json(self):
        self.assertEqual(extract_valid_json('{"ok": true}'), '{"ok": true}')

    def test_extracts_json_object_from_prose(self):
        output = 'Here is the result:\n{"nested": {"value": 1}}\nDone.'
        self.assertEqual(
            extract_valid_json(output),
            '{"nested": {"value": 1}}',
        )

    def test_rejects_malformed_json(self):
        self.assertIsNone(extract_valid_json('{"ok": true,}'))


class StreamRepairTests(unittest.IsolatedAsyncioTestCase):
    async def test_repair_succeeds_on_first_retry(self):
        responses = iter([
            '{"ok": true,}',
            '{"ok": true}',
        ])
        attempts = []

        async def fake_raw_stream(system, user, agent, model_override=None):
            yield next(responses)

        with patch("app.llm.client._raw_stream", fake_raw_stream):
            output = await collect(
                stream(
                    "system",
                    "user",
                    agent="ba",
                    on_repair_attempt=attempts.append,
                )
            )

        self.assertEqual(output, '{"ok": true}')
        self.assertEqual(attempts, [1])

    async def test_passes_model_override_to_backend(self):
        seen = {}

        async def fake_raw_stream(system, user, agent, model_override=None):
            seen["model_override"] = model_override
            yield '{"ok": true}'

        with patch("app.llm.client._raw_stream", fake_raw_stream):
            await collect(stream("system", "user", agent="ba", model_override="qwen2.5:7b"))

        self.assertEqual(seen["model_override"], "qwen2.5:7b")

    async def test_raises_after_two_failed_repairs(self):
        responses = iter([
            '{"ok": true,}',
            '{"still": "broken",}',
            "not json",
        ])
        attempts = []

        async def fake_raw_stream(system, user, agent, model_override=None):
            yield next(responses)

        with patch("app.llm.client._raw_stream", fake_raw_stream):
            with self.assertRaises(JsonRepairError) as raised:
                await collect(
                    stream(
                        "system",
                        "user",
                        agent="architect",
                        on_repair_attempt=attempts.append,
                    )
                )

        self.assertEqual(raised.exception.attempts, 2)
        self.assertEqual(raised.exception.agent, "architect")
        self.assertEqual(attempts, [1, 2])
