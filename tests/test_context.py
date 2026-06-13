import unittest

from fastapi import HTTPException

from app.context import (
    MAX_CONTEXT_TOKENS,
    build_reference_documents,
    extract_document_text,
)


class ExtractDocumentTextTests(unittest.TestCase):
    def test_extracts_txt(self):
        text = extract_document_text("spec.txt", b"Hello requirement")
        self.assertEqual(text, "Hello requirement")

    def test_extracts_md(self):
        text = extract_document_text("notes.md", b"# Title\nbody")
        self.assertEqual(text, "# Title\nbody")

    def test_rejects_unsupported_extension(self):
        with self.assertRaises(HTTPException) as ctx:
            extract_document_text("data.docx", b"x")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_rejects_empty_document(self):
        with self.assertRaises(HTTPException) as ctx:
            extract_document_text("empty.txt", b"   ")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_rejects_oversized_document(self):
        oversized = b"a" * (10 * 1024 * 1024 + 1)
        with self.assertRaises(HTTPException) as ctx:
            extract_document_text("big.txt", oversized)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_rejects_non_utf8_text(self):
        with self.assertRaises(HTTPException):
            extract_document_text("bad.txt", b"\xff\xfe\x00bad")


class BuildReferenceDocumentsTests(unittest.TestCase):
    def test_returns_empty_for_none(self):
        self.assertEqual(build_reference_documents(None), "")

    def test_returns_empty_for_textless_docs(self):
        self.assertEqual(build_reference_documents([{"name": "a", "text": ""}]), "")

    def test_includes_name_and_text(self):
        out = build_reference_documents([{"name": "spec.txt", "text": "OAuth2 required"}])
        self.assertIn("REFERENCE DOCUMENTS", out)
        self.assertIn("spec.txt", out)
        self.assertIn("OAuth2 required", out)

    def test_truncates_to_token_budget(self):
        long_text = " ".join(f"w{i}" for i in range(MAX_CONTEXT_TOKENS + 500))
        out = build_reference_documents([{"name": "big", "text": long_text}])
        self.assertIn("w0", out)
        self.assertNotIn(f"w{MAX_CONTEXT_TOKENS + 499}", out)


if __name__ == "__main__":
    unittest.main()
