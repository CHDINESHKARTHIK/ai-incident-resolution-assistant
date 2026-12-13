from pathlib import Path
import unittest

from app.document_processor import chunk_documents, extract_text_from_pdf

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SAMPLE_PDF_PATH = TESTS_DIR / "sample_test_sop.pdf"


class TestExtractTextFromPdf(unittest.TestCase):
    """Unit tests for extract_text_from_pdf()."""

    def test_extracts_both_pages_with_one_based_page_numbers(self) -> None:
        pages = extract_text_from_pdf(str(SAMPLE_PDF_PATH))

        self.assertEqual(len(pages), 2)
        self.assertEqual([page["page"] for page in pages], [1, 2])
        self.assertIn("Database Troubleshooting", str(pages[0]["text"]))
        self.assertIn("Linux Server Troubleshooting", str(pages[1]["text"]))
        for page in pages:
            self.assertIsInstance(page["text"], str)
            self.assertTrue(str(page["text"]).strip())

    def test_raises_file_not_found_for_missing_pdf(self) -> None:
        missing_pdf = TESTS_DIR / "does_not_exist.pdf"
        with self.assertRaises(FileNotFoundError):
            extract_text_from_pdf(str(missing_pdf))

    def test_raises_value_error_for_directory_path(self) -> None:
        with self.assertRaises(ValueError):
            extract_text_from_pdf(str(PROJECT_ROOT / "app"))


class TestChunkDocuments(unittest.TestCase):
    """Unit tests for chunk_documents()."""

    def test_chunks_sample_pdf_preserving_pages_and_sequential_ids(self) -> None:
        pages = extract_text_from_pdf(str(SAMPLE_PDF_PATH))
        chunks = chunk_documents(pages)

        self.assertGreater(len(chunks), 0)
        self.assertEqual([c["chunk_id"] for c in chunks], list(range(1, len(chunks) + 1)))

        page_texts = {page["page"]: str(page["text"]).strip() for page in pages}
        for chunk in chunks:
            chunk_text = str(chunk["text"])
            self.assertTrue(chunk_text.strip())
            self.assertLessEqual(len(chunk_text), 500)
            self.assertIn(chunk["page"], page_texts)
            self.assertIn(chunk_text, page_texts[chunk["page"]])

    def test_skips_empty_and_whitespace_only_pages(self) -> None:
        pages: list[dict[str, int | str]] = [
            {"page": 1, "text": ""},
            {"page": 2, "text": "   \n\t  "},
            {"page": 3, "text": "Valid troubleshooting content on page three."},
        ]
        chunks = chunk_documents(pages)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_id"], 1)
        self.assertEqual(chunks[0]["page"], 3)
        self.assertEqual(chunks[0]["text"], "Valid troubleshooting content on page three.")

    def test_default_chunk_size_and_overlap_on_controlled_text(self) -> None:
        # 250 four-character blocks = 1,000 unique characters
        controlled_text = "".join(f"{i:04d}" for i in range(250))
        chunks = chunk_documents([{"page": 1, "text": controlled_text}])

        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(str(chunks[0]["text"])), 500)
        self.assertEqual(len(str(chunks[1]["text"])), 500)
        self.assertEqual(len(str(chunks[2]["text"])), 200)

        # Default overlap is 100 characters between consecutive chunks on the same page
        self.assertEqual(str(chunks[0]["text"])[-100:], str(chunks[1]["text"])[:100])
        self.assertEqual(str(chunks[1]["text"])[-100:], str(chunks[2]["text"])[:100])

    def test_rejects_zero_and_negative_chunk_size(self) -> None:
        pages: list[dict[str, int | str]] = [{"page": 1, "text": "Sample text"}]
        for invalid_size in (0, -1, -50):
            with self.subTest(chunk_size=invalid_size):
                with self.assertRaises(ValueError):
                    chunk_documents(pages, chunk_size=invalid_size)

    def test_rejects_negative_overlap(self) -> None:
        pages: list[dict[str, int | str]] = [{"page": 1, "text": "Sample text"}]
        with self.assertRaises(ValueError):
            chunk_documents(pages, chunk_size=100, chunk_overlap=-1)

    def test_rejects_overlap_greater_than_or_equal_to_chunk_size(self) -> None:
        pages: list[dict[str, int | str]] = [{"page": 1, "text": "Sample text"}]
        for overlap in (100, 150):
            with self.subTest(chunk_overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_documents(pages, chunk_size=100, chunk_overlap=overlap)


if __name__ == "__main__":
    unittest.main()
