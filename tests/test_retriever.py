from pathlib import Path
import unittest

from app.document_processor import chunk_documents, extract_text_from_pdf
from app.retriever import retrieve_relevant_chunks

SAMPLE_PDF_PATH = Path(__file__).resolve().parent / "sample_test_sop.pdf"


class TestRetrieveRelevantChunks(unittest.TestCase):
    """Unit tests for retrieve_relevant_chunks()."""

    chunks: list[dict[str, int | str]] = []

    @classmethod
    def setUpClass(cls) -> None:
        pages = extract_text_from_pdf(str(SAMPLE_PDF_PATH))
        cls.chunks = chunk_documents(pages)

    def test_retrieves_database_chunks_for_postgresql_incident(self) -> None:
        results = retrieve_relevant_chunks(
            self.chunks,
            "PostgreSQL connection pool exhausted and database connections are failing",
        )

        self.assertGreater(len(results), 0)
        self.assertTrue(all(item["page"] == 1 for item in results))

    def test_retrieves_linux_chunks_for_cpu_incident(self) -> None:
        results = retrieve_relevant_chunks(
            self.chunks,
            "Linux server has high CPU usage and load average",
        )

        self.assertGreater(len(results), 0)
        self.assertTrue(all(item["page"] == 2 for item in results))

    def test_returns_empty_list_for_unrelated_printer_incident(self) -> None:
        results = retrieve_relevant_chunks(
            self.chunks,
            "The office printer is not working",
        )

        self.assertEqual(results, [])

    def test_respects_top_k_limit(self) -> None:
        query = "PostgreSQL connection pool exhausted and database connections are failing"
        results_top_2 = retrieve_relevant_chunks(self.chunks, query, top_k=2)
        results_top_1 = retrieve_relevant_chunks(self.chunks, query, top_k=1)

        self.assertLessEqual(len(results_top_2), 2)
        self.assertEqual(len(results_top_2), 2)
        self.assertEqual(len(results_top_1), 1)

    def test_returns_descending_positive_scores_and_preserves_metadata(self) -> None:
        results = retrieve_relevant_chunks(
            self.chunks,
            "PostgreSQL replication lag and database connectivity",
            top_k=3,
        )

        self.assertGreater(len(results), 1)
        scores = [float(item["similarity_score"]) for item in results]
        self.assertTrue(all(score > 0.0 for score in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))

        chunks_by_id = {int(chunk["chunk_id"]): chunk for chunk in self.chunks}
        for item in results:
            chunk_id = int(item["chunk_id"])
            self.assertIn(chunk_id, chunks_by_id)
            source_chunk = chunks_by_id[chunk_id]
            self.assertEqual(item["page"], source_chunk["page"])
            self.assertEqual(item["text"], source_chunk["text"])

    def test_rejects_empty_queries(self) -> None:
        for invalid_query in ("", "   \t\n "):
            with self.subTest(query=invalid_query):
                with self.assertRaises(ValueError):
                    retrieve_relevant_chunks(self.chunks, invalid_query)

    def test_rejects_empty_chunk_collections(self) -> None:
        with self.assertRaises(ValueError):
            retrieve_relevant_chunks([], "PostgreSQL connection timeout")

    def test_rejects_invalid_top_k_values(self) -> None:
        invalid_values: list[object] = [0, -1, -5, 1.5, "2", True, False, None]
        for invalid_top_k in invalid_values:
            with self.subTest(top_k=invalid_top_k):
                with self.assertRaises(ValueError):
                    retrieve_relevant_chunks(
                        self.chunks,
                        "PostgreSQL connection timeout",
                        top_k=invalid_top_k,  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    unittest.main()
