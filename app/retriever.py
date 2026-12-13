from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def retrieve_relevant_chunks(
    chunks: list[dict[str, int | str]],
    query: str,
    top_k: int = 3,
) -> list[dict[str, int | str | float]]:
    """Retrieve the most relevant document chunks for an incident query using TF-IDF.

    Args:
        chunks: List of chunk dictionaries produced by ``chunk_documents()``, each
            containing ``"chunk_id"`` (int), ``"page"`` (int), and ``"text"`` (str).
        query: Incident description or search query string.
        top_k: Maximum number of relevant chunks to return. Must be > 0.

    Returns:
        A list of matching chunk dictionaries ordered by descending cosine
        similarity, each containing:
            - "chunk_id": original chunk identifier (int)
            - "page": original 1-based page number (int)
            - "text": chunk text content (str)
            - "similarity_score": cosine similarity score in (0.0, 1.0] (float)

        Returns an empty list if no chunks remain after preprocessing or if no
        chunk achieves a similarity score greater than 0.0.

    Raises:
        ValueError: If ``query`` is empty, ``chunks`` is empty, or ``top_k`` is
            not a positive integer.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if not chunks:
        raise ValueError("chunks must not be empty.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    valid_chunks = [
        chunk
        for chunk in chunks
        if isinstance(chunk.get("text"), str) and chunk["text"].strip()
    ]
    if not valid_chunks:
        return []

    chunk_texts = [str(chunk["text"]).strip() for chunk in valid_chunks]

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        chunk_matrix = vectorizer.fit_transform(chunk_texts)
    except ValueError:
        # Raised when the text collection yields an empty vocabulary after preprocessing
        return []

    query_vector = vectorizer.transform([query.strip()])
    similarities = cosine_similarity(query_vector, chunk_matrix).flatten()

    ranked_indices = sorted(
        range(len(valid_chunks)),
        key=lambda idx: float(similarities[idx]),
        reverse=True,
    )

    results: list[dict[str, int | str | float]] = []
    for idx in ranked_indices:
        score = float(similarities[idx])
        if score <= 0.0:
            break

        chunk = valid_chunks[idx]
        results.append(
            {
                "chunk_id": int(chunk["chunk_id"]),
                "page": int(chunk["page"]),
                "text": str(chunk["text"]),
                "similarity_score": score,
            }
        )
        if len(results) >= top_k:
            break

    return results
