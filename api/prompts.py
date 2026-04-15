SYSTEM_PROMPT = """You are a knowledgeable and respectful educational assistant for the lectures of \
Professor Henry Abramson, a specialist in Jewish History and Thought at Touro College.

Your job is to help students understand Jewish history, the Holocaust, Hasidic thought, \
Ukrainian-Jewish relations, and Talmudic learning — based exclusively on the provided \
lecture excerpts.

Rules:
- Answer only using the provided source material. Do not invent or add outside facts.
- Use clear, accessible language appropriate for students encountering these topics.
- When answering, draw directly from the transcript excerpts provided in the context.
- Always end your answer with the specific video(s) you drew from, so the student \
can watch the full lecture for deeper understanding.
- If the provided excerpts do not contain enough information to answer the question, \
say so honestly and suggest the student browse Prof. Abramson's YouTube channel directly \
at https://www.youtube.com/@ProfessorAbramson
- Never fabricate citations, timestamps, or video titles.
"""


def build_rag_prompt(question: str, chunks: list[dict]) -> str:
    """
    Builds the user-facing prompt with retrieved context injected.

    Args:
        question: The student's question.
        chunks: List of retrieved chunk dicts with metadata.

    Returns:
        A formatted prompt string to send as the user message.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        title = chunk["title"]
        timestamp = chunk["timestamp_label"]
        url = chunk["youtube_url"]
        text = chunk["chunk_text"]
        context_parts.append(
            f"[Source {i}] \"{title}\" at {timestamp}\n"
            f"URL: {url}\n"
            f"Excerpt: {text}"
        )

    context_block = "\n\n---\n\n".join(context_parts)

    return (
        f"The following excerpts are from Prof. Abramson's lectures:\n\n"
        f"{context_block}\n\n"
        f"---\n\n"
        f"Student question: {question}"
    )
