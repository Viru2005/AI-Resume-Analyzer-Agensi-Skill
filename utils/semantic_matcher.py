
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@lru_cache(maxsize=1)
def load_model():
    """Load the semantic model only when it is first required."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def calculate_similarity(resume_text: str, job_description: str) -> float:
    """Calculate semantic similarity between resume and job description."""

    if not resume_text.strip() or not job_description.strip():
        return 0.0

    model = load_model()

    resume_embedding = model.encode([resume_text])
    job_embedding = model.encode([job_description])

    similarity = cosine_similarity(
        resume_embedding,
        job_embedding
    )[0][0]

    # Keep the result within 0–100.
    return round(max(0.0, min(100.0, float(similarity) * 100)), 2)
