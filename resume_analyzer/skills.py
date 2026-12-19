
import re

# Canonical skill names and carefully selected aliases.
SKILL_ALIASES = {
    # Programming languages
    "Python": ["python"],
    "Java": ["java"],
    "C": ["c programming", "c language"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "c sharp"],
    "JavaScript": ["javascript", "ecmascript"],
    "TypeScript": ["typescript"],
    "SQL": ["sql", "structured query language"],

    # Computer science fundamentals
    "Data Structures and Algorithms": [
        "data structures and algorithms",
        "dsa",
    ],
    "Problem Solving": [
        "problem solving",
        "problem-solving",
        "problem solving skills",
    ],
    "Object-Oriented Programming": [
        "object-oriented programming",
        "object oriented programming",
        "oop",
        "oops",
    ],
    "DBMS": [
        "dbms",
        "database management system",
        "database management systems",
    ],

    # AI and Machine Learning
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "Natural Language Processing": [
        "natural language processing",
        "nlp",
    ],
    "Computer Vision": ["computer vision"],
    "Generative AI": ["generative ai", "gen ai"],
    "Large Language Models": [
        "large language model",
        "large language models",
        "llm",
        "llms",
    ],
    "RAG": [
        "retrieval augmented generation",
        "retrieval-augmented generation",
        "rag",
    ],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Keras": ["keras"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "OpenCV": ["opencv"],
    "Hugging Face": ["hugging face", "huggingface"],
    "LangChain": ["langchain"],

    # Data science and analytics
    "Data Analysis": ["data analysis", "data analytics"],
    "Data Visualization": [
        "data visualization",
        "data visualisation",
    ],
    "Statistics": ["statistics", "statistical analysis"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi"],
    "Excel": ["excel", "microsoft excel"],

    # Web development
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Django": ["django"],
    "Streamlit": ["streamlit"],
    "React": ["react", "react.js"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "REST API": ["rest api", "restful api", "rest apis"],

    # Databases
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb"],
    "MySQL": ["mysql"],
    "SQLite": ["sqlite"],

    # Developer tools and cloud
    "Git": ["git", "git version control"],
    "GitHub": ["github"],
    "GitHub Actions": ["github actions"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Linux": ["linux"],
    "Jupyter Notebook": ["jupyter notebook", "jupyter"],

    # ML engineering
    "MLOps": ["mlops", "machine learning operations"],
}


def _contains_phrase(text: str, phrase: str) -> bool:
    """Find complete skill phrases without partial-word matches."""

    pattern = (
        r"(?<![a-zA-Z0-9+#])"
        + re.escape(phrase.lower())
        + r"(?![a-zA-Z0-9+#])"
    )

    return re.search(pattern, text.lower()) is not None


def extract_skills(text: str) -> list[str]:
    """Extract recognized skills and return canonical names."""

    if not text or not text.strip():
        return []

    text = text.lower()

    found = []

    for canonical, aliases in SKILL_ALIASES.items():
        if any(
            _contains_phrase(text, alias)
            for alias in aliases
        ):
            found.append(canonical)

    return sorted(set(found))
