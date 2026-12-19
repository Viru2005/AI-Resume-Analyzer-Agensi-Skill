import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from resume_analyzer.skills import extract_skills
from utils.semantic_matcher import calculate_similarity


SECTION_KEYWORDS = {
    "Contact information": [],
    "Summary / Objective": [
        "summary", "professional summary", "career summary",
        "objective", "career objective", "profile",
        "professional profile", "about me",
    ],
    "Education": [
        "education", "academic background",
        "educational background", "qualifications",
    ],
    "Experience": [
        "experience", "work experience", "professional experience",
        "employment history", "work history", "internship", "internships",
    ],
    "Projects": [
        "projects", "personal projects", "academic projects",
        "key projects", "project experience",
    ],
    "Skills": [
        "skills", "technical skills", "core competencies",
        "technical expertise", "key skills", "technologies",
    ],
}

ESSENTIAL_SECTIONS = [
    "Contact information",
    "Summary / Objective",
    "Education",
    "Projects",
    "Skills",
]

SCORING_WEIGHTS = {
    "skill": 0.50,
    "semantic": 0.30,
    "tfidf": 0.15,
    "section": 0.05,
}

OR_SKILL_GROUPS = [
    ("TensorFlow", "PyTorch"),
    ("Streamlit", "Flask"),
]

JOB_SECTION_HEADINGS = {
    "responsibilities": "responsibilities",
    "required skills": "required_skills",
    "requirements": "required_skills",
    "qualifications": "qualifications",
    "experience": "experience",
}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _normalize_heading(line: str) -> str:
    line = line.lower().strip()
    line = re.sub(r"^\s*(?:\d+[\).]?\s*|[-*]\s*)", "", line)
    return line.strip(" :|-_\t")


def _heading_matches(line: str, keywords: list[str]) -> bool:
    normalized = _normalize_heading(line)

    for keyword in keywords:
        if normalized == keyword:
            return True

        if normalized.startswith(keyword):
            remainder = normalized[len(keyword):]
            if remainder.startswith((":", "-", "|")):
                return True

    return False


def get_section_check(resume_text: str) -> dict[str, bool]:
    lines = resume_text.splitlines()

    contact_found = bool(
        re.search(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            resume_text,
            re.IGNORECASE,
        )
        or re.search(r"(?:\+?\d[\d\s().-]{7,}\d)", resume_text)
        or re.search(r"linkedin\.com", resume_text, re.IGNORECASE)
        or re.search(r"github\.com", resume_text, re.IGNORECASE)
    )

    sections = {"Contact information": contact_found}

    for section, keywords in SECTION_KEYWORDS.items():
        if section == "Contact information":
            continue

        sections[section] = any(
            _heading_matches(line, keywords)
            for line in lines
            if line.strip()
        )

    return sections


def _normalize_job_heading(line: str) -> str:
    line = line.strip().rstrip("\\")
    line = re.sub(r"^[#*\s]+|[#*\s]+$", "", line)
    return line.strip().rstrip(":").lower()


def _split_job_sections(job_description: str) -> dict[str, list[str]]:
    sections = {
        "responsibilities": [],
        "required_skills": [],
        "qualifications": [],
        "experience": [],
    }

    current_section = None

    for line in job_description.splitlines():
        heading = _normalize_job_heading(line)

        if heading in JOB_SECTION_HEADINGS:
            current_section = JOB_SECTION_HEADINGS[heading]
            continue

        if current_section:
            sections[current_section].append(line)

    return sections


def _explicit_or_group(job_description: str, group: tuple[str, str]) -> bool:
    left, right = group

    pattern = (
        r"(?<![a-zA-Z0-9+#])"
        + re.escape(left)
        + r"\s+or\s+"
        + re.escape(right)
        + r"(?![a-zA-Z0-9+#])"
    )

    reverse_pattern = (
        r"(?<![a-zA-Z0-9+#])"
        + re.escape(right)
        + r"\s+or\s+"
        + re.escape(left)
        + r"(?![a-zA-Z0-9+#])"
    )

    return bool(
        re.search(pattern, job_description, re.IGNORECASE)
        or re.search(reverse_pattern, job_description, re.IGNORECASE)
    )


def _build_requirement_units(
    job_skills: set[str],
    job_description: str,
) -> list:
    units = []
    grouped_skills = set()

    for group in OR_SKILL_GROUPS:
        if (
            all(skill in job_skills for skill in group)
            and _explicit_or_group(job_description, group)
        ):
            units.append(group)
            grouped_skills.update(group)

    for skill in sorted(job_skills - grouped_skills):
        units.append(skill)

    return units


def get_similarity(resume_text: str, job_text: str) -> float:
    resume_clean = clean_text(resume_text)
    job_clean = clean_text(job_text)

    if not resume_clean or not job_clean:
        return 0.0

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
    )

    try:
        matrix = vectorizer.fit_transform(
            [resume_clean, job_clean]
        )

        similarity = cosine_similarity(
            matrix[0:1],
            matrix[1:2],
        )[0][0]

        return round(float(similarity) * 100, 1)

    except ValueError:
        return 0.0


def generate_recommendations(
    missing_skills: list[str],
    sections: dict[str, bool],
) -> list[str]:
    recommendations = []

    skill_categories = {
        "Programming fundamentals": [
            "Data Structures and Algorithms",
            "Problem Solving",
        ],
        "Data and analytical skills": [
            "Statistics",
            "Data Visualization",
        ],
        "Machine Learning and Deep Learning": [
            "Deep Learning",
            "TensorFlow",
            "PyTorch",
            "TensorFlow or PyTorch",
        ],
    }

    categorized_missing = {}

    for category, skills in skill_categories.items():
        found = [
            skill for skill in missing_skills
            if skill in skills
        ]

        if found:
            categorized_missing[category] = found

    for category, skills in categorized_missing.items():
        recommendations.append(
            f"Strengthen your {category.lower()}: "
            + ", ".join(skills)
            + ". Learn and demonstrate these skills through practical work "
              "before adding them to your resume."
        )

    other_missing = [
        skill for skill in missing_skills
        if not any(
            skill in skills
            for skills in skill_categories.values()
        )
    ]

    if other_missing:
        recommendations.append(
            "Review these additional job requirements: "
            + ", ".join(other_missing)
            + ". Include them only if you genuinely have the relevant knowledge."
        )

    section_advice = {
        "Summary / Objective": (
            "Add a concise professional summary highlighting your "
            "technical strengths and career objective."
        ),
        "Education": (
            "Include your degree, college, graduation year and academic details."
        ),
        "Experience": (
            "If available, add internships, employment or relevant professional "
            "experience. Do not create an experience entry if you have none."
        ),
        "Projects": (
            "Describe your projects with the problem solved, technologies used, "
            "your contribution and measurable results."
        ),
        "Skills": (
            "Organize your technical skills into categories such as "
            "Programming, Libraries, AI/ML and Frameworks."
        ),
        "Contact information": (
            "Include a professional email address, phone number and "
            "relevant GitHub or LinkedIn profile."
        ),
    }

    for section, advice in section_advice.items():
        if not sections.get(section, False):
            recommendations.append(advice)

    recommendations.append(
        "Improve your project descriptions by including measurable outcomes, "
        "technical implementation details and your individual contribution."
    )

    return recommendations


def calculate_overall_score(
    skill_coverage: float,
    semantic_similarity: float,
    tfidf_similarity: float,
    section_score: float,
) -> tuple[float, dict]:
    values = [
        skill_coverage,
        semantic_similarity,
        tfidf_similarity,
        section_score,
    ]

    if any(not 0 <= value <= 100 for value in values):
        raise ValueError("All score components must be between 0 and 100.")

    raw_contributions = {
        "skill_contribution": skill_coverage * SCORING_WEIGHTS["skill"],
        "semantic_contribution": (
            semantic_similarity * SCORING_WEIGHTS["semantic"]
        ),
        "tfidf_contribution": tfidf_similarity * SCORING_WEIGHTS["tfidf"],
        "section_contribution": section_score * SCORING_WEIGHTS["section"],
    }

    breakdown = {
        key: round(value, 1)
        for key, value in raw_contributions.items()
    }

    overall = round(sum(raw_contributions.values()), 1)

    return overall, breakdown


def analyze_resume(
    resume_text: str,
    job_description: str,
) -> dict:
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    resume_skills = set(extract_skills(resume_text))
    all_job_skills = set(extract_skills(job_description))

    job_sections = _split_job_sections(job_description)

    qualification_text = "\n".join(job_sections["qualifications"])
    core_requirement_text = "\n".join(
        job_sections["responsibilities"]
        + job_sections["required_skills"]
    )

    qualification_skills = set(extract_skills(qualification_text))
    core_context_skills = set(extract_skills(core_requirement_text))

    qualification_only = qualification_skills - core_context_skills
    job_skills = all_job_skills - qualification_only

    requirement_units = _build_requirement_units(
        job_skills,
        job_description,
    )

    matched = sorted(resume_skills & job_skills)
    missing = []
    matched_units = 0

    for unit in requirement_units:
        if isinstance(unit, tuple):
            found = [skill for skill in unit if skill in resume_skills]

            if found:
                matched_units += 1
            else:
                missing.append(" or ".join(unit))
        else:
            if unit in resume_skills:
                matched_units += 1
            else:
                missing.append(unit)

    required_count = len(requirement_units)

    skill_coverage = (
        matched_units / required_count * 100
        if required_count
        else 0.0
    )

    tfidf_similarity = get_similarity(resume_text, job_description)

    semantic_similarity = calculate_similarity(
        resume_text,
        job_description,
    )

    combined_similarity = (
        0.5 * tfidf_similarity
        + 0.5 * semantic_similarity
    )

    sections = get_section_check(resume_text)

    section_score = (
        sum(
            bool(sections.get(section, False))
            for section in ESSENTIAL_SECTIONS
        )
        / len(ESSENTIAL_SECTIONS)
        * 100
    )

    overall, score_breakdown = calculate_overall_score(
        skill_coverage=skill_coverage,
        semantic_similarity=semantic_similarity,
        tfidf_similarity=tfidf_similarity,
        section_score=section_score,
    )

    recommendations = generate_recommendations(missing, sections)

    if not job_skills:
        recommendations.insert(
            0,
            "No recognized technical skills were detected in the job "
            "description. Review the job requirements or expand the "
            "skill dictionary."
        )

    return {
        "overall_score": overall,
        "similarity_score": tfidf_similarity,
        "semantic_similarity": semantic_similarity,
        "combined_similarity": round(combined_similarity, 1),
        "skill_coverage": round(skill_coverage, 1),
        "matched_skills": matched,
        "missing_skills": missing,
        "matched_count": matched_units,
        "required_count": required_count,
        "qualification_skills": sorted(qualification_only),
        "word_count": len(resume_text.split()),
        "sections": sections,
        "section_score": round(section_score, 1),
        "score_breakdown": score_breakdown,
        "recommendations": recommendations,
    }
