
from resume_analyzer.analyzer import (
    analyze_resume,
    calculate_overall_score,
    get_section_check,
    get_similarity,
)
from resume_analyzer.skills import extract_skills


def test_extract_skills_detects_aliases():
    text = "Built an NLP application using Python, sklearn and PostgreSQL."
    skills = extract_skills(text)

    assert "Python" in skills
    assert "Natural Language Processing" in skills
    assert "Scikit-learn" in skills
    assert "PostgreSQL" in skills


def test_similarity_is_between_zero_and_one_hundred():
    score = get_similarity(
        "Python machine learning data analysis",
        "Python machine learning engineer",
    )

    assert 0 <= score <= 100


def test_analyzer_finds_missing_skills(monkeypatch):
    monkeypatch.setattr(
        "resume_analyzer.analyzer.calculate_similarity",
        lambda resume, job: 80.0,
    )

    resume = """
    virendra@example.com
    SUMMARY
    Python developer with machine learning experience.
    EDUCATION
    Bachelor degree.
    PROJECTS
    SKILLS
    Python, Machine Learning.
    """

    job = "Required skills: Python, Machine Learning, SQL, Docker."

    result = analyze_resume(resume, job)

    assert "Python" in result["matched_skills"]
    assert "SQL" in result["missing_skills"]
    assert result["overall_score"] >= 0
    assert result["overall_score"] <= 100


def test_experience_is_optional_for_freshers():
    resume = """
    virendra@example.com
    SUMMARY
    Python developer.
    EDUCATION
    Bachelor degree.
    PROJECTS
    AI Resume Analyzer.
    SKILLS
    Python, Machine Learning.
    """

    sections = get_section_check(resume)

    assert sections["Experience"] is False

    # All five essential sections are present.
    from resume_analyzer.analyzer import ESSENTIAL_SECTIONS

    score = (
        sum(sections[s] for s in ESSENTIAL_SECTIONS)
        / len(ESSENTIAL_SECTIONS)
        * 100
    )

    assert score == 100.0


def test_weighted_score_calculation():
    overall, breakdown = calculate_overall_score(
        skill_coverage=80,
        semantic_similarity=70,
        tfidf_similarity=60,
        section_score=100,
    )

    assert overall == 75.0
    assert breakdown["skill_contribution"] == 40.0
    assert breakdown["semantic_contribution"] == 21.0
    assert breakdown["tfidf_contribution"] == 9.0
    assert breakdown["section_contribution"] == 5.0


def test_score_rejects_invalid_component():
    try:
        calculate_overall_score(120, 70, 60, 100)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid score should raise ValueError")

