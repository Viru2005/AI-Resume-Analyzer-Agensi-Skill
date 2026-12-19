
import streamlit as st
import pandas as pd

from resume_analyzer.parser import extract_text
from resume_analyzer.analyzer import analyze_resume


st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI Resume Analyzer & Job Matcher")
st.caption(
    "An explainable AI-powered tool for comparing resumes "
    "with job descriptions."
)

with st.sidebar:
    st.header("How it works")
    st.write("1. Upload your resume.")
    st.write("2. Paste a job description.")
    st.write("3. Analyze matching skills.")
    st.write("4. Review your results.")
    st.write("5. Download your report.")

    st.divider()

    st.caption(
        "Your uploaded resume is processed in this session "
        "and is not saved by this application."
    )


# INPUT SECTION

left, right = st.columns(2)

with left:
    st.subheader("1. Upload your resume")

    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"],
    )

with right:
    st.subheader("2. Job description")

    job_description = st.text_area(
        "Paste the complete job description",
        height=260,
        placeholder="Paste the job description here...",
    )


analyze_clicked = st.button(
    "🚀 Analyze Resume",
    type="primary",
    use_container_width=True,
)


# ANALYSIS SECTION

if analyze_clicked:

    if uploaded_file is None:
        st.error("Please upload your resume first.")
        st.stop()

    if not job_description.strip():
        st.error("Please paste a job description.")
        st.stop()

    try:
        resume_text = extract_text(
            uploaded_file.getvalue(),
            uploaded_file.name,
        )

        if len(resume_text.strip()) < 80:
            st.error(
                "Not enough readable text was found. "
                "Try a text-based PDF, DOCX or TXT file."
            )
            st.stop()

        with st.spinner(
            "Analyzing resume using NLP and Sentence Transformers..."
        ):
            result = analyze_resume(
                resume_text,
                job_description,
            )

        st.session_state["analysis_result"] = result
        st.session_state["resume_name"] = uploaded_file.name

    except Exception as exc:
        st.error(f"Could not process this file: {exc}")
        st.stop()


# RESULTS SECTION

if "analysis_result" in st.session_state:

    result = st.session_state["analysis_result"]

    # Backward-compatible handling
    qualification_skills = result.get("qualification_skills", [])

    st.divider()
    st.header("3. Resume Analysis Results")

    st.caption(
        f"Resume: {st.session_state.get('resume_name', 'Uploaded file')}"
    )

    # MAIN METRICS

    st.subheader("Overall Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Overall Match Score",
        f"{result['overall_score']}%",
    )

    c2.metric(
        "Skill Coverage",
        f"{result['skill_coverage']}%",
    )

    c3.metric(
        "Resume Word Count",
        f"{result['word_count']:,}",
    )

    st.progress(
        max(0.0, min(1.0, result["overall_score"] / 100))
    )

    st.info(
        "The overall score is an educational matching estimate "
        "based on skill coverage, text similarity and resume "
        "section completeness. It is not a hiring probability."
    )

    # WEIGHTED SCORE BREAKDOWN

    st.divider()
    st.subheader("Score Breakdown")

    st.caption(
        "See how each component contributes to your overall matching score."
    )

    breakdown = result["score_breakdown"]

    component_details = [
        (
            "Skill Coverage",
            result["skill_coverage"],
            breakdown["skill_contribution"],
            50,
        ),
        (
            "Semantic Similarity",
            result["semantic_similarity"],
            breakdown["semantic_contribution"],
            30,
        ),
        (
            "TF-IDF Similarity",
            result["similarity_score"],
            breakdown["tfidf_contribution"],
            15,
        ),
        (
            "Resume Structure",
            result["section_score"],
            breakdown["section_contribution"],
            5,
        ),
    ]

    score_columns = st.columns(4)

    for column, (name, raw_score, contribution, weight) in zip(
        score_columns, component_details
    ):
        with column:
            st.metric(
                name,
                f"{contribution:.1f} / {weight}",
            )

            st.caption(
                f"Raw score: {raw_score:.1f}% | Weight: {weight}%"
            )

            st.progress(
                max(0.0, min(1.0, contribution / weight))
            )

    st.info(
        f"Total weighted score: {result['overall_score']:.1f} / 100"
    )

    # SIMILARITY ANALYSIS

    st.divider()
    st.subheader("Similarity Analysis")

    s1, s2, s3 = st.columns(3)

    s1.metric(
        "TF-IDF Similarity",
        f"{result['similarity_score']}%",
    )

    s2.metric(
        "Semantic Similarity",
        f"{result['semantic_similarity']}%",
    )

    s3.metric(
        "Combined Similarity",
        f"{result['combined_similarity']}%",
    )

    st.caption(
        "TF-IDF measures word and phrase overlap. "
        "Semantic similarity uses Sentence Transformers "
        "to compare contextual meaning."
    )

    # SKILL ANALYSIS

    st.divider()
    st.subheader("Skill Analysis")

    matched_col, missing_col, qualification_col = st.columns(3)

    with matched_col:
        st.markdown("### ✅ Matched Skills")

        if result["matched_skills"]:
            for skill in result["matched_skills"]:
                st.success(skill)
        else:
            st.write("No matching skills detected.")

    with missing_col:
        st.markdown("### 🎯 Missing Required Skills")

        if result["missing_skills"]:
            for skill in result["missing_skills"]:
                st.warning(skill)
        else:
            st.success("No missing required skills detected.")

    with qualification_col:
        st.markdown("### 📚 Qualification Skills")

        if qualification_skills:
            for skill in qualification_skills:
                st.info(skill)
        else:
            st.write("No additional qualification-only skills detected.")

    st.caption(
        "Qualification skills are listed separately because they "
        "appear in the qualifications section of the job description. "
        "They are not counted as missing core requirements."
    )

    # DETAILED SKILL COVERAGE TABLE

    st.subheader("Detailed Skill Coverage")

    skill_rows = (
        [
            {"Skill": skill, "Status": "Matched"}
            for skill in result["matched_skills"]
        ]
        +
        [
            {"Skill": skill, "Status": "Missing Required Skill"}
            for skill in result["missing_skills"]
        ]
        +
        [
            {"Skill": skill, "Status": "Additional Qualification"}
            for skill in qualification_skills
        ]
    )

    if skill_rows:
        skill_df = pd.DataFrame(skill_rows)

        st.dataframe(
            skill_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.write(
            "No skills from the current skill dictionary "
            "were detected in the job description."
        )

    # RESUME SECTION CHECK

    st.divider()
    st.subheader("Resume Section Analysis")

    section_data = pd.DataFrame(
        [
            {
                "Section": name,
                "Status": "Found" if found else "Not detected",
            }
            for name, found in result["sections"].items()
        ]
    )

    st.dataframe(
        section_data,
        use_container_width=True,
        hide_index=True,
    )

    # RECOMMENDATIONS

    st.divider()
    st.subheader("💡 Recommendations")

    for index, recommendation in enumerate(
        result["recommendations"],
        start=1,
    ):
        st.write(f"{index}. {recommendation}")

    # DOWNLOAD REPORT

    st.divider()
    st.subheader("Download Analysis Report")

    report_lines = [
        "AI RESUME ANALYZER REPORT",
        "=" * 35,
        f"Resume: {st.session_state.get('resume_name', '')}",
        "",
        f"Overall Match Score: {result['overall_score']}%",
        f"Skill Coverage: {result['skill_coverage']}%",
        f"TF-IDF Similarity: {result['similarity_score']}%",
        f"Semantic Similarity: {result['semantic_similarity']}%",
        f"Combined Similarity: {result['combined_similarity']}%",
        f"Word Count: {result['word_count']}",
        "",
        "MATCHED SKILLS",
        *[f"- {s}" for s in result["matched_skills"]],
        "",
        "MISSING REQUIRED SKILLS",
        *[f"- {s}" for s in result["missing_skills"]],
        "",
        "ADDITIONAL QUALIFICATION SKILLS",
        *[f"- {s}" for s in qualification_skills],
        "",
        "RESUME SECTIONS",
        *[
            f"- {name}: {'Found' if found else 'Not detected'}"
            for name, found in result["sections"].items()
        ],
        "",
        "RECOMMENDATIONS",
        *[f"- {item}" for item in result["recommendations"]],
        "",
        "Note: This score is an educational matching estimate, "
        "not a hiring probability.",
    ]

    st.download_button(
        "⬇️ Download Analysis Report",
        data="\n".join(report_lines),
        file_name="resume_analysis_report.txt",
        mime="text/plain",
        use_container_width=True,
    )


st.divider()

st.caption(
    "Built with Python, Streamlit, NLP, Sentence Transformers "
    "and scikit-learn | AI Resume Analyzer Portfolio Project"
)
