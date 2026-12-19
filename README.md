@"
# AI Resume Analyzer – Agensi Skill

An AI-powered resume analysis application that evaluates how well a candidate's resume matches a given job description.

## Features

- Upload resumes in PDF, DOCX, and TXT formats.
- Extract skills and relevant information from resumes.
- Compare resumes against job descriptions.
- Calculate an overall resume match score.
- Identify matched, missing, and qualification-related skills.
- Semantic similarity analysis using Sentence Transformers.
- TF-IDF similarity analysis.
- Resume section detection.
- Generate recommendations to improve resumes.
- Download analysis reports.

## Technology Stack

- Python 3.11
- Streamlit
- Scikit-learn
- Sentence Transformers
- Pandas
- PyPDF
- python-docx
- Pytest

## Project Structure

```text
AI_Resume_Analyzer_Agensi_Skill/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── resume_analyzer/
│   ├── analyzer.py
│   ├── parser.py
│   └── skills.py
│
├── utils/
│   └── semantic_matcher.py
│
├── tests/
│   └── test_analyzer.py
│
└── test_resumes/
    ├── python_developer.txt
    ├── data_analyst.txt
    ├── ml_engineer.txt
    └── web_developer.txt