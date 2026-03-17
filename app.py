import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Extract text
def extract_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text.lower()

# Skills
skills = ["python", "java", "sql", "machine learning", "data analysis", "html", "css"]

st.set_page_config(page_title="AI Resume Ranker", layout="wide")

st.title("🚀 AI Resume Ranking System")

job_description = st.text_area("📌 Enter Job Description")

uploaded_files = st.file_uploader(
    "📂 Upload Resumes (PDF)", 
    accept_multiple_files=True
)

if uploaded_files and job_description:
    resumes = []
    names = []

    for file in uploaded_files:
        text = extract_text(file)
        resumes.append(text)
        names.append(file.name)

    # AI similarity
    documents = [job_description] + resumes
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)
    similarity = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

    results = []

    for i in range(len(resumes)):
        resume_text = resumes[i]

        skill_score = 0
        matched_skills = []

        for skill in skills:
            if skill in resume_text:
                skill_score += 1
                matched_skills.append(skill)

        final_score = similarity[i] + (skill_score * 0.05)

        results.append((names[i], final_score, matched_skills))

    results.sort(key=lambda x: x[1], reverse=True)

    st.subheader("📊 Ranking Results")

    # 🏆 Top Candidate
    top_candidate = results[0]
    st.success(f"🏆 Top Candidate: {top_candidate[0]} (Score: {top_candidate[1]:.2f})")

    # Display all
    for name, score, matched in results:
        st.write(f"### 📄 {name}")
        
        # Progress bar
        st.progress(int(score * 100))
        st.write(f"**Score:** {score:.2f} ({int(score*100)}%)")
        st.write(f"**Matched Skills:** {', '.join(matched) if matched else 'None'}")
        st.write("---")