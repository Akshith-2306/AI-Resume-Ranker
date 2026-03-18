import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import re
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="AI Resume Ranker", layout="wide")

# -------------------------------
# PREMIUM UI (Sidebar)
# -------------------------------
st.sidebar.title("⚙️ Settings")
st.sidebar.write("Customize your analysis")

show_chart = st.sidebar.checkbox("Show Ranking Chart", True)

st.sidebar.markdown("---")

# -------------------------------
# Custom Styling
# -------------------------------
st.markdown("""
    <style>
        h1 {
            text-align: center;
            font-weight: 700;
        }
        .block-container {
            padding-top: 2rem;
        }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Extract text
# -------------------------------
def extract_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text.lower()

# -------------------------------
# Extract skills
# -------------------------------
def extract_skills(text):
    keywords = [
        "python", "java", "sql", "machine learning",
        "data analysis", "html", "css", "javascript",
        "react", "node", "c++"
    ]
    return [word for word in keywords if re.search(rf"\b{word}\b", text.lower())]

# -------------------------------
# Experience
# -------------------------------
def extract_experience(text):
    matches = re.findall(r'(\d+)\+?\s*years?', text)
    return max([int(x) for x in matches], default=0)

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# -------------------------------
# Title
# -------------------------------
st.title("🚀 AI Resume Ranker")

# -------------------------------
# Inputs
# -------------------------------
st.subheader("📌 Job Description")
job_description = st.text_area("Paste job description here...", height=150)

st.subheader("📂 Upload Resumes")
uploaded_files = st.file_uploader("Upload PDFs", accept_multiple_files=True)

# -------------------------------
# PDF REPORT GENERATOR
# -------------------------------
def generate_pdf(results):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("AI Resume Ranking Report", styles["Title"]))
    elements.append(Spacer(1, 12))

    for name, score, matched, missing, exp in results:
        elements.append(Paragraph(f"<b>{name}</b>", styles["Heading2"]))
        elements.append(Paragraph(f"Score: {score:.2f}", styles["Normal"]))
        elements.append(Paragraph(f"Experience: {exp} years", styles["Normal"]))
        elements.append(Paragraph(f"Matched Skills: {', '.join(matched)}", styles["Normal"]))
        elements.append(Paragraph(f"Missing Skills: {', '.join(missing)}", styles["Normal"]))
        elements.append(Spacer(1, 12))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# -------------------------------
# MAIN LOGIC
# -------------------------------
if uploaded_files and job_description:

    resumes, names = [], []

    for file in uploaded_files:
        text = extract_text(file)
        resumes.append(text)
        names.append(file.name)

    job_embedding = model.encode(job_description, convert_to_tensor=True)
    resume_embeddings = model.encode(resumes, convert_to_tensor=True)

    similarity = util.cos_sim(job_embedding, resume_embeddings)[0].cpu().numpy()
    job_skills = extract_skills(job_description)

    st.markdown("---")
    st.subheader("🧠 Extracted Skills")
    st.write(", ".join(job_skills) if job_skills else "None")

    results = []

    for i in range(len(resumes)):
        resume_text = resumes[i]

        matched = [s for s in job_skills if s in resume_text]
        missing = [s for s in job_skills if s not in resume_text]

        exp = extract_experience(resume_text)
        exp_score = min(exp / 5, 1)

        final_score = (
            0.6 * similarity[i] +
            0.25 * (len(matched) / max(len(job_skills), 1)) +
            0.15 * exp_score
        )

        results.append((names[i], float(final_score), matched, missing, exp))

    results.sort(key=lambda x: x[1], reverse=True)

    # -------------------------------
    # Top Candidate
    # -------------------------------
    st.markdown("## 🏆 Top Candidate")
    st.success(f"{results[0][0]} (Score: {results[0][1]:.2f})")

    # -------------------------------
    # Chart
    # -------------------------------
    if show_chart:
        df = pd.DataFrame(results, columns=["Name", "Score", "Matched", "Missing", "Experience"])
        st.bar_chart(df.set_index("Name")["Score"])

    # -------------------------------
    # Download PDF
    # -------------------------------
    pdf = generate_pdf(results)

    st.download_button(
        label="📄 Download Ranking Report",
        data=pdf,
        file_name="resume_ranking_report.pdf",
        mime="application/pdf"
    )

    # -------------------------------
    # Display Results
    # -------------------------------
    for name, score, matched, missing, exp in results:

        with st.container():
            st.markdown(f"### 📄 {name}")

            st.progress(min(int(score * 100), 100))
            st.write(f"Score: {score:.2f}")
            st.write(f"Experience: {exp} years")

            st.write(f"✅ Skills: {', '.join(matched) if matched else 'None'}")
            st.write(f"❌ Missing: {', '.join(missing) if missing else 'None'}")

            if missing:
                st.warning(f"Improve: {', '.join(missing)}")

            if st.button(f"Explain {name}"):
                st.info(f"""
                Ranked based on:
                - Skills match
                - Experience
                - Semantic similarity
                """)

            st.markdown("---")