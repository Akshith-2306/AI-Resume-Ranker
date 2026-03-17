Step 1: Input

User enters a job description

Uploads multiple resumes

Step 2: Text Extraction

PDF resumes are converted into text using PyPDF2

Step 3: NLP Processing

TF-IDF vectorization converts text into numerical form

Cosine similarity measures relevance between resume and job description

Step 4: Skill Matching

Predefined skills are checked in resumes

Additional score is added based on matched skills

Step 5: Ranking

Final score = AI similarity + skill score

Candidates are sorted in descending order