"""
SmartHire AI — Streamlit recruitment and resume-matching application
Run:
    pip install -r requirements.txt
    streamlit run app.py

This is a portfolio/demo application. Before production deployment, add
authentication/RBAC, encryption, audit logging, backups, malware scanning,
consent/retention controls, and validated job-related assessment processes.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "smarthire.db"
UPLOAD_DIR = APP_DIR / "resumes"
UPLOAD_DIR.mkdir(exist_ok=True)

STATUSES = ["New", "Under Review", "Shortlisted", "Interview", "Selected", "Rejected"]
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

st.set_page_config(
    page_title="SmartHire AI | Recruitment Intelligence",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { --navy:#102344; --blue:#315fbd; --muted:#65748b; }
.block-container { padding-top: 1.5rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #f2f5fb; }
.hero {
  padding: 1.35rem 1.6rem; border-radius: 16px; color: white;
  background: linear-gradient(115deg,#102344,#315fbd);
  margin-bottom: 1rem;
}
.hero h1 { color:white; margin:0; font-size:2rem; }
.hero p { color:#e5edff; margin:.35rem 0 0 0; }
.kpi {
  background:#fff; border:1px solid #e5eaf2; border-radius:14px;
  padding:1rem 1.1rem; min-height:108px;
}
.kpi-label { color:#65748b; font-size:.86rem; }
.kpi-value { color:#102344; font-size:1.8rem; font-weight:750; }
.small-note { color:#65748b; font-size:.82rem; }
div[data-testid="stMetric"] {
  background:#fff; border:1px solid #e5eaf2; padding:14px;
  border-radius:12px;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------ DATABASE ------------------------------

def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init_db() -> None:
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            department TEXT NOT NULL,
            location TEXT DEFAULT '',
            employment_type TEXT DEFAULT 'Full-time',
            experience TEXT DEFAULT '',
            description TEXT NOT NULL,
            required_skills TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT DEFAULT '',
            resume_path TEXT NOT NULL,
            resume_hash TEXT NOT NULL UNIQUE,
            resume_text TEXT NOT NULL,
            extracted_skills TEXT DEFAULT '',
            uploaded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER NOT NULL,
            job_id INTEGER NOT NULL,
            match_score REAL NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'New',
            applied_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(candidate_id, job_id),
            FOREIGN KEY(candidate_id) REFERENCES candidates(id),
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        );
        """)
        con.commit()


def query_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    with db() as con:
        return pd.read_sql_query(sql, con, params=params)


def job_options() -> dict:
    jobs = query_df("SELECT id, title, department FROM jobs WHERE is_active=1 ORDER BY id DESC")
    return {
        f'{r.id} | {r.title} ({r.department})': int(r.id)
        for r in jobs.itertuples()
    }


def candidate_options() -> dict:
    people = query_df("SELECT id, full_name, email FROM candidates ORDER BY id DESC")
    return {
        f'{r.id} | {r.full_name} — {r.email}': int(r.id)
        for r in people.itertuples()
    }


def application_report() -> pd.DataFrame:
    return query_df("""
        SELECT a.id AS application_id, c.full_name AS candidate,
               c.email, j.title AS job_title, j.department,
               ROUND(a.match_score, 1) AS match_score,
               a.status, a.applied_at, a.updated_at
        FROM applications a
        JOIN candidates c ON c.id=a.candidate_id
        JOIN jobs j ON j.id=a.job_id
        ORDER BY a.updated_at DESC
    """)


init_db()


# ------------------------------ RESUME PARSING ------------------------------

def extract_text(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF, DOCX and TXT files are supported.")

    raw = uploaded_file.getvalue()
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Resume file must be smaller than 8 MB.")

    if suffix == ".txt":
        return raw.decode("utf-8", errors="ignore")

    if suffix == ".pdf":
        import fitz
        doc = fitz.open(stream=raw, filetype="pdf")
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()

    if suffix == ".docx":
        from docx import Document
        import io
        document = Document(io.BytesIO(raw))
        return "\n".join(p.text for p in document.paragraphs)

    return ""


SKILL_TERMS = [
    "python", "java", "c++", "sql", "mysql", "postgresql", "mongodb",
    "django", "flask", "fastapi", "streamlit", "react", "javascript",
    "typescript", "html", "css", "bootstrap", "rest api", "git", "github",
    "docker", "kubernetes", "aws", "azure", "machine learning",
    "deep learning", "nlp", "scikit-learn", "pandas", "numpy",
    "power bi", "tableau", "excel", "tensorflow", "pytorch",
    "communication", "problem solving", "data analysis"
]


def find_skills(text: str) -> list[str]:
    lower = text.lower()
    found = []
    for skill in SKILL_TERMS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, lower):
            found.append(skill)
    return found


def save_candidate(name: str, email: str, phone: str, uploaded_file) -> tuple[bool, str]:
    if not name.strip() or not email.strip() or "@" not in email:
        return False, "Enter a candidate name and a valid email address."
    if uploaded_file is None:
        return False, "Please upload a resume."

    raw = uploaded_file.getvalue()
    digest = hashlib.sha256(raw).hexdigest()

    with db() as con:
        existing = con.execute(
            "SELECT id FROM candidates WHERE resume_hash=?", (digest,)
        ).fetchone()
        if existing:
            return False, f"This resume is already stored (candidate ID {existing['id']})."

    try:
        text = extract_text(uploaded_file)
    except Exception as exc:
        return False, f"Could not read resume: {exc}"

    if len(text.strip()) < 30:
        return False, "Very little text was extracted. Try a text-based PDF, DOCX or TXT file."

    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(uploaded_file.name).stem)[:45]
    stored_name = f"{datetime.now():%Y%m%d_%H%M%S}_{digest[:10]}_{safe_name}{Path(uploaded_file.name).suffix.lower()}"
    destination = UPLOAD_DIR / stored_name
    destination.write_bytes(raw)

    skills = ", ".join(find_skills(text))
    try:
        with db() as con:
            con.execute("""
                INSERT INTO candidates
                (full_name,email,phone,resume_path,resume_hash,resume_text,extracted_skills,uploaded_at)
                VALUES (?,?,?,?,?,?,?,?)
            """, (
                name.strip(), email.strip().lower(), phone.strip(),
                str(destination), digest, text, skills,
                datetime.now().isoformat(timespec="seconds")
            ))
            con.commit()
        return True, "Candidate and resume saved successfully."
    except sqlite3.IntegrityError:
        destination.unlink(missing_ok=True)
        return False, "This resume already exists."


# ------------------------------ ML MATCHING ------------------------------

def calculate_match(job_id: int) -> tuple[str, pd.DataFrame]:
    with db() as con:
        job = con.execute(
            "SELECT * FROM jobs WHERE id=? AND is_active=1", (job_id,)
        ).fetchone()
        candidates = con.execute(
            "SELECT id, resume_text FROM candidates ORDER BY id"
        ).fetchall()

    if not job:
        return "The selected job could not be found or is inactive.", pd.DataFrame()
    if not candidates:
        return "Upload candidate resumes before running matching.", pd.DataFrame()

    job_text = " ".join([
        job["title"] or "", job["department"] or "",
        job["description"] or "", job["required_skills"] or ""
    ])
    docs = [job_text] + [r["resume_text"] or "" for r in candidates]

    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
        matrix = vectorizer.fit_transform(docs)
        scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        return "Not enough readable text to calculate similarity.", pd.DataFrame()

    now = datetime.now().isoformat(timespec="seconds")
    with db() as con:
        for person, score in zip(candidates, scores):
            percent = round(float(score) * 100, 2)
            con.execute("""
                INSERT INTO applications
                    (candidate_id,job_id,match_score,status,applied_at,updated_at)
                VALUES (?,?,?,'Under Review',?,?)
                ON CONFLICT(candidate_id,job_id)
                DO UPDATE SET match_score=excluded.match_score,
                              updated_at=excluded.updated_at
            """, (person["id"], job_id, percent, now, now))
        con.commit()

    results = query_df("""
        SELECT c.full_name AS candidate, c.email,
               ROUND(a.match_score,1) AS similarity_score,
               c.extracted_skills, a.status
        FROM applications a
        JOIN candidates c ON c.id=a.candidate_id
        WHERE a.job_id=?
        ORDER BY a.match_score DESC
    """, (job_id,))
    return "Matching complete. Scores are text similarity indicators, not hiring recommendations.", results


# ------------------------------ UI HELPERS ------------------------------

def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )


def metrics() -> tuple[int, int, int, int]:
    with db() as con:
        jobs = con.execute("SELECT COUNT(*) FROM jobs WHERE is_active=1").fetchone()[0]
        candidates = con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        applications = con.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        interviews = con.execute(
            "SELECT COUNT(*) FROM applications WHERE status='Interview'"
        ).fetchone()[0]
    return jobs, candidates, applications, interviews


# ------------------------------ SIDEBAR ------------------------------

with st.sidebar:
    st.markdown("## 👥 SmartHire AI")
    st.caption("Recruitment Intelligence Platform")
    page = st.radio(
        "WORKSPACE",
        ["Dashboard", "Jobs", "Candidates", "AI Matching", "Applications"],
        label_visibility="visible"
    )
    st.divider()
    st.caption("Prototype • SQLite • TF-IDF")
    st.caption("Use fictional/sample candidate data for demonstrations.")


# ------------------------------ DASHBOARD ------------------------------

if page == "Dashboard":
    page_header("Recruitment Dashboard", "A single workspace for jobs, candidates and hiring pipeline.")
    jobs_count, candidate_count, application_count, interview_count = metrics()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active jobs", jobs_count)
    c2.metric("Candidates", candidate_count)
    c3.metric("Applications", application_count)
    c4.metric("Interviews", interview_count)

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Application pipeline")
        apps = query_df("SELECT status, COUNT(*) AS total FROM applications GROUP BY status")
        if apps.empty:
            st.info("No applications yet. Add a job and upload candidate resumes to get started.")
        else:
            st.bar_chart(apps.set_index("status"))
    with right:
        st.subheader("Latest jobs")
        recent_jobs = query_df("""
            SELECT title, department, location, created_at
            FROM jobs WHERE is_active=1 ORDER BY id DESC LIMIT 8
        """)
        st.dataframe(recent_jobs, use_container_width=True, hide_index=True)

    st.subheader("Recent applications")
    st.dataframe(application_report().head(10), use_container_width=True, hide_index=True)


# ------------------------------ JOBS ------------------------------

elif page == "Jobs":
    page_header("Job Management", "Create, review and manage open positions.")
    with st.expander("＋ Create a new job", expanded=True):
        with st.form("create_job_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            title = col1.text_input("Job title *", placeholder="Python Developer")
            department = col2.text_input("Department *", placeholder="Software Engineering")
            location = col1.text_input("Location", placeholder="Chennai / Hybrid")
            employment = col2.selectbox("Employment type", ["Full-time", "Part-time", "Contract", "Internship"])
            experience = col1.text_input("Experience", placeholder="0–2 years")
            skills = col2.text_input("Required skills", placeholder="Python, Django, SQL, REST API")
            description = st.text_area("Job description *", height=180)
            submitted = st.form_submit_button("Publish job", type="primary", use_container_width=True)

        if submitted:
            if not title.strip() or not department.strip() or not description.strip():
                st.error("Job title, department and description are required.")
            else:
                with db() as con:
                    con.execute("""
                        INSERT INTO jobs
                        (title,department,location,employment_type,experience,description,required_skills,created_at)
                        VALUES (?,?,?,?,?,?,?,?)
                    """, (
                        title.strip(), department.strip(), location.strip(),
                        employment, experience.strip(), description.strip(),
                        skills.strip(), datetime.now().isoformat(timespec="seconds")
                    ))
                    con.commit()
                st.success("Job published.")
                st.rerun()

    st.subheader("Open positions")
    jobs_df = query_df("""
        SELECT id, title, department, location, employment_type, experience, created_at
        FROM jobs WHERE is_active=1 ORDER BY id DESC
    """)
    st.dataframe(jobs_df, use_container_width=True, hide_index=True)

    if not jobs_df.empty:
        selected_job = st.selectbox(
            "Close a position",
            options=jobs_df["id"].tolist(),
            format_func=lambda x: f"#{x} — {jobs_df.loc[jobs_df.id == x, 'title'].iloc[0]}"
        )
        if st.button("Close selected job"):
            with db() as con:
                con.execute("UPDATE jobs SET is_active=0 WHERE id=?", (int(selected_job),))
                con.commit()
            st.success("Position closed.")
            st.rerun()


# ------------------------------ CANDIDATES ------------------------------

elif page == "Candidates":
    page_header("Candidate Management", "Register candidates and securely store resume files for this demo.")
    with st.form("candidate_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        name = col1.text_input("Candidate full name *")
        email = col2.text_input("Email address *")
        phone = col1.text_input("Phone (optional)")
        resume = st.file_uploader("Resume (PDF, DOCX or TXT; max 8 MB) *", type=["pdf", "docx", "txt"])
        submitted = st.form_submit_button("Save candidate", type="primary", use_container_width=True)

    if submitted:
        ok, message = save_candidate(name, email, phone, resume)
        (st.success if ok else st.error)(message)

    st.subheader("Candidate directory")
    people = query_df("""
        SELECT id, full_name, email, phone, extracted_skills, uploaded_at
        FROM candidates ORDER BY id DESC
    """)
    st.dataframe(people, use_container_width=True, hide_index=True)

    if not people.empty:
        st.download_button(
            "Export candidate directory (CSV)",
            data=people.to_csv(index=False).encode("utf-8"),
            file_name="smarthire_candidates.csv",
            mime="text/csv"
        )


# ------------------------------ AI MATCHING ------------------------------

elif page == "AI Matching":
    page_header("AI Resume Matching", "Compare job requirements with resume text using TF-IDF and cosine similarity.")
    options = job_options()
    if not options:
        st.warning("Create an active job first.")
    else:
        selected_label = st.selectbox("Choose a job", list(options.keys()))
        st.info("The model measures textual similarity between the job description and resume. It does not assess a person's ability, fairness or overall suitability.")
        if st.button("Run matching", type="primary", use_container_width=True):
            with st.spinner("Calculating resume similarity..."):
                message, result = calculate_match(options[selected_label])
            st.success(message) if not result.empty else st.warning(message)
            if not result.empty:
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download matching results",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="smarthire_matching_results.csv",
                    mime="text/csv"
                )


# ------------------------------ APPLICATIONS ------------------------------

elif page == "Applications":
    page_header("Application Tracking", "Review applications and maintain the recruitment pipeline.")
    report = application_report()
    if report.empty:
        st.info("No applications found. Run AI Matching to create application records.")
    else:
        st.dataframe(report, use_container_width=True, hide_index=True)

        st.subheader("Update application status")
        app_ids = report["application_id"].astype(int).tolist()
        app_id = st.selectbox("Application", app_ids)
        new_status = st.selectbox("New status", STATUSES)
        if st.button("Update status", type="primary"):
            with db() as con:
                con.execute("""
                    UPDATE applications SET status=?, updated_at=? WHERE id=?
                """, (new_status, datetime.now().isoformat(timespec="seconds"), int(app_id)))
                con.commit()
            st.success("Application status updated.")
            st.rerun()

        st.download_button(
            "Export applications (CSV)",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="smarthire_applications.csv",
            mime="text/csv"
        )

st.divider()
st.markdown(
    '<p class="small-note">SmartHire AI • Portfolio prototype • Human review is required for all recruitment decisions.</p>',
    unsafe_allow_html=True
)
