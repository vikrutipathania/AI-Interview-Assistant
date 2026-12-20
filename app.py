import io
import re
import pandas as pd
import speech_recognition as sr
import streamlit as st
import torch
from gtts import gTTS
from PyPDF2 import PdfReader

# ReportLab & NLP Libraries
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from sentence_transformers import SentenceTransformer, util

# Torch CPU Speed Optimization
torch.set_num_threads(4)

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AI Interview Assistant", page_icon="💖", layout="wide"
)

# --- CUSTOM CSS FOR AESTHETIC PASTEL PINK THEME ---
st.markdown(
    """
<style>
    /* Soft Pastel Pink Main Background */
    .stApp {
        background: linear-gradient(135deg, #fff0f5 0%, #fce4ec 50%, #f8bbd0 100%);
        color: #4a154b;
        font-family: 'Poppins', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Elegant Rose Header Card */
    .header-box {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(10px);
        padding: 24px;
        border-radius: 20px;
        border: 1px solid #f8bbd0;
        box-shadow: 0 8px 20px rgba(244, 143, 177, 0.2);
        text-align: center;
        margin-bottom: 25px;
    }
    
    /* Soft Aesthetic White Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(8px);
        padding: 24px;
        border-radius: 18px;
        border: 1px solid #f48fb1;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(240, 98, 146, 0.1);
    }
    
    /* Pretty Pink Badges */
    .badge {
        background: #f8bbd0;
        color: #880e4f;
        padding: 6px 14px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 10px;
        border: 1px solid #f48fb1;
    }
    
    /* Gradient Pink/Rose Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #ec407a 0%, #d81b60 100%);
        color: #ffffff;
        font-weight: 600;
        border-radius: 12px;
        border: none;
        padding: 12px 26px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(236, 64, 122, 0.3);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #d81b60 0%, #c2185b 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(216, 27, 96, 0.4);
        color: #ffffff;
    }
    
    /* Aesthetic Input Text Boxes */
    div[data-baseweb="input"] > div {
        background-color: #fff;
        border-radius: 10px;
        border: 1px solid #f48fb1;
    }
    
    /* Minimal Metric Container */
    .metric-card {
        background: #ffffff;
        border: 1px solid #f8bbd0;
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(244, 143, 177, 0.15);
    }
</style>
""",
    unsafe_allow_html=True,
)


# --- LOAD NLP MODEL ---
@st.cache_resource
def load_nlp_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_nlp_model()


# --- TEXT TO SPEECH FUNCTION ---
def text_to_speech(text):
    # Remove prefix tags like [PYTHON] before speaking
    clean_text = re.sub(r"\[.*?\]", "", text).strip()
    tts = gTTS(text=clean_text, lang="en", slow=False)
    fp = io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp


# --- QUESTION BANK ---
SKILLS_DB = {
    "python": [
        {
            "question": "What are decorators in Python?",
            "ideal_answer": "Decorators are functions that modify the behavior of another function without directly changing its source code.",
        },
        {
            "question": "Explain memory management in Python.",
            "ideal_answer": "Python manages memory automatically using a private heap space, garbage collection, and reference counting.",
        },
    ],
    "machine learning": [
        {
            "question": "What is Overfitting and how to avoid it?",
            "ideal_answer": "Overfitting happens when a model learns training data noise too well, leading to poor generalization on unseen data. It is avoided using regularization, cross-validation, or dropout.",
        }
    ],
    "sql": [
        {
            "question": "Difference between WHERE and HAVING clauses?",
            "ideal_answer": "WHERE filters individual table rows before grouping, while HAVING filters aggregated group results after GROUP BY.",
        }
    ],
}

DEFAULT_QUESTIONS = [
    {
        "question": "What is Machine Learning?",
        "ideal_answer": "Machine learning is a branch of artificial intelligence focused on building applications that learn from data and improve accuracy over time.",
    }
]


# --- HELPER FUNCTIONS ---
def extract_skills_from_text(text):
    text_lower = text.lower()
    detected = set()
    for skill in SKILLS_DB.keys():
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            detected.add(skill)
    return list(detected)


def calculate_nlp_similarity(user_ans, ideal_ans):
    if not user_ans.strip():
        return 0.0
    emb1 = model.encode(user_ans, convert_to_tensor=True)
    emb2 = model.encode(ideal_ans, convert_to_tensor=True)
    similarity = util.cos_sim(emb1, emb2).item()
    return max(0.0, float(similarity))


def transcribe_audio_file(audio_file_bytes):
    recognizer = sr.Recognizer()
    try:
        audio_file = io.BytesIO(audio_file_bytes)
        with sr.AudioFile(audio_file) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            return text
    except Exception:
        return ""


def generate_pdf_report(
    name, role, total_score, max_score, detailed_results
):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Heading1"], fontSize=18, leading=22
    )
    normal_style = styles["Normal"]

    story.append(
        Paragraph("<b>AI Interview Performance Report</b>", title_style)
    )
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"<b>Candidate Name:</b> {name}", normal_style))
    story.append(Paragraph(f"<b>Target Role:</b> {role}", normal_style))
    story.append(
        Paragraph(
            f"<b>Total AI Score:</b> {total_score} / {max_score}",
            normal_style,
        )
    )
    story.append(Spacer(1, 15))

    for item in detailed_results:
        story.append(
            Paragraph(f"<b>Question:</b> {item['question']}", normal_style)
        )
        story.append(
            Paragraph(
                f"<b>NLP Score:</b> {item['score']} / 10", normal_style
            )
        )
        story.append(
            Paragraph(
                f"<b>Your Answer:</b> {item['user_ans']}", normal_style
            )
        )
        story.append(Spacer(1, 10))

    doc.build(story)
    buffer.seek(0)
    return buffer


# --- SESSION STATES ---
if "started" not in st.session_state:
    st.session_state.started = False
if "current_question" not in st.session_state:
    st.session_state.current_question = 0
if "score" not in st.session_state:
    st.session_state.score = 0.0
if "question_scores" not in st.session_state:
    st.session_state.question_scores = []
if "user_answers" not in st.session_state:
    st.session_state.user_answers = []
if "detected_skills" not in st.session_state:
    st.session_state.detected_skills = []
if "interview_questions" not in st.session_state:
    st.session_state.interview_questions = []

# --- APP HEADER ---
st.markdown(
    """
    <div class="header-box">
        <h1 style="color: #880e4f; margin: 0; font-size: 2.3rem;">✨ AI Interview Assistant ✨</h1>
        <p style="color: #ad1457; margin-top: 8px; font-size: 1.05rem; font-weight: 500;">Voice-Enabled • Smart Resume Parsing • Semantic NLP Evaluation</p>
    </div>
""",
    unsafe_allow_html=True,
)

# --- SETUP / LANDING SCREEN ---
if not st.session_state.started:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown(
            """
            <div class="glass-card">
                <h3 style="color: #880e4f; margin-bottom: 15px;">🌸 Candidate Information</h3>
            """,
            unsafe_allow_html=True,
        )
        name = st.text_input("Full Name", placeholder="e.g. Ananya Sharma")
        role = st.selectbox(
            "Target Job Role",
            [
                "AIML Engineer",
                "Data Analyst",
                "Software Engineer",
                "Python Developer",
            ],
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            """
            <div class="glass-card">
                <h3 style="color: #880e4f; margin-bottom: 15px;">📄 Resume Parsing</h3>
            """,
            unsafe_allow_html=True,
        )
        uploaded_resume = st.file_uploader(
            "Upload Resume (PDF)", type=["pdf"]
        )

        detected_skills = []
        if uploaded_resume:
            reader = PdfReader(uploaded_resume)
            resume_text = ""
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    resume_text += text

            detected_skills = extract_skills_from_text(resume_text)
            st.session_state.detected_skills = detected_skills

            st.success("💖 Resume Successfully Parsed!")
            if detected_skills:
                st.write("**Detected Skills:**")
                for s in detected_skills:
                    st.markdown(
                        f"<span class='badge'>✨ {s.upper()}</span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info(
                    "No specific skill keywords detected. Default question pool loaded."
                )

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    center_col = st.columns([1, 2, 1])
    with center_col[1]:
        if st.button("🌷 Start Interview Session", use_container_width=True):
            if name:
                st.session_state.started = True
                st.session_state.name = name
                st.session_state.role = role

                selected_q = []
                for skill in st.session_state.detected_skills:
                    for q_item in SKILLS_DB.get(skill, []):
                        selected_q.append(
                            {
                                "question": f"[{skill.upper()}] {q_item['question']}",
                                "ideal_answer": q_item["ideal_answer"],
                            }
                        )

                if not selected_q:
                    selected_q = DEFAULT_QUESTIONS

                st.session_state.interview_questions = selected_q[:5]
                st.rerun()
            else:
                st.warning("Please enter your name to continue.")

# --- INTERVIEW SCREEN ---
else:
    questions = st.session_state.interview_questions
    current_idx = st.session_state.current_question

    # Top Candidate Details Card
    st.markdown(
        f"""
        <div class="glass-card" style="padding: 15px 24px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="color: #ad1457; font-size: 0.9rem;">Candidate:</span> 
                    <strong style="color: #880e4f; font-size: 1.1rem;">{st.session_state.name}</strong>
                </div>
                <div>
                    <span style="color: #ad1457; font-size: 0.9rem;">Target Role:</span> 
                    <strong style="color: #880e4f; font-size: 1.1rem;">{st.session_state.role}</strong>
                </div>
                <div>
                    <span style="color: #ad1457; font-size: 0.9rem;">Progress:</span> 
                    <strong style="color: #d81b60; font-size: 1.1rem;">{current_idx} / {len(questions)} Questions</strong>
                </div>
            </div>
        </div>
    """,
        unsafe_allow_html=True,
    )

    st.progress(current_idx / len(questions))

    if current_idx < len(questions):
        q = questions[current_idx]

        st.markdown(
            f"""
            <div class="glass-card">
                <span class="badge">Question {current_idx + 1} of {len(questions)}</span>
                <h2 style="color: #880e4f; font-size: 1.4rem; margin-top: 10px;">{q['question']}</h2>
            </div>
        """,
            unsafe_allow_html=True,
        )

        # --- AI VOICE SPEECH SYNTHESIS ---
        audio_stream = text_to_speech(q["question"])
        st.audio(audio_stream, format="audio/mp3", autoplay=True)

        col_left, col_right = st.columns([1, 1], gap="medium")

        with col_left:
            st.markdown(
                """
                <div class="metric-card">
                    <h4 style="color: #880e4f; margin-bottom: 10px;">🎙️ Voice Input</h4>
                """,
                unsafe_allow_html=True,
            )
            audio_input = st.audio_input(
                "Click microphone to record voice", key=f"rec_{current_idx}"
            )

            transcribed_text = ""
            if audio_input:
                audio_bytes = audio_input.read()
                transcribed_text = transcribe_audio_file(audio_bytes)
                if transcribed_text:
                    st.success(
                        f"**Recognized Speech:** {transcribed_text}"
                    )
                else:
                    st.warning("Speech unreadable or empty. Try again or type.")

            st.markdown("</div>", unsafe_allow_html=True)

        with col_right:
            st.markdown(
                """
                <div class="metric-card">
                    <h4 style="color: #880e4f; margin-bottom: 10px;">⌨️ Text Response Box</h4>
                """,
                unsafe_allow_html=True,
            )
            final_answer = st.text_area(
                "Final Submission Box",
                value=transcribed_text,
                height=140,
                key=f"ans_{current_idx}",
                placeholder="Type your answer here or record via voice input...",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Submit & Next Question ➔", use_container_width=True):
            with st.spinner("AI Evaluating Semantic Similarity..."):
                similarity = calculate_nlp_similarity(
                    final_answer, q["ideal_answer"]
                )
                q_score = round(similarity * 10, 1)

                st.session_state.user_answers.append(final_answer)
                st.session_state.question_scores.append(q_score)
                st.session_state.score += q_score
                st.session_state.current_question += 1
                st.rerun()

    # --- RESULT SCREEN ---
    else:
        max_marks = len(questions) * 10
        final_score = round(st.session_state.score, 1)
        percentage = round((final_score / max_marks) * 100, 1)

        st.markdown(
            """
            <div class="glass-card" style="text-align: center;">
                <h1 style="color: #d81b60; margin-bottom: 5px;">🎉 Interview Completed!</h1>
                <p style="color: #ad1457;">Semantic Evaluation via Sentence Transformers</p>
            </div>
        """,
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns([1, 2, 2])
        with col2:
            st.metric(
                label="Total AI Score", value=f"{final_score} / {max_marks}"
            )
        with col3:
            st.metric(label="Accuracy Percentage", value=f"{percentage}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("📊 Performance Breakdown")

        chart_data = pd.DataFrame(
            {
                "Question": [
                    f"Q{i+1}"
                    for i in range(len(st.session_state.question_scores))
                ],
                "NLP Score (Max 10)": st.session_state.question_scores,
            }
        )
        st.bar_chart(chart_data.set_index("Question"))

        detailed_results = [
            {
                "question": questions[i]["question"],
                "score": st.session_state.question_scores[i],
                "user_ans": st.session_state.user_answers[i],
            }
            for i in range(len(questions))
        ]

        pdf_file = generate_pdf_report(
            st.session_state.name,
            st.session_state.role,
            final_score,
            max_marks,
            detailed_results,
        )

        c1, c2 = st.columns([1, 1])
        with c1:
            st.download_button(
                "📥 Download Performance PDF Report",
                pdf_file,
                f"{st.session_state.name}_Report.pdf",
                "application/pdf",
                use_container_width=True,
            )
        with c2:
            if st.button("🔄 Start New Interview", use_container_width=True):
                st.session_state.started = False
                st.session_state.current_question = 0
                st.session_state.score = 0.0
                st.session_state.question_scores = []
                st.session_state.user_answers = []
                st.session_state.detected_skills = []
                st.session_state.interview_questions = []
                st.rerun()