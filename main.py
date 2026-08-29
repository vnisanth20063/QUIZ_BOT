import os
import re

import streamlit as st
import pymupdf

from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. LOAD ENVIRONMENT
# ============================================================

load_dotenv()


# ============================================================
# 2. PYDANTIC STRUCTURE
# ============================================================

class Question(BaseModel):
    question: str
    options: dict[str, str]
    answer: str
    explanation: str


class Quiz(BaseModel):
    questions: list[Question]


# ============================================================
# 3. CREATE LLM
# ============================================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

structured_llm = llm.with_structured_output(Quiz)


# ============================================================
# 4. EXTRACT PDF TEXT
# ============================================================

def extract_text(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    full_text = ""

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as pdf:

        for page in pdf:
            full_text += page.get_text()

    return full_text


# ============================================================
# 5. CLEAN TEXT
# ============================================================

def clean_text(text):

    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# 6. CHUNK TEXT
# ============================================================

def create_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_text(text)


# ============================================================
# 7. CREATE EMBEDDINGS
# ============================================================

@st.cache_resource
def create_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ============================================================
# 8. CREATE CHROMA VECTOR STORE
# ============================================================

def create_vector_store(chunks, embeddings):

    return Chroma.from_texts(
        texts=chunks,
        embedding=embeddings
    )


# ============================================================
# 9. CREATE RETRIEVER
# ============================================================

def create_retriever(vector_store, num_questions):

    # More questions → retrieve more PDF chunks
    k = min(max(num_questions, 3), 10)

    return vector_store.as_retriever(
        search_kwargs={"k": k}
    )


# ============================================================
# 10. GENERATE QUIZ
# ============================================================

def generate_quiz(context, num_questions):

    prompt = f"""
You are a quiz generator.

Use ONLY the information provided in the PDF context below.

PDF CONTEXT:
{context}

Generate EXACTLY {num_questions} multiple-choice questions.

IMPORTANT RULES:

- Generate exactly {num_questions} questions.
- Do not generate fewer questions.
- Do not generate more questions.
- Each question must have exactly 4 options.
- Options must be A, B, C, and D.
- There must be exactly one correct answer.
- The answer must be A, B, C, or D.
- Give a short explanation for every question.
- Use only information supported by the PDF context.
- Do not invent facts.
- Make the questions clear and relevant.
"""

    return structured_llm.invoke(prompt)


# ============================================================
# 11. VALIDATE QUIZ
# ============================================================

def validate_quiz(quiz, expected_count):

    if not quiz.questions:
        return False, "No questions were generated."

    # Check exact number of questions
    if len(quiz.questions) != expected_count:

        return False, (
            f"Expected {expected_count} questions, "
            f"but AI generated {len(quiz.questions)}."
        )

    for q in quiz.questions:

        if not q.question.strip():
            return False, "A question is empty."

        if len(q.options) != 4:
            return False, (
                "A question does not have exactly "
                "4 options."
            )

        required_options = {"A", "B", "C", "D"}

        if set(q.options.keys()) != required_options:
            return False, (
                "Options must contain A, B, C and D."
            )

        if q.answer not in q.options:
            return False, (
                "The correct answer is not "
                "one of the options."
            )

        if not q.explanation.strip():
            return False, "An explanation is empty."

    return True, "Quiz is valid."


# ============================================================
# 12. CALCULATE SCORE
# ============================================================

def calculate_score(quiz, student_answers):

    score = 0

    for q, student_answer in zip(
        quiz.questions,
        student_answers
    ):

        if student_answer == q.answer:
            score += 1

    total = len(quiz.questions)

    percentage = 0

    if total > 0:
        percentage = (score / total) * 100

    return score, total, percentage


# ============================================================
# 13. STREAMLIT UI
# ============================================================

st.set_page_config(
    page_title="PDF Quiz Generator",
    page_icon="📝"
)

st.title("PDF Quiz Generator")

st.write(
    "Upload a PDF, generate a quiz from its content, "
    "and test your knowledge."
)


# ============================================================
# 14. PDF UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# ============================================================
# 15. PROCESS PDF
# ============================================================

if uploaded_file is not None:

    file_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("file_id") != file_id:

        st.session_state.quiz = None
        st.session_state.submitted = False
        st.session_state.student_answers = []

        with st.spinner("Extracting PDF text..."):

            text = extract_text(uploaded_file)

        if not text.strip():

            st.error(
                "No readable text was found in the PDF."
            )

        else:

            with st.spinner(
                "Cleaning and chunking text..."
            ):

                clean = clean_text(text)

                chunks = create_chunks(clean)

            st.session_state.file_id = file_id
            st.session_state.chunks = chunks

            st.success(
                f"PDF processed successfully — "
                f"{len(chunks)} chunks created."
            )


# ============================================================
# 16. GENERATE QUIZ
# ============================================================

if (
    uploaded_file is not None
    and "chunks" in st.session_state
):

    num_questions = st.number_input(
        "Number of questions",
        min_value=1,
        max_value=20,
        value=5,
        step=1
    )

    if st.button("Generate Quiz"):

        try:

            with st.spinner("Creating embeddings..."):

                embeddings = create_embeddings()

            with st.spinner("Creating vector store..."):

                vector_store = create_vector_store(
                    st.session_state.chunks,
                    embeddings
                )

            retriever = create_retriever(
                vector_store,
                int(num_questions)
            )

            docs = retriever.invoke(
                "Important concepts, facts, definitions, "
                "examples, and information from this PDF"
            )

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            with st.spinner(
                f"Generating {int(num_questions)} questions..."
            ):

                quiz = generate_quiz(
                    context,
                    int(num_questions)
                )

            valid, message = validate_quiz(
                quiz,
                int(num_questions)
            )

            if valid:

                st.session_state.quiz = quiz
                st.session_state.submitted = False
                st.session_state.student_answers = []

                st.success(
                    f"{int(num_questions)} questions "
                    "generated successfully!"
                )

            else:

                st.error(
                    f"Quiz validation failed: {message}"
                )

        except Exception as e:

            st.error(
                "Quiz generation failed."
            )

            st.info(
                "Try a smaller number of questions "
                "or generate the quiz again."
            )

            # Show error only when running locally
            if os.getenv("STREAMLIT_ENV") != "cloud":
                st.exception(e)


# ============================================================
# 17. DISPLAY QUIZ
# ============================================================

if st.session_state.get("quiz") is not None:

    quiz = st.session_state.quiz

    st.divider()

    st.header("Quiz")

    for i, q in enumerate(quiz.questions):

        st.subheader(
            f"Question {i + 1}"
        )

        st.write(q.question)

        st.radio(
            "Choose your answer:",
            options=list(q.options.keys()),
            format_func=lambda option, q=q:
                f"{option}. {q.options[option]}",
            key=f"question_{i}"
        )


    # ========================================================
    # 18. SUBMIT QUIZ
    # ========================================================

    if st.button("Submit Quiz"):

        student_answers = []

        for i, q in enumerate(quiz.questions):

            selected_answer = st.session_state[
                f"question_{i}"
            ]

            student_answers.append(
                selected_answer
            )

        score, total, percentage = calculate_score(
            quiz,
            student_answers
        )

        st.session_state.submitted = True
        st.session_state.score = score
        st.session_state.total = total
        st.session_state.percentage = percentage
        st.session_state.student_answers = student_answers


# ============================================================
# 19. SHOW RESULT
# ============================================================

if (
    st.session_state.get("submitted")
    and st.session_state.get("quiz") is not None
):

    quiz = st.session_state.quiz

    student_answers = (
        st.session_state.student_answers
    )

    st.divider()

    st.header("Result")

    score = st.session_state.score
    total = st.session_state.total
    percentage = st.session_state.percentage

    st.success(
        f"Score: {score}/{total}"
    )

    st.info(
        f"Percentage: {percentage:.2f}%"
    )

    st.subheader("Answer Review")

    for i, (q, student_answer) in enumerate(
        zip(
            quiz.questions,
            student_answers
        )
    ):

        st.write(
            f"### Question {i + 1}"
        )

        st.write(q.question)

        if student_answer == q.answer:

            st.success(
                f"Your answer: "
                f"{student_answer} — Correct"
            )

        else:

            st.error(
                f"Your answer: "
                f"{student_answer} — Wrong"
            )

            st.warning(
                f"Correct answer: {q.answer}"
            )

        st.info(
            f"Explanation: {q.explanation}"
        )


# ============================================================
# 20. RESET
# ============================================================

if st.button("Generate New Quiz"):

    st.session_state.quiz = None
    st.session_state.submitted = False
    st.session_state.student_answers = []

    st.rerun()