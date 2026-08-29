import json
import re

import streamlit as st
import pymupdf

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from groq import Groq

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
# 3. GROQ CLIENT
# ============================================================

client = Groq()


# ============================================================
# 4. QUIZ JSON SCHEMA
# ============================================================

QUIZ_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string"
                    },
                    "options": {
                        "type": "object",
                        "properties": {
                            "A": {"type": "string"},
                            "B": {"type": "string"},
                            "C": {"type": "string"},
                            "D": {"type": "string"}
                        },
                        "required": [
                            "A",
                            "B",
                            "C",
                            "D"
                        ],
                        "additionalProperties": False
                    },
                    "answer": {
                        "type": "string",
                        "enum": [
                            "A",
                            "B",
                            "C",
                            "D"
                        ]
                    },
                    "explanation": {
                        "type": "string"
                    }
                },
                "required": [
                    "question",
                    "options",
                    "answer",
                    "explanation"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": [
        "questions"
    ],
    "additionalProperties": False
}


# ============================================================
# 5. EXTRACT PDF TEXT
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
# 6. CLEAN TEXT
# ============================================================

def clean_text(text):

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ============================================================
# 7. CHUNK TEXT
# ============================================================

def create_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_text(text)


# ============================================================
# 8. CREATE EMBEDDINGS
# ============================================================

@st.cache_resource
def create_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ============================================================
# 9. CREATE VECTOR STORE
# ============================================================

def create_vector_store(
    chunks,
    embeddings
):

    return Chroma.from_texts(
        texts=chunks,
        embedding=embeddings
    )


# ============================================================
# 10. CREATE RETRIEVER
# ============================================================

def create_retriever(
    vector_store,
    num_questions
):

    k = min(
        max(num_questions, 3),
        10
    )

    return vector_store.as_retriever(
        search_kwargs={
            "k": k
        }
    )


# ============================================================
# 11. GENERATE ONE BATCH
# ============================================================

def generate_batch(
    context,
    batch_size
):

    prompt = f"""
You are a quiz generator.

Use ONLY the information provided in the PDF context.

PDF CONTEXT:
{context}

Generate EXACTLY {batch_size} multiple-choice questions.

Rules:

1. Generate exactly {batch_size} questions.
2. Every question must be based ONLY on the PDF.
3. Do not invent information.
4. Every question must have exactly four options:
   A, B, C and D.
5. There must be exactly one correct answer.
6. The answer must be A, B, C or D.
7. Give a short explanation.
8. Do not repeat questions.
9. Return only the requested JSON structure.
"""

    response = client.chat.completions.create(

        model="openai/gpt-oss-20b",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0,

        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "quiz",
                "strict": True,
                "schema": QUIZ_SCHEMA
            }
        }
    )

    content = response.choices[0].message.content

    data = json.loads(content)

    quiz = Quiz.model_validate(data)

    if len(quiz.questions) != batch_size:

        raise ValueError(
            f"Expected {batch_size} questions, "
            f"but generated "
            f"{len(quiz.questions)}."
        )

    return quiz.questions


# ============================================================
# 12. GENERATE COMPLETE QUIZ
# ============================================================

def generate_quiz(
    context,
    num_questions
):

    all_questions = []

    remaining = num_questions

    while remaining > 0:

        batch_size = min(
            5,
            remaining
        )

        questions = generate_batch(
            context,
            batch_size
        )

        all_questions.extend(
            questions
        )

        remaining -= batch_size

    # Final exact count check

    if len(all_questions) != num_questions:

        raise ValueError(
            f"Expected {num_questions} questions, "
            f"but generated "
            f"{len(all_questions)}."
        )

    return Quiz(
        questions=all_questions
    )


# ============================================================
# 13. VALIDATE QUIZ
# ============================================================

def validate_quiz(
    quiz,
    expected_count
):

    if not quiz.questions:

        return (
            False,
            "No questions were generated."
        )

    if len(quiz.questions) != expected_count:

        return (
            False,
            f"Expected {expected_count} questions "
            f"but generated "
            f"{len(quiz.questions)}."
        )

    required_options = {
        "A",
        "B",
        "C",
        "D"
    }

    for q in quiz.questions:

        if not q.question.strip():

            return (
                False,
                "A question is empty."
            )

        if set(q.options.keys()) != required_options:

            return (
                False,
                "Options must contain A, B, C and D."
            )

        if len(q.options) != 4:

            return (
                False,
                "Each question must have 4 options."
            )

        if q.answer not in q.options:

            return (
                False,
                "The correct answer is invalid."
            )

        if not q.explanation.strip():

            return (
                False,
                "An explanation is empty."
            )

    return (
        True,
        "Quiz is valid."
    )


# ============================================================
# 14. CALCULATE SCORE
# ============================================================

def calculate_score(
    quiz,
    student_answers
):

    score = 0

    for q, student_answer in zip(
        quiz.questions,
        student_answers
    ):

        if student_answer == q.answer:

            score += 1

    total = len(
        quiz.questions
    )

    percentage = 0

    if total > 0:

        percentage = (
            score / total
        ) * 100

    return (
        score,
        total,
        percentage
    )


# ============================================================
# 15. STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="PDF Quiz Generator",
    page_icon="📝"
)


# ============================================================
# 16. TITLE
# ============================================================

st.title(
    "PDF Quiz Generator"
)

st.write(
    "Upload a PDF, generate a quiz from its content, "
    "and test your knowledge."
)


# ============================================================
# 17. PDF UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# ============================================================
# 18. PROCESS PDF
# ============================================================

if uploaded_file is not None:

    file_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get(
        "file_id"
    ) != file_id:

        st.session_state.quiz = None

        st.session_state.submitted = False

        st.session_state.student_answers = []

        with st.spinner(
            "Extracting PDF text..."
        ):

            text = extract_text(
                uploaded_file
            )

        if not text.strip():

            st.error(
                "No readable text was found "
                "in the PDF."
            )

        else:

            with st.spinner(
                "Cleaning and chunking text..."
            ):

                clean = clean_text(
                    text
                )

                chunks = create_chunks(
                    clean
                )

            st.session_state.file_id = (
                file_id
            )

            st.session_state.chunks = (
                chunks
            )

            st.success(
                f"PDF processed successfully — "
                f"{len(chunks)} chunks created."
            )


# ============================================================
# 19. QUESTION COUNT
# ============================================================

if (
    uploaded_file is not None
    and "chunks" in st.session_state
):

    num_questions = st.number_input(
        "Number of questions",
        min_value=10,
        max_value=20,
        value=10,
        step=1
    )
     if num_questions < 10:
        st.error("Minimum 10 questions are required.")
        st.stop()
    if num_questions > 20:
        st.error("Enter less than 20")
        st.stop()
    # ========================================================
    # 20. GENERATE QUIZ
    # ========================================================

    if st.button(
        "Generate Quiz"
    ):

        try:

            number = int(
                num_questions
            )

            with st.spinner(
                "Creating embeddings..."
            ):

                embeddings = (
                    create_embeddings()
                )


            with st.spinner(
                "Creating vector store..."
            ):

                vector_store = (
                    create_vector_store(
                        st.session_state.chunks,
                        embeddings
                    )
                )


            retriever = create_retriever(
                vector_store,
                number
            )


            docs = retriever.invoke(
                "Important concepts, facts, "
                "definitions, examples and "
                "information from this PDF"
            )


            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )


            with st.spinner(
                f"Generating exactly {number} questions..."
            ):

                quiz = generate_quiz(
                    context,
                    number
                )


            valid, message = (
                validate_quiz(
                    quiz,
                    number
                )
            )


            if valid:

                st.session_state.quiz = quiz

                st.session_state.submitted = False

                st.session_state.student_answers = []

                st.success(
                    f"Exactly {number} questions "
                    "generated successfully!"
                )

            else:

                st.error(
                    f"Quiz validation failed: "
                    f"{message}"
                )


        except Exception as e:

            st.error(
                "Quiz generation failed."
            )

            st.warning(
                "Please try again."
            )

            st.exception(e)


# ============================================================
# 21. DISPLAY QUIZ
# ============================================================

if st.session_state.get(
    "quiz"
) is not None:

    quiz = st.session_state.quiz

    st.divider()

    st.header(
        "Quiz"
    )


    for i, q in enumerate(
        quiz.questions
    ):

        st.subheader(
            f"Question {i + 1}"
        )

        st.write(
            q.question
        )

        st.radio(
            "Choose your answer:",

            options=list(
                q.options.keys()
            ),

            format_func=lambda option, q=q:
                f"{option}. "
                f"{q.options[option]}",

            key=f"question_{i}"
        )


    # ========================================================
    # 22. SUBMIT
    # ========================================================

    if st.button(
        "Submit Quiz"
    ):

        student_answers = []

        for i in range(
            len(quiz.questions)
        ):

            selected_answer = (
                st.session_state[
                    f"question_{i}"
                ]
            )

            student_answers.append(
                selected_answer
            )


        score, total, percentage = (
            calculate_score(
                quiz,
                student_answers
            )
        )


        st.session_state.submitted = True

        st.session_state.score = score

        st.session_state.total = total

        st.session_state.percentage = percentage

        st.session_state.student_answers = (
            student_answers
        )


# ============================================================
# 23. RESULT
# ============================================================

if (
    st.session_state.get(
        "submitted"
    )
    and st.session_state.get(
        "quiz"
    ) is not None
):

    quiz = st.session_state.quiz

    student_answers = (
        st.session_state.student_answers
    )

    st.divider()

    st.header(
        "Result"
    )


    score = st.session_state.score

    total = st.session_state.total

    percentage = st.session_state.percentage


    st.success(
        f"Score: {score}/{total}"
    )

    st.info(
        f"Percentage: {percentage:.2f}%"
    )


    st.subheader(
        "Answer Review"
    )


    for i, (
        q,
        student_answer
    ) in enumerate(
        zip(
            quiz.questions,
            student_answers
        )
    ):

        st.write(
            f"### Question {i + 1}"
        )

        st.write(
            q.question
        )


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
                f"Correct answer: "
                f"{q.answer}"
            )


        st.info(
            f"Explanation: "
            f"{q.explanation}"
        )


# ============================================================
# 24. RESET
# ============================================================

if st.button(
    "Generate New Quiz"
):

    st.session_state.quiz = None

    st.session_state.submitted = False

    st.session_state.student_answers = []

    st.rerun()