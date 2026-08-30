import json
import re

import streamlit as st
import pymupdf

from dotenv import load_dotenv
from groq import Groq

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. LOAD ENVIRONMENT
# ============================================================

load_dotenv()

client = Groq()


# ============================================================
# 2. PDF TEXT EXTRACTION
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
# 3. CLEAN TEXT
# ============================================================

def clean_text(text):

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ============================================================
# 4. CREATE CHUNKS
# ============================================================

def create_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_text(text)


# ============================================================
# 5. CREATE EMBEDDING MODEL
# ============================================================

@st.cache_resource
def create_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ============================================================
# 6. CREATE VECTOR STORE
# ============================================================

def create_vector_store(chunks, embeddings):

    return Chroma.from_texts(
        texts=chunks,
        embedding=embeddings
    )


# ============================================================
# 7. CREATE RETRIEVER
# ============================================================

def create_retriever(vector_store):

    return vector_store.as_retriever(
        search_kwargs={
            "k": 8
        }
    )


# ============================================================
# 8. RETRIEVE PDF CONTEXT
# ============================================================

def retrieve_context(retriever):

    docs = retriever.invoke(
        "Important concepts, facts, definitions, "
        "examples and information from the PDF"
    )

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    return context


# ============================================================
# 9. GENERATE QUIZ
# ============================================================

def generate_quiz(context, number_of_questions):

    prompt = f"""
You are a quiz generator.

Generate exactly {number_of_questions} multiple-choice questions
using ONLY the information present in the PDF context below.

PDF CONTEXT:
{context}

RULES:

1. Generate exactly {number_of_questions} questions.
2. Every question must be answerable from the PDF context.
3. Do not use outside knowledge.
4. Do not invent facts.
5. Each question must have exactly four options.
6. Options must be A, B, C and D.
7. There must be exactly one correct answer.
8. The answer must be A, B, C or D.
9. Give a short explanation based on the PDF.
10. Do not repeat questions.

Return ONLY valid JSON in this format:

{{
    "questions": [
        {{
            "question": "Question text",
            "options": {{
                "A": "Option A",
                "B": "Option B",
                "C": "Option C",
                "D": "Option D"
            }},
            "answer": "A",
            "explanation": "Explanation based on the PDF"
        }}
    ]
}}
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
            "type": "json_object"
        }
    )

    content = response.choices[0].message.content

    quiz = json.loads(content)

    return quiz


# ============================================================
# 10. VALIDATE GENERATED QUIZ
# ============================================================

def validate_quiz(quiz, expected_count):

    if not isinstance(quiz, dict):
        return False, "Quiz must be a dictionary."

    if "questions" not in quiz:
        return False, "Questions field is missing."

    questions = quiz["questions"]

    if not isinstance(questions, list):
        return False, "Questions must be a list."

    if len(questions) != expected_count:
        return (
            False,
            f"Expected {expected_count} questions "
            f"but received {len(questions)}."
        )

    required_options = {"A", "B", "C", "D"}

    for question in questions:

        if not isinstance(question, dict):
            return False, "Invalid question format."

        required_fields = {
            "question",
            "options",
            "answer",
            "explanation"
        }

        if not required_fields.issubset(question.keys()):
            return False, "A question is missing required fields."

        if not question["question"].strip():
            return False, "A question is empty."

        options = question["options"]

        if not isinstance(options, dict):
            return False, "Options must be a dictionary."

        if set(options.keys()) != required_options:
            return False, "Options must contain A, B, C and D."

        if question["answer"] not in required_options:
            return False, "Invalid correct answer."

        if not question["explanation"].strip():
            return False, "Explanation is empty."

    return True, "Quiz is valid."


# ============================================================
# 11. VALIDATE STUDENT ANSWERS
# ============================================================

def calculate_score(quiz, student_answers):

    score = 0

    questions = quiz["questions"]

    for question, student_answer in zip(
        questions,
        student_answers
    ):

        correct_answer = question["answer"]

        if student_answer == correct_answer:
            score += 1

    total = len(questions)

    percentage = (
        score / total * 100
        if total > 0
        else 0
    )

    return score, total, percentage


# ============================================================
# 12. STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="PDF Quiz Generator",
    page_icon="📝"
)


# ============================================================
# 13. TITLE
# ============================================================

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
# 15. INITIALIZE SESSION STATE
# ============================================================

if "quiz" not in st.session_state:
    st.session_state.quiz = None

if "submitted" not in st.session_state:
    st.session_state.submitted = False

if "student_answers" not in st.session_state:
    st.session_state.student_answers = []

if "file_id" not in st.session_state:
    st.session_state.file_id = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None


# ============================================================
# 16. PROCESS PDF
# ============================================================

if uploaded_file is not None:

    file_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.file_id != file_id:

        st.session_state.quiz = None
        st.session_state.submitted = False
        st.session_state.student_answers = []

        with st.spinner("Extracting PDF text..."):

            text = extract_text(
                uploaded_file
            )

        if not text.strip():

            st.error(
                "No readable text was found in the PDF."
            )

        else:

            with st.spinner(
                "Cleaning and chunking PDF..."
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
# 17. QUESTION COUNT
# ============================================================

if (
    uploaded_file is not None
    and st.session_state.chunks is not None
):

    number_of_questions = st.number_input(
        "Number of questions",
        min_value=5,
        max_value=20,
        value=10,
        step=1
    )


    # ========================================================
    # 18. GENERATE QUIZ BUTTON
    # ========================================================

    if st.button("Generate Quiz"):

        try:

            number = int(
                number_of_questions
            )


            # ------------------------------------------------
            # CREATE EMBEDDINGS
            # ------------------------------------------------

            with st.spinner(
                "Creating embeddings..."
            ):

                embeddings = create_embeddings()


            # ------------------------------------------------
            # CREATE VECTOR STORE
            # ------------------------------------------------

            with st.spinner(
                "Creating vector store..."
            ):

                vector_store = create_vector_store(
                    st.session_state.chunks,
                    embeddings
                )


            # ------------------------------------------------
            # CREATE RETRIEVER
            # ------------------------------------------------

            retriever = create_retriever(
                vector_store
            )


            # ------------------------------------------------
            # RETRIEVE PDF CONTENT
            # ------------------------------------------------

            with st.spinner(
                "Retrieving relevant PDF content..."
            ):

                context = retrieve_context(
                    retriever
                )


            if not context.strip():

                st.error(
                    "Could not retrieve useful content from the PDF."
                )

                st.stop()


            # ------------------------------------------------
            # GENERATE QUIZ
            # ------------------------------------------------

            with st.spinner(
                f"Generating {number} questions..."
            ):

                quiz = generate_quiz(
                    context,
                    number
                )


            # ------------------------------------------------
            # VALIDATE GENERATED QUIZ
            # ------------------------------------------------

            valid, message = validate_quiz(
                quiz,
                number
            )


            if not valid:

                st.error(
                    f"Quiz validation failed: {message}"
                )

            else:

                st.session_state.quiz = quiz

                st.session_state.submitted = False

                st.session_state.student_answers = []

                st.success(
                    f"{number} questions generated successfully!"
                )


        except Exception as e:

            st.error(
                "Quiz generation failed."
            )

            st.exception(e)


# ============================================================
# 19. DISPLAY QUIZ
# ============================================================

if st.session_state.quiz is not None:

    quiz = st.session_state.quiz

    st.divider()

    st.header("Quiz")


    for i, question in enumerate(
        quiz["questions"]
    ):

        st.subheader(
            f"Question {i + 1}"
        )

        st.write(
            question["question"]
        )

        st.radio(

            "Choose your answer:",

            options=[
                "A",
                "B",
                "C",
                "D"
            ],

            format_func=lambda option,
            question=question:

                f"{option}. "
                f"{question['options'][option]}",

            key=f"question_{i}"
        )


    # ========================================================
    # 20. SUBMIT QUIZ
    # ========================================================

    if st.button("Submit Quiz"):

        student_answers = []


        for i in range(
            len(quiz["questions"])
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
# 21. RESULT
# ============================================================

if (
    st.session_state.submitted
    and st.session_state.quiz is not None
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


    # ========================================================
    # ANSWER REVIEW
    # ========================================================

    st.subheader("Answer Review")


    for i, (
        question,
        student_answer
    ) in enumerate(
        zip(
            quiz["questions"],
            student_answers
        )
    ):

        st.write(
            f"### Question {i + 1}"
        )

        st.write(
            question["question"]
        )


        if student_answer == question["answer"]:

            st.success(
                f"Your answer: {student_answer} — Correct"
            )

        else:

            st.error(
                f"Your answer: {student_answer} — Wrong"
            )

            st.warning(
                f"Correct answer: "
                f"{question['answer']}"
            )


        st.info(
            f"Explanation: "
            f"{question['explanation']}"
        )


# ============================================================
# 22. RESET
# ============================================================

if st.button("Generate New Quiz"):

    st.session_state.quiz = None

    st.session_state.submitted = False

    st.session_state.student_answers = []

    st.rerun()