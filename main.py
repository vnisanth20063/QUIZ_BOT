import os
import json
import re

import streamlit as st
import pymupdf

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not configured.")
    st.stop()


# ============================================================
# 2. CREATE LLM
# ============================================================

@st.cache_resource
def create_llm():

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )


# ============================================================
# 3. EXTRACT TEXT FROM PDF
# ============================================================

def extract_text(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    text = ""

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as pdf:

        for page in pdf:

            page_text = page.get_text()

            text += page_text + "\n"

    return text


# ============================================================
# 4. CLEAN TEXT
# ============================================================

def clean_text(text):

    # Replace multiple whitespace characters
    # with a single space.
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 5. CREATE TEXT CHUNKS
# ============================================================

def create_chunks(text):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=200

    )

    chunks = splitter.split_text(text)

    return chunks


# ============================================================
# 6. CREATE EMBEDDING MODEL
# ============================================================

@st.cache_resource
def create_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ============================================================
# 7. CREATE VECTOR STORE
# ============================================================

def create_vector_store(
    chunks,
    embeddings
):

    vector_store = Chroma.from_texts(

        texts=chunks,

        embedding=embeddings

    )

    return vector_store


# ============================================================
# 8. CREATE RETRIEVER
# ============================================================

def create_retriever(vector_store):

    retriever = vector_store.as_retriever(

        search_kwargs={
            "k": 8
        }

    )

    return retriever


# ============================================================
# 9. RETRIEVE CONTEXT USING RAG
# ============================================================

def retrieve_context(retriever):

    query = """
    Find the important facts, concepts,
    definitions, explanations and examples
    from the provided PDF that can be used
    to create meaningful multiple-choice questions.
    """

    documents = retriever.invoke(query)

    context = "\n\n".join(

        document.page_content

        for document in documents

    )

    return context


# ============================================================
# 10. GENERATE QUIZ USING CHATGROQ
# ============================================================

def generate_quiz(
    llm,
    context,
    number_of_questions
):

    prompt = f"""
You are a professional quiz generator.

Generate exactly {number_of_questions}
multiple-choice questions from the provided
PDF content.

IMPORTANT RULES:

1. Use ONLY the provided PDF content.
2. Do not use outside knowledge.
3. Do not invent information.
4. Every question must be answerable from the PDF.
5. Generate exactly {number_of_questions} questions.
6. Each question must have exactly four options.
7. Options must be A, B, C and D.
8. There must be exactly one correct answer.
9. The answer must be A, B, C or D.
10. Give a short explanation for every answer.
11. Do not repeat questions.
12. Return ONLY valid JSON.
13. Do not add markdown.
14. Do not add ```json.

PDF CONTENT:

{context}

Return exactly this JSON structure:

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
            "explanation": "Explanation based only on the PDF."
        }}
    ]
}}
"""

    response = llm.invoke(prompt)

    raw_response = response.content

    return raw_response


# ============================================================
# 11. CONVERT JSON STRING → PYTHON DICT
# ============================================================

def parse_quiz(raw_response):

    # Remove accidental markdown fences
    raw_response = raw_response.strip()

    raw_response = re.sub(
        r"^```json\s*",
        "",
        raw_response,
        flags=re.IGNORECASE
    )

    raw_response = re.sub(
        r"^```\s*",
        "",
        raw_response
    )

    raw_response = re.sub(
        r"\s*```$",
        "",
        raw_response
    )

    quiz = json.loads(
        raw_response
    )

    return quiz


# ============================================================
# 12. VALIDATE GENERATED QUIZ STRUCTURE
# ============================================================

def validate_quiz(
    quiz,
    expected_questions
):

    # Check top-level object
    if not isinstance(quiz, dict):

        return False, "Quiz is not a dictionary."


    # Check questions field
    if "questions" not in quiz:

        return False, "Questions field is missing."


    questions = quiz["questions"]


    # Check questions is a list
    if not isinstance(questions, list):

        return False, "Questions must be a list."


    # Check number of questions
    if len(questions) != expected_questions:

        return (
            False,
            f"Expected {expected_questions} questions "
            f"but received {len(questions)}."
        )


    required_options = {
        "A",
        "B",
        "C",
        "D"
    }


    # Validate every question
    for question in questions:

        if not isinstance(
            question,
            dict
        ):

            return False, "Invalid question format."


        required_fields = {
            "question",
            "options",
            "answer",
            "explanation"
        }


        if not required_fields.issubset(
            question.keys()
        ):

            return (
                False,
                "Question is missing required fields."
            )


        # Validate question text
        if not isinstance(
            question["question"],
            str
        ):

            return False, "Question must be text."


        # Validate options
        options = question["options"]

        if not isinstance(
            options,
            dict
        ):

            return False, "Options must be a dictionary."


        if set(options.keys()) != required_options:

            return (
                False,
                "Options must contain A, B, C and D."
            )


        # Validate answer
        if question["answer"] not in required_options:

            return (
                False,
                "Correct answer must be A, B, C or D."
            )


        # Validate explanation
        if not isinstance(
            question["explanation"],
            str
        ):

            return (
                False,
                "Explanation must be text."
            )


    return True, "Quiz is valid."


# ============================================================
# 13. VALIDATE USER ANSWERS
# ============================================================

def calculate_score(
    quiz,
    student_answers
):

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
        (score / total) * 100
        if total > 0
        else 0
    )


    return score, total, percentage


# ============================================================
# 14. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="PDF Quiz Generator",

    page_icon="📝",

    layout="centered"

)


# ============================================================
# 15. TITLE
# ============================================================

st.title("📚 PDF Quiz Generator")

st.write(
    "Upload a PDF and generate a quiz "
    "from its content using RAG."
)


# ============================================================
# 16. SESSION STATE
# ============================================================

if "quiz" not in st.session_state:

    st.session_state.quiz = None


if "processed_file" not in st.session_state:

    st.session_state.processed_file = None


if "chunks" not in st.session_state:

    st.session_state.chunks = None


if "submitted" not in st.session_state:

    st.session_state.submitted = False


if "student_answers" not in st.session_state:

    st.session_state.student_answers = []


# ============================================================
# 17. UPLOAD PDF
# ============================================================

uploaded_file = st.file_uploader(

    "Upload your PDF",

    type=["pdf"]

)


# ============================================================
# 18. PROCESS PDF
# ============================================================

if uploaded_file is not None:

    current_file = (
        uploaded_file.name,
        uploaded_file.size
    )


    # Process only when a new file is uploaded
    if (
        st.session_state.processed_file
        != current_file
    ):

        with st.spinner(
            "Extracting text from PDF..."
        ):

            text = extract_text(
                uploaded_file
            )


        if not text.strip():

            st.error(
                "No readable text was found in this PDF."
            )

            st.stop()


        with st.spinner(
            "Cleaning and splitting text..."
        ):

            text = clean_text(text)

            chunks = create_chunks(text)


        st.session_state.processed_file = (
            current_file
        )

        st.session_state.chunks = chunks

        st.session_state.quiz = None

        st.session_state.submitted = False

        st.session_state.student_answers = []


        st.success(
            f"PDF processed successfully. "
            f"{len(chunks)} chunks created."
        )


# ============================================================
# 19. QUESTION COUNT
# ============================================================

if (
    uploaded_file is not None
    and st.session_state.chunks is not None
):

    number_of_questions = st.number_input(

        "Number of questions",

        min_value=1,

        max_value=20,

        value=10,

        step=1

    )


    # ========================================================
    # 20. GENERATE QUIZ BUTTON
    # ========================================================

    if st.button(
        "🚀 Generate Quiz",
        use_container_width=True
    ):

        try:

            # -----------------------------------------------
            # Create models
            # -----------------------------------------------

            with st.spinner(
                "Loading embedding model..."
            ):

                embeddings = create_embeddings()


            with st.spinner(
                "Loading Groq model..."
            ):

                llm = create_llm()


            # -----------------------------------------------
            # Create vector store
            # -----------------------------------------------

            with st.spinner(
                "Creating vector store..."
            ):

                vector_store = create_vector_store(

                    st.session_state.chunks,

                    embeddings

                )


            # -----------------------------------------------
            # Create retriever
            # -----------------------------------------------

            retriever = create_retriever(
                vector_store
            )


            # -----------------------------------------------
            # RAG retrieval
            # -----------------------------------------------

            with st.spinner(
                "Retrieving relevant PDF content..."
            ):

                context = retrieve_context(
                    retriever
                )


            if not context.strip():

                st.error(
                    "Could not retrieve relevant content."
                )

                st.stop()


            # -----------------------------------------------
            # Generate quiz
            # -----------------------------------------------

            with st.spinner(
                "Generating quiz..."
            ):

                raw_response = generate_quiz(

                    llm,

                    context,

                    int(number_of_questions)

                )


            # -----------------------------------------------
            # Parse JSON
            # -----------------------------------------------

            quiz = parse_quiz(
                raw_response
            )


            # -----------------------------------------------
            # Validate generated quiz
            # -----------------------------------------------

            valid, message = validate_quiz(

                quiz,

                int(number_of_questions)

            )


            if not valid:

                st.error(
                    f"Generated quiz is invalid: {message}"
                )

            else:

                st.session_state.quiz = quiz

                st.session_state.submitted = False

                st.session_state.student_answers = []

                st.success(
                    "Quiz generated successfully!"
                )


        except json.JSONDecodeError:

            st.error(
                "The LLM did not return valid JSON. "
                "Please generate the quiz again."
            )


        except Exception as e:

            st.error(
                "Something went wrong while generating the quiz."
            )

            st.exception(e)


# ============================================================
# 21. DISPLAY QUIZ
# ============================================================

if st.session_state.quiz is not None:

    quiz = st.session_state.quiz

    st.divider()

    st.header("📝 Quiz")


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

            "Select your answer:",

            options=[
                "A",
                "B",
                "C",
                "D"
            ],

            format_func=lambda option,
            q=question:

                f"{option}. "
                f"{q['options'][option]}",

            key=f"question_{i}"

        )


    # ========================================================
    # 22. SUBMIT QUIZ
    # ========================================================

    if st.button(
        "✅ Submit Quiz",
        use_container_width=True
    ):

        student_answers = []


        for i in range(
            len(quiz["questions"])
        ):

            answer = st.session_state[
                f"question_{i}"
            ]

            student_answers.append(
                answer
            )


        score, total, percentage = (
            calculate_score(

                quiz,

                student_answers

            )
        )


        st.session_state.score = score

        st.session_state.total = total

        st.session_state.percentage = percentage

        st.session_state.student_answers = (
            student_answers
        )

        st.session_state.submitted = True


# ============================================================
# 23. DISPLAY RESULT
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

    st.header("📊 Result")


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
    # 24. ANSWER REVIEW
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

        st.markdown(
            f"**Question {i + 1}:** "
            f"{question['question']}"
        )


        if (
            student_answer
            == question["answer"]
        ):

            st.success(
                f"Your answer: {student_answer} — Correct ✅"
            )

        else:

            st.error(
                f"Your answer: {student_answer} — Wrong ❌"
            )

            st.warning(
                f"Correct answer: "
                f"{question['answer']}"
            )


        st.info(
            f"Explanation: "
            f"{question['explanation']}"
        )


        st.divider()


# ============================================================
# 25. GENERATE NEW QUIZ
# ============================================================

if st.session_state.quiz is not None:

    if st.button(
        "🔄 Generate New Quiz",
        use_container_width=True
    ):

        st.session_state.quiz = None

        st.session_state.submitted = False

        st.session_state.student_answers = []

        st.rerun()