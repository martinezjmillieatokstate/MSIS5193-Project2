
import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

# ---------------------------------------------------------
# Project 2 - Question 4: Web-Based LLM App
# Uses Streamlit + Gemini API + LangChain
# ---------------------------------------------------------

st.set_page_config(
    page_title="My LLM App - Gemini",
    page_icon="🤖",
    layout="wide"
)

st.title("Input to AI")
st.write("Ask a question or upload documents for AI assistance.")

question = st.text_input("Enter your question:")

uploaded_files = st.file_uploader(
    "Upload attachment(s):",
    type=["txt", "pdf", "docx", "html", "htm"],
    accept_multiple_files=True
)


def extract_text(uploaded_file):
    """Extract text from supported document formats."""
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".txt"):
        return uploaded_file.getvalue().decode(
            "utf-8", errors="ignore"
        )

    elif file_name.endswith(".pdf"):
        pdf = PdfReader(uploaded_file)
        pages = []

        for page in pdf.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages)

    elif file_name.endswith(".docx"):
        document = Document(uploaded_file)
        paragraphs = [p.text for p in document.paragraphs]

        return "\n".join(paragraphs)

    elif file_name.endswith((".html", ".htm")):
        html_text = uploaded_file.getvalue().decode(
            "utf-8", errors="ignore"
        )

        soup = BeautifulSoup(html_text, "html.parser")

        return soup.get_text(separator=" ", strip=True)

    return ""


def get_document_context(files):
    """Read and organize uploaded documents."""
    documents = []

    for file in files:
        text = extract_text(file)

        if text.strip():
            documents.append(
                f"DOCUMENT: {file.name}\n{text}"
            )

    return "\n\n".join(documents)


if st.button("Submit"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner("Gemini is generating a response..."):

            try:
                # Retrieve API key securely
                api_key = (
                    st.secrets.get("GOOGLE_API_KEY")
                    or os.getenv("GOOGLE_API_KEY")
                )

                if not api_key:
                    st.error(
                        "Google API key not found. "
                        "Please configure GOOGLE_API_KEY."
                    )
                    st.stop()

                # Read uploaded documents
                context = (
                    get_document_context(uploaded_files)
                    if uploaded_files else ""
                )

                if context:
                    prompt = f"""
You are an assistant answering questions
using uploaded documents.

Use the document content below as your
primary source.

If the answer is not available in the
documents, clearly say so.

Do not invent facts.

DOCUMENT CONTENT:
{context}

USER QUESTION:
{question}

Give a clear and organized answer.
Identify which document supports the answer
when possible.
"""

                else:
                    prompt = f"""
Answer the following question clearly
and accurately.

USER QUESTION:
{question}
"""

                # Question 4: Use Gemini instead of Ollama
                llm = ChatGoogleGenerativeAI(
                    model="gemini-4-hydrogen",
                    temperature=0,
                    api_key=api_key
                )

                ai_msg = llm.invoke(prompt)

                st.subheader("AI Response:")
                st.write(ai_msg.content)

            except Exception as error:
                st.error(
                    "The Gemini API could not process your request. "
                    f"Details: {error}"
                )


st.divider()

st.caption(
    "MSIS 5193 - Project 2 | "
    "Streamlit, LangChain, and Google Gemini"
)

