
import streamlit as st
import os
from groq import Groq
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

# ---------------------------------------------------------
# Project 2 - Question 3: Deployed Web-Based LLM App
# Streamlit + Groq API + Llama 3.3
# ---------------------------------------------------------

st.set_page_config(
    page_title="My LLM App",
    page_icon="🤖",
    layout="wide"
)

st.title("Input to AI")
st.write("Ask a question and optionally upload a document for context.")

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
    """Read uploaded documents and label their content."""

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
        with st.spinner("The AI is generating a response..."):

            try:
                api_key = st.secrets.get(
                    "GROQ_API_KEY",
                    os.getenv("GROQ_API_KEY")
                )

                if not api_key:
                    st.error("Please configure your Groq API key.")
                    st.stop()

                context = get_document_context(
                    uploaded_files or []
                )

                if context:
                    prompt = f"""
You are an assistant answering questions
using uploaded documents.

Use the document content as your primary source.
If the answer is not available, clearly say so.
Do not invent facts.

DOCUMENT CONTENT:
{context}

USER QUESTION:
{question}

Give a clear and organized answer.
Identify which document supports the answer when possible.
"""

                else:
                    prompt = f"""
Answer the following question clearly and accurately.

USER QUESTION:
{question}
"""

                # Connect to the Llama 3.3 model through Groq
                client = Groq(api_key=api_key)

                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0
                )

                st.subheader("AI Response:")

                st.write(
                    response.choices[0].message.content
                )

            except Exception as error:
                st.error(f"Application error: {error}")


st.divider()

st.caption(
    "MSIS 5193 - Project 2 | Streamlit, Groq, and Llama 3.3"
)
