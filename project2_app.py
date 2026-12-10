import streamlit as st
from langchain_ollama import ChatOllama
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

# ---------------------------------------------------------
# Project 2 - Question 1: Web-Based LLM App
# Uses Streamlit + Ollama (Llama 3) + LangChain
# ---------------------------------------------------------

st.set_page_config(page_title="My LLM App", page_icon="🤖", layout="wide")

st.title("Input to AI")
st.write("Ask a question and optionally upload a document for context.")

question = st.text_input("Enter your question:")
uploaded_files = st.file_uploader(
    "Upload attachment(s):",
    type=["txt", "pdf", "docx", "html", "htm"],
    accept_multiple_files=True
)

def extract_text(uploaded_file):
    """Extract text from the supported document formats."""
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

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

    elif file_name.endswith(".html") or file_name.endswith(".htm"):
        html_text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html_text, "html.parser")
        return soup.get_text(separator=" ", strip=True)

    return ""

def get_document_context(files):
    """Read each uploaded document and label its content."""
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
                context = get_document_context(uploaded_files) if uploaded_files else ""

                if context:
                    prompt = f"""
You are an assistant answering questions using the uploaded document(s).

Use the document content below as the primary source for your answer.
If the answer is not available in the documents, clearly say that the
documents do not provide the answer. Do not invent facts.

DOCUMENT CONTENT:
{context}

USER QUESTION:
{question}

Give a clear and organized answer. When possible, identify which document
supports the answer.
"""
                else:
                    prompt = f"""
Answer the following question clearly and accurately.

USER QUESTION:
{question}
"""

                # Chapter 11: ChatOllama model instantiation and invocation
                llm = ChatOllama(
                    model="llama3",
                    temperature=0
                )
                ai_msg = llm.invoke(prompt)

                st.subheader("AI Response:")
                st.write(ai_msg.content)

            except Exception as error:
                st.error(
                    "The app could not connect to Ollama. Make sure Ollama is "
                    "running and that the llama3 model has been downloaded. "
                    f"Details: {error}"
                )

st.divider()
st.caption("MSIS 5193 - Project 2 | Streamlit, LangChain, and Ollama")
