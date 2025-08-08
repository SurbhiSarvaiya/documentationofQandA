import os
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.chains.question_answering import load_qa_chain

# Set OpenAI API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("Set OPENAI_API_KEY environment variable.")
    st.stop()

# Streamlit UI
st.title("📄 Document Q&A Bot")
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
query = st.text_input("Ask a question about the document:")

if uploaded_file and query:
    # Step 1: Load PDF
    pdf_reader = PdfReader(uploaded_file)
    raw_text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            raw_text += page.extract_text()

    # Step 2: Split into chunks
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = splitter.split_text(raw_text)

    # Step 3: Embeddings
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts, embedding=embeddings)

    # Step 4: Search & Answer
    docs = vectorstore.similarity_search(query)
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    chain = load_qa_chain(llm, chain_type="stuff")
    response = chain.run(input_documents=docs, question=query)

    # Step 5: Show answer
    st.subheader("Answer:")
    st.write(response)
