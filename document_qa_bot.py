import os

os.environ["HUGGINGFACEHUB_API_TOKEN"] = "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"

import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFaceHub
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains.question_answering import load_qa_chain

# Streamlit UI
st.title("📄 Offline Document Q&A Bot (Free Local Embeddings)")
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
query = st.text_input("Ask a question about the document:")

if uploaded_file and query:
    # Step 1: Extract text from PDF
    pdf_reader = PdfReader(uploaded_file)
    raw_text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            raw_text += page.extract_text()

    # Step 2: Split text
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(raw_text)

    # Step 3: Use local embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)

    # Step 4: Retrieve relevant docs
    docs = vectorstore.similarity_search(query)

    # Step 5: Answer using HuggingFaceHub (requires free Hugging Face token)
    llm = HuggingFaceHub(repo_id="google/flan-t5-base", model_kwargs={"temperature": 0, "max_length": 256})
    chain = load_qa_chain(llm, chain_type="stuff")
    result = chain.run(input_documents=docs, question=query)

    st.subheader("Answer:")
    st.write(result)
