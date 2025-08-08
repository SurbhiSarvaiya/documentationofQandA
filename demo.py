import os
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains.question_answering import load_qa_chain
from langchain.document_loaders import TextLoader
from tempfile import NamedTemporaryFile

# Set your OpenAI API key (alternatively use os.environ['OPENAI_API_KEY'])
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("Please set the OPENAI_API_KEY environment variable.")
    st.stop()

# Streamlit UI
st.title("📄 Document Q&A Bot")
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

query = st.text_input("Ask a question about the document:")

if uploaded_file and query:
    # Step 1: Load PDF and extract text
    pdf_reader = PdfReader(uploaded_file)
    raw_text = ""
    for page in pdf_reader.pages:
        raw_text += page.extract_text()

    # Step 2: Split text into chunks
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    texts = text_splitter.split_text(raw_text)

    # Step 3: Create embeddings and vector store
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts, embedding=embeddings)

    # Step 4: Perform similarity search
    docs = vectorstore.similarity_search(query)

    # Step 5: Load QA chain and get answer
    llm = ChatOpenAI(temperature=0)
    chain = load_qa_chain(llm, chain_type="stuff")
    response = chain.run(input_documents=docs, question=query)

    st.subheader("Answer:")
    st.write(response)
