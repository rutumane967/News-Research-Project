import os
import streamlit as st
import pickle
import time

from dotenv import load_dotenv
load_dotenv()

from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

# ---------------- UI ----------------
st.title("News Research Tool (HuggingFace)")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

file_path = "faiss_store_huggingface.pkl"
main_placeholder = st.empty()

# ---------------- LLM ----------------
pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",   # base is lighter & safer
    max_length=512
)

llm = HuggingFacePipeline(pipeline=pipe)

# ---------------- Process URLs ----------------
if process_url_clicked:
    # Load data
    loader = UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Loading data...")
    data = loader.load()

    # Split data
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = text_splitter.split_documents(data)
    main_placeholder.text("Text splitting completed ✅")

    # HuggingFace embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS index
    vectorstore = FAISS.from_documents(docs, embeddings)
    main_placeholder.text("FAISS index built ✅")

    time.sleep(1)

    # Save FAISS index
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

# ---------------- Question Answering ----------------
query = main_placeholder.text_input("Question:")

if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)

        chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

        result = chain({"query": query})
        st.header("Answer")
        st.write(result["result"])
        st.subheader("Sources")
        for doc in result["source_documents"]:
             st.write(doc.metadata.get("source", "Unknown"))


