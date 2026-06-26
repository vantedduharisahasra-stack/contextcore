import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.title("ContextCore: Local RAG Chat App")

# 1. Initialize session state to store the chain
if 'rag_chain' not in st.session_state:
    st.session_state.rag_chain = None

@st.cache_resource
def get_retriever(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    # Reduced chunk size for better memory handling
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_documents(texts, embeddings)
    return db.as_retriever()

# --- Main App Logic ---
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    # Save uploaded file locally
    temp_path = "temp.pdf"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        # 2. Build the chain only if it doesn't exist yet
        if st.session_state.rag_chain is None:
            with st.spinner("Processing PDF..."):
                retriever = get_retriever(temp_path)
                llm = OllamaLLM(model="llama3.2")
                
                # Define prompt
                prompt = ChatPromptTemplate.from_template("""
                Answer the question based only on the following context:
                {context}
                
                Question: {input}
                """)
                
                # Modern RAG chain setup
                combine_docs_chain = create_stuff_documents_chain(llm, prompt)
                st.session_state.rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

        # 3. Handle query
        query = st.text_input("Ask a question:")
        if query:
            response = st.session_state.rag_chain.invoke({"input": query})
            st.write(response["answer"])
            
    except Exception as e:
        st.error(f"Error: {e}")