# ============================================
# LangChain Document QA System
# Using GitHub Models API (FREE!)
# Built by: riju bhattaraii
#
# METHOD: Manual (no chains) — easy to understand
#
# ALL IMPORTS FIXED FOR LANGCHAIN 2025
# ============================================

import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import os

# ============================================
# ✅ CORRECT IMPORTS FOR LANGCHAIN 2025
# ============================================
# OLD (broken):  from langchain.text_splitter import CharacterTextSplitter
# OLD (broken):  from langchain.schema import HumanMessage, SystemMessage
# OLD (broken):  from langchain.vectorstores import FAISS
#
# NEW (working): everything has its own package now
# ============================================

from langchain_text_splitters import CharacterTextSplitter       # pip install langchain-text-splitters
from langchain_community.vectorstores import FAISS               # pip install langchain-community
from langchain_openai import OpenAIEmbeddings, ChatOpenAI        # pip install langchain-openai
from langchain_core.messages import HumanMessage, SystemMessage  # pip install langchain-core


# ---------- LOAD GITHUB TOKEN ----------
load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# GitHub Models base URL (OpenAI-compatible, FREE)
GITHUB_MODELS_URL = "https://models.inference.ai.azure.com"

# ---------- PAGE SETUP ----------
st.set_page_config(
    page_title="Document QA System",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Document QA System")
st.markdown("Upload a document and ask questions ")
st.markdown("---")


# ============================================
# FUNCTION 1: READ FILE
# ============================================
# INPUT  → uploaded file object (PDF or TXT)
# OUTPUT → one big string of all the text
#
# Example:
#   INPUT:  a PDF file with 3 pages about "Machine Learning"
#   OUTPUT: "Machine Learning is a subset of AI... (all 3 pages combined into one string)"

def read_file(file):
    text = ""

    if file.type == "application/pdf":
        reader = PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    else:
        text = file.read().decode("utf-8")

    return text


# ============================================
# FUNCTION 2: SPLIT TEXT INTO CHUNKS
# ============================================
# INPUT  → one big string (e.g., 10,000 characters long)
# OUTPUT → a list of smaller strings (each ~1000 characters)
#
# WHY? → AI models have token limits. We can't send 50 pages at once.
#         So we break the text into small pieces (chunks).
#
# Example:
#   INPUT:  "Machine Learning is a subset of AI that... (10,000 chars)"
#   OUTPUT: [
#       "Machine Learning is a subset of AI that...",   ← chunk 1 (1000 chars)
#       "...neural networks are inspired by the...",    ← chunk 2 (1000 chars)
#       "...gradient descent is used to minimize...",   ← chunk 3 (1000 chars)
#       ... (10 chunks total)
#   ]
#
# chunk_overlap=200 means chunks share 200 characters with the next chunk
# so we don't lose context at the edges.

def split_into_chunks(text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = splitter.split_text(text)
    return chunks


# ============================================
# FUNCTION 3: CREATE VECTOR STORE
# ============================================
# INPUT  → list of text chunks (strings)
# OUTPUT → a FAISS vector store object (searchable database of vectors)
#
# WHAT HAPPENS INSIDE:
#   1. Each chunk (string) goes to the embedding model (text-embedding-3-small)
#   2. The model converts each string into a list of numbers (vector)
#      e.g., "Machine Learning is..." → [0.023, -0.451, 0.891, ... ] (1536 numbers)
#   3. All these vectors are stored in FAISS (like a smart search engine)
#
# Example:
#   INPUT:  ["Machine Learning is...", "Neural networks are...", "Gradient descent..."]
#                   ↓                          ↓                        ↓
#           [0.023, -0.451, ...]      [0.112, 0.334, ...]     [-0.089, 0.221, ...]
#                   ↓                          ↓                        ↓
#   OUTPUT: FAISS Vector Store (contains all 3 vectors, ready for searching)

def create_vector_store(chunks):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        base_url=GITHUB_MODELS_URL,
        api_key=GITHUB_TOKEN
    )
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store


# ============================================
# FUNCTION 4: FIND RELEVANT CHUNKS
# ============================================
# INPUT  → vector_store (FAISS database) + user's question (string)
# OUTPUT → list of Document objects (the most relevant chunks)
#
# WHAT HAPPENS INSIDE:
#   1. User question "What is gradient descent?" → converted to vector
#      "What is gradient descent?" → [0.045, -0.332, 0.778, ...]
#   2. FAISS compares this vector with ALL stored chunk vectors
#   3. Returns the top 3 most similar chunks (k=3)
#
# Example:
#   INPUT:  vector_store + "What is gradient descent?"
#   OUTPUT: [
#       Document(page_content="Gradient descent is an optimization algorithm..."),
#       Document(page_content="The learning rate controls how big the steps..."),
#       Document(page_content="Stochastic gradient descent uses random batches...")
#   ]

def find_relevant_chunks(vector_store, question):
    docs = vector_store.similarity_search(question, k=3)
    return docs


# ============================================
# FUNCTION 5: BUILD THE PROMPT (MANUALLY)
# ============================================
# INPUT  → list of relevant Document objects + user's question
# OUTPUT → a formatted string (the full prompt to send to AI)
#
# Example:
#   INPUT:  docs = [Doc("Gradient descent is..."), Doc("Learning rate...")]
#           question = "What is gradient descent?"
#
#   OUTPUT: "You are a helpful assistant...
#            Context: Gradient descent is...
#            Question: What is gradient descent?
#            Answer:"

def build_prompt(docs, question):
    context = ""
    for doc in docs:
        context += doc.page_content + "\n---\n"

    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the context below.
If the answer is not in the context, say "I don't have enough information to answer this."
Be concise and clear.

Context:
---
{context}

Question: {question}

Answer:"""

    return prompt


# ============================================
# FUNCTION 6: ASK THE AI (MANUALLY — NO CHAIN)
# ============================================
# INPUT  → the formatted prompt string (from build_prompt)
# OUTPUT → the AI's answer (string)
#
# Example:
#   INPUT:  "You are a helpful assistant... Context: Gradient descent is...
#            Question: What is gradient descent? Answer:"
#
#   OUTPUT: "Gradient descent is an optimization algorithm used to minimize
#            the loss function by iteratively updating model parameters."

def ask_ai(prompt):
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        base_url=GITHUB_MODELS_URL,
        api_key=GITHUB_TOKEN,
        temperature=0
    )

    messages = [
        SystemMessage(content="You are a helpful document assistant. Answer questions accurately based on the provided context."),
        HumanMessage(content=prompt)
    ]

    response = llm.invoke(messages)

    # response is an AIMessage object
    # response.content is the actual text string
    return response.content


# ============================================
# MAIN APP LOGIC
# ============================================
# Full flow:
#   upload → read_file → split_into_chunks → create_vector_store
#   → question → find_relevant_chunks → build_prompt → ask_ai → display

uploaded_file = st.file_uploader(
    "Upload your document (PDF or TXT)",
    type=["pdf", "txt"]
)

if uploaded_file is not None:

    st.success(f"✅ File uploaded: {uploaded_file.name}")

    # Read the file → one big string
    with st.spinner("📖 Reading your document..."):
        text = read_file(uploaded_file)

    if not text.strip():
        st.error("❌ Could not read text from this file. Try a different file.")
    else:
        st.info(f"📊 Found {len(text)} characters in the document")

        # Split into chunks → list of small strings
        with st.spinner("✂️ Breaking document into chunks..."):
            chunks = split_into_chunks(text)

        st.info(f"📦 Created {len(chunks)} chunks")

        # Create vector store → searchable FAISS database
        with st.spinner("🧠 Creating AI search index..."):
            vector_store = create_vector_store(chunks)

        st.success("✅ Document is ready! Ask your questions below 👇")
        st.markdown("---")

        # Get user question
        question = st.text_input(
            "🤔 Ask a question about your document:",
            placeholder="e.g., What is the main topic of this document?"
        )

        if question:
            with st.spinner("🔍 Finding answer..."):

                # Find relevant chunks → top 3 matching docs
                relevant_docs = find_relevant_chunks(vector_store, question)

                # Build prompt → one formatted string
                prompt = build_prompt(relevant_docs, question)

                # Ask AI → get answer string
                answer = ask_ai(prompt)

            # Show the answer
            st.markdown("### 💡 Answer:")
            st.write(answer)

            # Show relevant chunks
            with st.expander("📚 See relevant document sections"):
                for i, doc in enumerate(relevant_docs):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.write(doc.page_content)
                    st.markdown("---")

            # Show the full prompt (for learning)
            with st.expander("🔧 See the full prompt sent to AI"):
                st.code(prompt, language="text")

else:
    st.markdown("""
    ### 🚀 How to use:
    1. **Upload** a PDF or TXT file
    2. **Wait** for the AI to process it
    3. **Ask** any question
    4. **Get** instant answers!

    ### 💡 Example use cases:
    - 📚 Research papers
    - 📋 Reports & documentation
    - 📖 Textbooks
    - 📝 Legal documents
    """)


# ---------- SIDEBAR ----------
st.sidebar.title("ℹ️ About")
st.sidebar.markdown("""
**Document QA System**

**Tech Stack:**
- 🦜 LangChain
- 🤖 GPT-4o-mini 
- 🔍 FAISS Vector DB
- 🎈 Streamlit


[GitHub](https://github.com/rijubhattarai-30) |
[Portfolio](https://rijubhattarai.com.np)
""")


# ============================================
# ============================================
# ALTERNATIVE: CHAIN METHOD (COMMENTED OUT)
# ============================================
# ============================================
#
# from langchain.chains.question_answering import load_qa_chain
#
# def get_answer_with_chain(vector_store, question):
#     docs = vector_store.similarity_search(question, k=3)
#
#     llm = ChatOpenAI(
#         model="gpt-4o-mini",
#         base_url=GITHUB_MODELS_URL,
#         api_key=GITHUB_TOKEN,
#         temperature=0
#     )
#
#     chain = load_qa_chain(llm, chain_type="stuff")
#     answer = chain.run(input_documents=docs, question=question)
#
#     return answer, docs
#
# ============================================
# END OF CHAIN METHOD
# ============================================