import streamlit as st
import tempfile
import os
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Multi-Document AI Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

.stChatMessage {
    border-radius: 15px;
    padding: 12px;
    margin-bottom: 12px;
}

[data-testid="stSidebar"] {
    background-color: #161A23;
}

.chat-title {
    font-size: 42px;
    font-weight: bold;
    color: #FFFFFF;
    text-align: center;
    margin-bottom: 5px;
}

.chat-subtitle {
    text-align: center;
    color: #A0A0A0;
    margin-bottom: 25px;
}

.user-bubble {
    background-color: #2563EB;
    padding: 14px;
    border-radius: 14px;
    color: white;
}

.assistant-bubble {
    background-color: #1E293B;
    padding: 14px;
    border-radius: 14px;
    color: white;
}

.small-text {
    font-size: 13px;
    color: gray;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ---------------- #
st.markdown(
    '<div class="chat-title">📚 Multi-Document AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="chat-subtitle">Upload multiple documents and chat with them intelligently using Gemini + LangChain</div>',
    unsafe_allow_html=True
)

# ---------------- SESSION STATE ---------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "document_names" not in st.session_state:
    st.session_state.document_names = []

# ---------------- SIDEBAR ---------------- #
with st.sidebar:

    st.markdown("## ⚙️ Configuration")

    google_api_key = st.text_input(
        "🔑 Google Gemini API Key",
        type="password",
        value="AIzaSyB-rmIo2ztttfkosakMzK-6xDaYtCwSbw8",
        placeholder="Paste your API key here..."
    )

    if "rag_models" not in st.session_state:
        st.session_state.rag_models = ["gemini-1.5-flash", "gemini-pro", "gemini-1.0-pro"]
        
    if st.button("🔄 Auto-Detect Models"):
        if google_api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=google_api_key)
                fetched = [m.name.replace("models/", "") for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
                if fetched:
                    st.session_state.rag_models = fetched
            except Exception as e:
                st.error(f"Could not auto-detect models: {e}")

    model_name = st.selectbox("🤖 Model Name", st.session_state.rag_models)

    uploaded_files = st.file_uploader(
        "📄 Upload Documents",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    process_btn = st.button(
        "🚀 Process Documents",
        use_container_width=True
    )

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()



    st.markdown("---")

    st.markdown("### 📌 Features")
    st.markdown("""
    ✅ ChatGPT-like UI
    ✅ Multi-Document Support (PDF & TXT)
    ✅ Conversation Memory
    ✅ Vector Search (FAISS)
    ✅ Google Gemini Integration
    ✅ Responsive Layout
    """)

    if st.session_state.document_names:
        st.markdown("---")
        st.success("📄 Loaded Files:\n" + "".join([f"\n- {name}" for name in st.session_state.document_names]))

# ---------------- PROCESS DOCUMENT ---------------- #
if process_btn:

    if not google_api_key:
        st.error("Please enter Google Gemini API Key")

    elif not uploaded_files:
        st.error("Please upload at least one document")

    else:

        try:

            with st.spinner("📚 Processing documents..."):
                
                all_docs = []
                st.session_state.document_names = []

                for uploaded_file in uploaded_files:
                    file_extension = os.path.splitext(uploaded_file.name)[1]

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=file_extension
                    ) as tmp_file:

                        tmp_file.write(uploaded_file.read())
                        temp_path = tmp_file.name

                    # ---------- LOAD FILE ----------
                    if uploaded_file.type == "application/pdf":
                        loader = PyPDFLoader(temp_path)
                    else:
                        loader = TextLoader(temp_path)

                    documents = loader.load()

                    # ---------- TEXT SPLITTER ----------
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    docs = splitter.split_documents(documents)
                    all_docs.extend(docs)
                    st.session_state.document_names.append(uploaded_file.name)
                    
                    # Clean up temporary file
                    os.remove(temp_path)

                if len(all_docs) > 0:
                    # ---------- EMBEDDINGS ----------
                    embeddings = HuggingFaceEmbeddings(
                        model_name="all-MiniLM-L6-v2"
                    )

                    # ---------- VECTOR STORE ----------
                    vectorstore = FAISS.from_documents(
                        all_docs,
                        embeddings
                    )

                    # ---------- LLM ----------
                    llm = ChatGoogleGenerativeAI(
                        model=model_name,
                        google_api_key=google_api_key,
                        temperature=0.3
                    )

                    # ---------- QA CHAIN ----------
                    qa_chain = ConversationalRetrievalChain.from_llm(
                        llm=llm,
                        retriever=vectorstore.as_retriever()
                    )

                    st.session_state.qa_chain = qa_chain

                    st.success("✅ Documents processed successfully!")
                else:
                    st.warning("No readable content found in the uploaded documents.")

        except Exception as e:
            st.error(f"Error: {str(e)}")

# ---------------- EMPTY SCREEN ---------------- #
if len(st.session_state.messages) == 0:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("📄 Upload multiple PDFs or TXT files")

    with col2:
        st.info("💬 Ask intelligent questions across all docs")

    with col3:
        st.info("⚡ Get contextual AI answers")

# ---------------- CHAT HISTORY ---------------- #
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":
            st.markdown(
                f"""
                <div class="user-bubble">
                {message["content"]}
                </div>
                """,
                unsafe_allow_html=True
            )

        else:
            st.markdown(
                f"""
                <div class="assistant-bubble">
                {message["content"]}
                </div>
                """,
                unsafe_allow_html=True
            )

# ---------------- USER INPUT ---------------- #
prompt = st.chat_input("💬 Ask something about your documents...")

if prompt:

    # ---------- SAVE USER MESSAGE ----------
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
            "time": datetime.now().strftime("%H:%M")
        }
    )

    # ---------- DISPLAY USER MESSAGE ----------
    with st.chat_message("user"):
        st.markdown(
            f"""
            <div class="user-bubble">
            {prompt}
            </div>
            """,
            unsafe_allow_html=True
        )

    # ---------- CHECK DOCUMENT ----------
    if st.session_state.qa_chain is None:

        response = "⚠️ Please upload and process documents first."

        with st.chat_message("assistant"):
            st.markdown(
                f"""
                <div class="assistant-bubble">
                {response}
                </div>
                """,
                unsafe_allow_html=True
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response,
                "time": datetime.now().strftime("%H:%M")
            }
        )

    else:

        try:

            with st.spinner("🤖 Thinking..."):

                # ---------- CREATE CHAT HISTORY ----------
                chat_history = []

                for i in range(0, len(st.session_state.messages)-1, 2):

                    if i + 1 < len(st.session_state.messages):

                        user_msg = st.session_state.messages[i]["content"]
                        assistant_msg = st.session_state.messages[i+1]["content"]

                        chat_history.append(
                            (user_msg, assistant_msg)
                        )

                # ---------- GET RESPONSE ----------
                result = st.session_state.qa_chain.invoke(
                    {
                        "question": prompt,
                        "chat_history": chat_history
                    }
                )

                response = result["answer"]

                # ---------- DISPLAY RESPONSE ----------
                with st.chat_message("assistant"):

                    st.markdown(
                        f"""
                        <div class="assistant-bubble">
                        {response}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # ---------- SAVE RESPONSE ----------
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response,
                        "time": datetime.now().strftime("%H:%M")
                    }
                )

        except Exception as e:
            st.error(f"Error: {str(e)}")

# ---------------- FOOTER ---------------- #
st.markdown("---")
st.markdown(
    """
    <center>
    <span class="small-text">
    Built with ❤️ using Streamlit + LangChain + Gemini
    </span>
    </center>
    """,
    unsafe_allow_html=True
)
