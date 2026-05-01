# Enterprise Multi-Document RAG

This is an industrial-grade Retrieval-Augmented Generation (RAG) architecture built to handle large-scale knowledge bases. It can ingest multiple documents simultaneously, create a unified vector space, and synthesize answers by cross-referencing information distributed across various files.

## 🚀 Features
- **Batch Processing:** Upload and process multiple PDFs and Text files at the exact same time.
- **Cross-Document Querying:** The system correlates data points across different documents to provide comprehensive, multi-source answers.
- **Local Vectorization:** Uses HuggingFace's open-source embedding models for fast, free, and private document processing.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
- **Vector Database:** FAISS
- **Framework:** LangChain
- **LLM:** Google Generative AI (`ChatGoogleGenerativeAI`)

## 🏃 How to Run
1. Install dependencies from the root `requirements.txt`.
2. Run the application:
   ```bash
   streamlit run app.py
   ```
3. Upload multiple documents, click "Process Documents", and start querying your custom knowledge base!
