# 📚 RAG AI Assistant: Deep Learning Knowledge Base

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/Framework-LangChain-green?logo=chainlink&logoColor=white)
![Pinecone](https://img.shields.io/badge/Vector_DB-Pinecone-blue?logo=pinecone&logoColor=white)
![OpenAI](https://img.shields.io/badge/LLM-OpenAI-black?logo=openai&logoColor=white)

## 📌 Project Overview
An advanced Retrieval-Augmented Generation (RAG) system engineered to ingest, chunk, and query dense technical documentation. This project utilizes the comprehensive textbook *"Dive into Deep Learning"* as its foundational knowledge base, enabling an AI assistant to provide highly accurate, context-aware answers to complex machine learning queries without hallucinating.

## 🧠 Technical Architecture & Workflow

This system bypasses the context window limitations of standard LLMs by implementing a robust semantic search pipeline:

1. **Document Ingestion & Processing:**
   * Parsed high-density PDF documentation using intelligent text splitting strategies to preserve mathematical and contextual integrity.
2. **Embedding & Vectorization:**
   * Transformed text chunks into high-dimensional embeddings using OpenAI's embedding models.
3. **Vector Database Integration:**
   * Developed dual-compatibility for vector storage: a localized vector store for rapid testing, and a production-grade integration with **Pinecone** for scalable, cloud-based semantic retrieval.
4. **LangChain Orchestration:**
   * Implemented retrieval chains that intercept user queries, perform similarity searches in the vector space, and inject the most relevant context directly into the LLM's prompt.

## 📂 Repository Structure

```text
├── src/
│   ├── ingestar.py             # Local vector DB ingestion pipeline
│   ├── ingestar_pinecone.py    # Cloud (Pinecone) ingestion script
│   ├── consultar.py            # Local RAG inference engine
│   ├── consultar_pinecone.py   # Pinecone-connected RAG inference
│   └── app.py                  # Main execution logic
├── data/
│   └── documentos_fuente/      # Source materials (e.g., Dive into Deep Learning)
├── .gitignore                  # Environment and secret isolation
├── requirements.txt            # Project dependencies
└── README.md                   # System documentation

```

## ⚙️ Setup & Execution

1. **Clone the repository:**
```bash
git clone [https://github.com/DBHRN/rag-ai-assistant.git](https://github.com/DBHRN/rag-ai-assistant.git)
cd rag-ai-assistant

```


2. **Environment Configuration:**
Create a `.env` file in the root directory and securely add your API keys:
```text
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
PINECONE_ENV=your_pinecone_environment

```


3. **Install Dependencies:**
```bash
pip install -r requirements.txt

```


4. **Run the Pipeline:**
* *Step 1:* Run the ingestion script to populate your vector database.
* *Step 2:* Execute the query script to interact with the RAG assistant.



## 🚀 Key Learnings & Engineering Focus

* Mastery of context augmentation to eliminate LLM hallucinations in highly technical domains.
* Practical implementation of vector mathematics for semantic similarity search.
* Cloud database integration (Pinecone) for stateful AI memory.