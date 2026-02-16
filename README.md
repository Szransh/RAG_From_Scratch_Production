# 🧠🚀 **Hybrid retrieval and verification-aware production RAG framework** ⚡

<p align="center"><b>Hybrid Retrieval • Cross-Encoder Reranking • Verification-Aware Generation • Hallucination Risk Modeling</b></p>

<p align="center">
Production-ready Retrieval-Augmented Generation pipeline built for scalable document QA, reliability experimentation, and real-world deployment.
</p>

---

# 🧩 Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Framework-LangGraph-111111?style=for-the-badge">
  <img src="https://img.shields.io/badge/LangChain-Retrieval-121212?style=for-the-badge&logo=chainlink&logoColor=white">
  <img src="https://img.shields.io/badge/VectorStore-FAISS-F3722C?style=for-the-badge">
  <img src="https://img.shields.io/badge/Provider-Groq_|_OpenAI-7B2CBF?style=for-the-badge">
  <img src="https://img.shields.io/badge/Ollama-Local_LLM-black?style=for-the-badge">
  <img src="https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge">
</p>

---

# 📊 Project Status

<p align="center">
  <img src="https://img.shields.io/badge/Status-Production_Ready-success?style=for-the-badge">
  <img src="https://img.shields.io/badge/License-MIT-8AC926?style=for-the-badge">
  <img src="https://img.shields.io/badge/Paper-arXiv:2401.15884-b31b1b?style=for-the-badge">
</p>

---

# ⭐ Quick Links

<p align="center">
<a href="#-overview">Overview</a> •
<a href="#-production-architecture">Architecture</a> •
<a href="#-core-features">Features</a> •
<a href="#-installation">Install</a> •
<a href="#-usage">Usage</a> •
<a href="#-roadmap">Roadmap</a>
</p>

---

## 📌 Overview

This repository provides a **production-ready Retrieval-Augmented Generation (RAG) system** designed for:

* Enterprise document question answering
* High-reliability LLM pipelines
* Hybrid retrieval experimentation
* Low-latency deployment using Groq LLaMA3
* Structured, verifiable AI outputs

The architecture combines dense vector retrieval, sparse keyword search, reranking, and post-generation verification to reduce hallucinations and improve answer grounding.

---

## 🧱 Production Architecture

```text id="fr1eat"
User Query
   ↓
Multi-Query Expansion
   ↓
Dense Retrieval (FAISS) + Sparse Retrieval (BM25)
   ↓
Reciprocal Rank Fusion (RRF)
   ↓
Cross-Encoder Reranking
   ↓
Grounded LLM Generation
   ↓
Verification + Faithfulness Scoring
   ↓
Confidence + Hallucination Risk
   ↓
Structured Output (JSON)
```

---

## ✨ Core Features

### 🔎 Hybrid Retrieval

* FAISS dense semantic search
* BM25 keyword retrieval
* Multi-query expansion
* Reciprocal Rank Fusion (RRF)
* Cross-encoder reranking

### 🤖 Generation Layer

* Groq LLaMA3 (free-tier friendly)
* OpenAI API support
* Local LLMs via Ollama
* Streaming token output
* Structured JSON responses

### 🛡 Reliability & Safety

* Answer verification pipeline
* Faithfulness scoring
* Confidence estimation
* Hallucination risk modeling
* Similarity threshold filtering

### 📊 Evaluation & Benchmarking

* Precision@k
* Recall@k
* MRR
* nDCG@k
* Latency tracking

---

## 📂 Project Structure

```text id="ucd99n"
rag_system/
│
├── config/
├── ingestion/
├── chunking/
├── embeddings/
├── indexing/
├── retrieval/
├── reranking/
├── generation/
├── evaluation/
└── main.py

data/
storage/
.env
requirements.txt
README.md
```

---

## 🛠 Installation

### 🚀 Clone Repository

```bash id="6o7k9w"
git clone https://github.com/yourusername/industrial-rag-system.git
cd industrial-rag-system
```

### 🐍 Create Virtual Environment

```bash id="bk7bzm"
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

### 📦 Install Dependencies

```bash id="xky68q"
pip install -r requirements.txt
```

---

## 🔑 Environment Configuration

```env id="ioa70n"
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=optional_key
```

---

## ▶ Usage

### 📂 Add Documents

Place files in `data/`.

Supported formats:

* PDF
* TXT
* CSV
* DOCX
* XLSX
* JSON

### ▶ Run Pipeline

```bash id="pibux5"
python -m rag_system.main
```

### 🔄 Streaming Mode

```id="xow16f"
STREAMING_MODE = True
```

---

## 🧾 Structured Output Example

```json id="9lz3o5"
{
  "answer": "Refunds are allowed within 30 days. [DOC_1]",
  "citations": ["DOC_1"],
  "confidence": 0.87,
  "hallucination_risk": 0.12,
  "verified": true
}
```

---

## ⚙️ Production Design Notes

* Incremental file hashing
* Embedding caching
* Persistent FAISS indexing
* Unicode-safe hashing
* Modular LLM switching
* Pydantic v2 validation

---

## 📈 Roadmap

* [ ] FastAPI deployment layer
* [ ] Async retrieval pipeline
* [ ] GPU reranking
* [ ] Retrieval visualization dashboard
* [ ] Continuous evaluation loop
* [ ] Dockerized production setup

---

## ⚖ License

Distributed under the **MIT License**.

---

## 📚 Citation (Suggested)

```bibtex id="e6n23m"
@software{production_rag_system,
  title  = {Hybrid retrieval and verification-aware production RAG framework},
  author = {Shreyansh Jain},
  year   = {2026},
  description = {Hybrid retrieval and verification-aware production RAG framework}
}
```
