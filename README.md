# Hebrew Songs RAG (POC) 🎵

Proof-of-Concept Retrieval-Augmented Generation (RAG) pipeline built on a single Hebrew song.

---

## Overview

This project demonstrates a Proof-of-Concept (POC) implementation of a hybrid retrieval pipeline over Hebrew song lyrics.

The system was built to explore retrieval techniques in Hebrew NLP, combining lexical and semantic search methods.

Current scope:
- Built and tested on a single scraped Hebrew song
- Designed as a technical exploration, not a production-ready system

---

## What This Project Demonstrates

- End-to-end retrieval pipeline architecture
- Text preprocessing for Hebrew lyrics
- BM25 lexical search
- Semantic retrieval using embeddings
- Hybrid ranking (BM25 + semantic similarity)
- Query-based chunk retrieval

---

## Architecture (POC Design)

1. Song scraping (Firecrawl) — scraping logic not included in repository  
2. Text cleaning & chunking  
3. BM25 index construction  
4. Embedding generation (SentenceTransformers)  
5. Hybrid retrieval for user queries  

The repository includes only:
- Processed data for a single song (for demonstration)
- Retrieval pipeline implementation

The scraping logic was intentionally excluded to avoid potential copyright concerns.

---

## Technologies Used

- Python
- NumPy
- rank-bm25
- SentenceTransformers


---

## Limitations

- Evaluated on a single song only
- No fine-tuning performed
- No handling of ניקוד (diacritics)
- No morphological normalization beyond basic preprocessing
- No evaluation metrics (recall@k / MRR)

This project is intended as an architectural and technical exploration rather than a full-scale production system.

---

## Future Improvements

- Scaling to a full Hebrew lyrics corpus
- Morphological normalization (prefix/suffix handling)
- Diacritics normalization
- Fine-tuned Hebrew embedding models
- Integration with a vector database (FAISS / Pinecone)
- Adding LLM-based answer generation layer

---

## Project Structure

## Architecture Diagram

![RAG Architecture](architecture.png)