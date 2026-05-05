# 📄 PDF Q&A System

An AI-powered application that lets you upload any PDF and ask 
questions about it in natural language — powered by RAG architecture.

## 🚀 Demo
![App Screenshot](screenshot.png)

## 🛠️ Tech Stack
- **LangChain** — RAG pipeline orchestration
- **Groq (LLaMA3)** — LLM for answer generation  
- **ChromaDB** — Vector database for semantic search
- **HuggingFace Embeddings** — Text to vector conversion
- **Streamlit** — Web UI
- **Python** — Core language

## ⚙️ Architecture
```
PDF → Extract Text → Chunk → Embed → ChromaDB
                                         ↓
User Question → Embed → Search ChromaDB → Top Chunks
                                         ↓
                              Groq LLaMA3 → Answer
```

## 🔧 How to Run Locally

1. Clone the repo
```bash
git clone https://github.com/yourusername/pdf-qa-system.git
cd pdf-qa-system
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Add your Groq API key
```bash
# Create a .env file
GROQ_API_KEY=your_key_here
```

4. Run the app
```bash
streamlit run app.py
```

## 💡 Features
- Upload any PDF document
- Ask questions in natural language
- Chat history maintained during session
- Powered by free Groq API
