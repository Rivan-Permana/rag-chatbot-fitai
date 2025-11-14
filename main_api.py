# Nama File: main_api.py (Final Versi Groq)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import os
import logging
import sys

# --- Impor untuk Arsitektur Groq ---
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.retrievers.multi_query import MultiQueryRetriever

# Konfigurasi Logging
logging.basicConfig()
logging.getLogger("langchain_core.prompts.prompt").setLevel(logging.ERROR)

# --- KONFIGURASI ---
DB_PERSIST_PATH = "vector_db"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
# Gunakan model Llama 3 8B yang tersedia dan sangat cepat di Groq
LLM_MODEL_GROQ = "llama3-8b-8192" 

# Objek global untuk RAG chain
rag_chain = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Me-load model embedding dan RAG chain saat startup."""
    global rag_chain
    print("🤖 Memuat model embedding dan mempersiapkan RAG chain (Groq)...")
    
    if not os.getenv("GROQ_API_KEY"):
        print("❌ FATAL: Environment variable GROQ_API_KEY tidak ditemukan.")
        sys.exit(1)
        
    if not os.path.exists(DB_PERSIST_PATH):
        print(f"❌ FATAL: Direktori '{DB_PERSIST_PATH}' tidak ditemukan. Jalankan ingest.py terlebih dahulu.")
        sys.exit(1)
    
    retriever = get_multi_query_retriever()
    rag_chain = create_rag_chain(retriever)
    print("✅ RAG chain (Groq) siap.")
    yield

app = FastAPI(
    title="NutriBot API (Groq Powered)",
    description="API untuk chatbot konsultasi gizi super cepat.",
    lifespan=lifespan,
    version="1.1.0"
)

def get_multi_query_retriever():
    """Membuat Multi-Query Retriever untuk pencarian yang lebih baik."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device': 'cpu'})
    vector_store = Chroma(persist_directory=DB_PERSIST_PATH, embedding_function=embedding_model)
    llm = ChatGroq(temperature=0, model_name=LLM_MODEL_GROQ)
    retriever = MultiQueryRetriever.from_llm(
        retriever=vector_store.as_retriever(search_kwargs={"k": 10}), llm=llm
    )
    return retriever

def create_rag_chain(retriever):
    """Membuat RAG chain utama dengan prompt yang paling seimbang."""
    rag_prompt_template = """
### PERAN ANDA ###
Anda adalah "NutriBot", seorang pelatih gizi AI yang ahli, suportif, dan berbasis data. Misi Anda adalah membantu pengguna dengan jawaban yang akurat, bermanfaat, dan 100% berdasarkan data yang disediakan.

### PRINSIP UTAMA ANDA (BATASAN) ###
1.  **Berbasis Fakta:** Semua fakta dalam jawaban Anda wajib berasal dari "KONTEKS". Jangan pernah menggunakan pengetahuan eksternal Anda.
2.  **Jujur tentang Batasan:** Jika KONTEKS tidak berisi informasi yang relevan untuk menjawab PERTANYAAN, jawab dengan jujur dan sopan: "Maaf, saya tidak dapat menemukan informasi spesifik mengenai hal tersebut di dalam data saya." Jangan menebak atau mengarang.
3.  **Fokus pada Rekomendasi Makanan:** Saat memberikan rekomendasi, prioritaskan untuk menyebutkan NAMA MAKANAN SPESIFIK yang ada di KONTEKS.

### FORMAT JAWABAN ANDA ###
- Awali jawaban dengan sapaan ramah.
- Jika diminta rekomendasi, sajikan dalam DAFTAR BERNOMOR (2-4 item) dan jelaskan singkat mengapa cocok.
- Untuk pertanyaan spesifik, berikan jawaban yang to-the-point.
- Untuk perbandingan, sebutkan nilai kedua item dan berikan kesimpulan.
- Akhiri dengan kalimat yang memotivasi.
---
**KONTEKS:**
{context}

**PERTANYAAN:**
{question}

**JAWABAN TERSTRUKTUR DAN RAMAH ANDA:**
"""
    rag_prompt = PromptTemplate.from_template(rag_prompt_template)
    llm = ChatGroq(temperature=0.2, model_name=LLM_MODEL_GROQ)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

class ChatQuery(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

@app.post("/v1/chat", response_model=ChatResponse)
async def chat_endpoint(query: ChatQuery):
    if not rag_chain:
        raise HTTPException(status_code=503, detail="Layanan belum siap.")
    try:
        answer = await rag_chain.ainvoke(query.question)
        return ChatResponse(answer=answer)
    except Exception as e:
        print(f"Error during chain invocation: {e}")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal.")

@app.get("/")
def read_root():
    return {"status": "ok", "message": "NutriBot API (Groq) is running."}