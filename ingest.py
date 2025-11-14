# Nama File: ingest.py
# Versi Final - Menggunakan Model Embedding yang Lebih Kuat

import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
import os
import sys
import shutil

# --- KONFIGURASI ---
GIZI_CSV_PATH = "dataset_nilai_gizi.csv"
AKG_CSV_PATH = "dataset_akg.csv"
BULKING_CSV_PATH = "tabel_bulking.csv"
DIET_CSV_PATH = "tabel_diet.csv"

DB_PERSIST_PATH = "vector_db"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
CHUNK_SIZE = 500 # Ukuran chunk bisa kita normalkan kembali
CHUNK_OVERLAP = 50

def load_and_process_data():
    """
    Memuat dan memproses semua 4 dataset menjadi format Dokumen LangChain.
    """
    all_documents = []
    
    # 1. Proses dataset_nilai_gizi.csv
    df_gizi = pd.read_csv(GIZI_CSV_PATH)
    print(f"Memproses {len(df_gizi)} data gizi makanan...")
    for _, row in df_gizi.iterrows():
        keywords = []
        protein_val = row.get('Protein (g)', 0)
        kalori_val = row.get('Kalori (kcal)', 0)

        if protein_val > 20: keywords.extend(["tinggi protein", "baik untuk bulking", "membangun otot"])
        if kalori_val < 150 and kalori_val > 0: keywords.extend(["rendah kalori", "baik untuk diet", "menurunkan berat badan"])
        
        deskripsi_tambahan = f"Saran penggunaan: Makanan ini cocok untuk tujuan {', '.join(keywords)}." if keywords else ""
        page_content = (
            f"Informasi gizi untuk makanan bernama {row['Nama Makanan']}: "
            f"Kalori sebesar {row['Kalori (kcal)']} kcal, Protein {row['Protein (g)']} gram, "
            f"Karbohidrat {row['Karbohidrat (g)']} gram, dan Lemak {row['Lemak (g)']} gram. "
            f"{deskripsi_tambahan}"
        )
        all_documents.append(Document(page_content=page_content.strip()))

    # 2. Proses dataset_akg.csv
    df_akg = pd.read_csv(AKG_CSV_PATH)
    print(f"Memproses {len(df_akg)} data Angka Kecukupan Gizi (AKG)...")
    for _, row in df_akg.iterrows():
        page_content = (
            f"Rekomendasi Angka Kecukupan Gizi (AKG) untuk menjaga kesehatan umum bagi kelompok umur {row['Umur']} dengan jenis kelamin {row['Jenis Kelamin']} adalah: "
            f"Energi {row['Calories']} kkal, Protein {row['Protein']} gram, "
            f"Lemak {row['Fat ']} gram, dan Karbohidrat {row['Carbs']} gram."
        )
        all_documents.append(Document(page_content=page_content.strip()))

    # 3. Proses tabel_bulking.csv
    df_bulking = pd.read_csv(BULKING_CSV_PATH)
    print(f"Memproses {len(df_bulking)} data target gizi untuk bulking...")
    for _, row in df_bulking.iterrows():
        page_content = (
            f"Rekomendasi target gizi harian untuk tujuan BULKING (menaikkan massa otot) bagi {row['Jenis Kelamin']} dengan rentang umur {row['Umur']} adalah: "
            f"Target Kalori sekitar {row['Calories']} kcal per hari, "
            f"Target Protein sekitar {row['Protein']} gram per hari, "
            f"Target Lemak sekitar {row['Fat']} gram per hari, "
            f"dan Target Karbohidrat sekitar {row['Carbs']} gram per hari. "
            f"Perhitungan ini menggunakan asumsi berat badan sekitar {row['Asumsi Berat Badan (kg)']} kg."
        )
        all_documents.append(Document(page_content=page_content.strip()))

    # 4. Proses tabel_diet.csv
    df_diet = pd.read_csv(DIET_CSV_PATH)
    print(f"Memproses {len(df_diet)} data target gizi untuk diet...")
    for _, row in df_diet.iterrows():
        page_content = (
            f"Rekomendasi target gizi harian untuk tujuan DIET (menurunkan berat badan) bagi {row['Jenis Kelamin']} dengan rentang umur {row['Umur']} adalah: "
            f"Target Kalori sekitar {row['Calories']} kcal per hari, "
            f"Target Protein sekitar {row['Protein']} gram per hari, "
            f"Target Lemak sekitar {row['Fat']} gram per hari, "
            f"dan Target Karbohidrat sekitar {row['Carbs']} gram per hari. "
            f"Perhitungan ini menggunakan asumsi berat badan sekitar {row['Asumsi Berat Badan (kg)']} kg."
        )
        all_documents.append(Document(page_content=page_content.strip()))
        
    return all_documents

def create_knowledge_base():
    """Membangun ulang knowledge base dari 4 dataset."""
    if os.path.exists(DB_PERSIST_PATH):
        print(f"🧹 Menghapus database lama di '{DB_PERSIST_PATH}' untuk build ulang...")
        shutil.rmtree(DB_PERSIST_PATH)

    print("🚀 Memulai proses pembuatan knowledge base baru...")
    try:
        all_documents = load_and_process_data()
        print(f"\n📄 Berhasil memproses total {len(all_documents)} dokumen dari 4 file.")
    except KeyError as e:
        print(f"❌ ERROR 'KeyError': Nama kolom {e} tidak ditemukan. Jalankan 'cek_kolom.py' untuk validasi.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ ERROR saat memuat atau memproses data: {e}")
        sys.exit(1)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    splits = text_splitter.split_documents(all_documents)
    print(f"📚 Dokumen berhasil dibagi menjadi {len(splits)} potongan (chunks).")

    print(f"🧠 Memuat model embedding baru: {EMBEDDING_MODEL}...")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device': 'cpu'})

    print(f"💾 Menyimpan vektor ke direktori: {DB_PERSIST_PATH}...")
    Chroma.from_documents(documents=splits, embedding=embedding_model, persist_directory=DB_PERSIST_PATH)
    
    print("\n🎉 Proses Selesai! Knowledge base yang akurat telah berhasil dibuat dengan embedding baru.")

if __name__ == "__main__":
    create_knowledge_base()