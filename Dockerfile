# File: Dockerfile (Final Versi Groq)

# 1. Gunakan base image Python yang ringan
FROM python:3.11-slim

# 2. Set variabel environment untuk port
ENV PORT 8080
WORKDIR /app

# 3. Salin requirements.txt dan install dependensi
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Salin sisa file proyek (termasuk vector_db)
COPY . .

# 5. Jalankan server FastAPI
CMD ["uvicorn", "main_api:app", "--host", "0.0.0.0", "--port", "8080"]