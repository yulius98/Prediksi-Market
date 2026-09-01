# Python 3.12 - kompatibel dengan TensorFlow
FROM python:3.12-slim

WORKDIR /app

# Install dependensi sistem (opsional, untuk build wheel)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dan install dependency Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy kode aplikasi
COPY main.py .
COPY pipeline.py .
COPY validation.py .
COPY sentiment.py .
COPY app.py .

# Buat direktori untuk model dan scaler (persistence via volume)
RUN mkdir -p models scalers

# Expose port Streamlit
EXPOSE 8501

# Jalankan Streamlit - bind ke 0.0.0.0 agar bisa diakses dari host
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
