# =============================================================
#  Dockerfile — Sentiment Analysis Project
# =============================================================
#  This file defines how to build a Docker container for
#  the Sentiment Analysis API (FastAPI) and UI (Streamlit)
#
#  Build image : docker build -t sentiment-app .
#  Run container: docker-compose up
# =============================================================


# ── Base Image ────────────────────────────────────────────────
# We use Python 3.10 slim — smaller than full Python image
# slim = no unnecessary packages, reduces image size significantly
FROM python:3.10-slim


# ── Maintainer Info ───────────────────────────────────────────
LABEL maintainer="Shivam Pandey"
LABEL description="Sentiment Analysis API using BERT + LoRA"
LABEL version="1.0.0"


# ── Environment Variables ─────────────────────────────────────
# Prevents Python from writing .pyc bytecode files (saves space)
ENV PYTHONDONTWRITEBYTECODE=1

# Prevents Python from buffering stdout/stderr
# This ensures logs appear immediately in Docker logs
ENV PYTHONUNBUFFERED=1

# Disables HuggingFace progress bars in logs (cleaner output)
ENV TRANSFORMERS_VERBOSITY=error

# HuggingFace cache directory inside container
# Models downloaded from HuggingFace are stored here
ENV HF_HOME=/app/hf_cache


# ── Working Directory ─────────────────────────────────────────
# All subsequent commands run from /app inside the container
# This is where our project files will live
WORKDIR /app


# ── System Dependencies ───────────────────────────────────────
# Install system packages needed by Python libraries
# --no-install-recommends keeps image size small
# rm -rf /var/lib/apt/lists/* cleans up apt cache after install
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*


# ── Python Dependencies ───────────────────────────────────────
# Copy requirements.txt FIRST before copying rest of code
# This is a Docker best practice — if requirements don't change,
# Docker uses cached layer and skips reinstalling packages
# (Makes rebuilds much faster during development)
COPY requirements.txt .

# Install Python packages
# --no-cache-dir saves disk space by not caching pip downloads
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# ── Copy Project Files ────────────────────────────────────────
# Copy all project files into /app inside the container
# .dockerignore file controls what gets excluded (like __pycache__)
COPY . .


# ── Create Necessary Directories ─────────────────────────────
# models/ → where BERT LoRA model files will be stored
# hf_cache/ → HuggingFace model cache
RUN mkdir -p /app/models /app/hf_cache


# ── Expose Ports ──────────────────────────────────────────────
# Port 8000 → FastAPI backend
# Port 8501 → Streamlit frontend
# EXPOSE is documentation — actual port binding is in docker-compose.yml
EXPOSE 8000
EXPOSE 8501


# ── Health Check ──────────────────────────────────────────────
# Docker checks this every 30s to verify container is healthy
# If /health endpoint returns 200, container is marked healthy
# --interval  : check every 30 seconds
# --timeout   : wait 10 seconds for response
# --retries   : mark unhealthy after 3 failed checks
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1


# ── Start Command ─────────────────────────────────────────────
# This runs when container starts
# We use a shell script to start both FastAPI & Streamlit
# The & runs FastAPI in background, Streamlit in foreground
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
