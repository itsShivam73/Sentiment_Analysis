# 🎭 Sentiment Analysis — BERT & DistilBERT with LoRA

> Fine-tuned BERT and DistilBERT using LoRA (Parameter Efficient Fine-Tuning) on a combined IMDb + Amazon Reviews dataset. Compared both models across multiple metrics and deployed the best model via FastAPI + Streamlit with Docker.

---

## 📊 Results

| Model | Accuracy | F1 Score | ROC AUC | Inference Time |
|---|---|---|---|---|
| **BERT-base-cased + LoRA** | **89.64%** | **0.8964** | **0.9638** | 32.74s |
| DistilBERT-uncased + LoRA | 89.04% | 0.8904 | 0.9612 | 17.18s |

✅ **Winner → BERT-base-cased + LoRA** (deployed for production)

---

## 🏗️ Project Architecture

```
sentiment-analysis/
├── notebooks/
│   ├── 01_data_preprocessing.ipynb    ← IMDb + Amazon dataset prep
│   ├── 02_bert_lora.ipynb             ← BERT + LoRA fine-tuning
│   ├── 03_distilbert_lora.ipynb       ← DistilBERT + LoRA fine-tuning
│   └── 04_comparison.ipynb            ← Metrics comparison & evaluation
├── models/
│   └── bert_lora_final/               ← Saved BERT + LoRA model
├── main.py                            ← FastAPI backend
├── streamlit_app.py                   ← Streamlit frontend UI
├── Dockerfile                         ← Docker container config
├── docker-compose.yml                 ← Multi-service orchestration
├── requirements.txt                   ← Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Models** | BERT-base-cased, DistilBERT-base-uncased |
| **Fine-tuning** | LoRA via PEFT (r=16, alpha=32) |
| **Framework** | HuggingFace Transformers, PyTorch |
| **Backend API** | FastAPI + Uvicorn |
| **Frontend UI** | Streamlit |
| **Deployment** | Docker + Docker Compose |
| **Training** | Kaggle T4 x2 GPU |
| **Dataset** | IMDb Reviews + Amazon Polarity (50K samples) |

---

## 📦 Dataset

| Source | Samples | Domain |
|---|---|---|
| IMDb Reviews | 25,000 | Movie Reviews |
| Amazon Polarity | 25,000 | Product Reviews |
| **Combined** | **50,000** | **Balanced (50% pos / 50% neg)** |

**Split:** 80% Train / 10% Validation / 10% Test

---

## 🔬 Model Details

### Why LoRA?
Full fine-tuning BERT (108M parameters) on limited GPU is expensive. LoRA freezes base model weights and trains only low-rank adapter layers (~1-2M parameters), achieving comparable accuracy with a fraction of compute.

```
Full Fine-tuning  → 108,000,000 trainable parameters
LoRA Fine-tuning  →   1,300,000 trainable parameters  (98.8% reduction)
```

### LoRA Configuration
```python
LoraConfig(
    r             = 16,              # Low-rank dimension
    lora_alpha    = 32,              # Scaling factor
    target_modules= ["query","value"], # Apply to attention layers
    lora_dropout  = 0.1,             # Regularization
    task_type     = TaskType.SEQ_CLS # Sequence classification
)
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Git
- Docker (optional)

### 1. Clone the Repository
```bash
git clone https://github.com/shivampandey9369/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Model
Download the trained BERT + LoRA model from Kaggle and place it in:
```
models/bert_lora_final/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

### 5. Run FastAPI Backend
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Run Streamlit Frontend
```bash
# Open new terminal
streamlit run streamlit_app.py
```

### 7. Open in Browser
```
FastAPI Docs  → http://localhost:8000/docs
Streamlit UI  → http://localhost:8501
```

---

## 🐳 Docker Deployment

```bash
# Build and start all services
docker-compose up --build

# Stop all services
docker-compose down
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info & health |
| GET | `/health` | Model status check |
| POST | `/predict` | Predict sentiment |

### Example Request
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "This movie was absolutely amazing!"}'
```

### Example Response
```json
{
    "text": "This movie was absolutely amazing!",
    "sentiment": "POSITIVE",
    "confidence": 0.9823,
    "inference_time_ms": 45.23
}
```

---

## 📈 Training Configuration

```python
TrainingArguments(
    num_train_epochs            = 5,
    per_device_train_batch_size = 16,
    learning_rate               = 2e-4,
    fp16                        = True,
    evaluation_strategy         = "steps",
    eval_steps                  = 500,
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1",
)
```

---

## 📉 Training Curves

| Epoch | Train Loss | Val Accuracy | Val F1 |
|---|---|---|---|
| 1 | 1.285 | 87.72% | 0.877 |
| 2 | 1.160 | 88.50% | 0.884 |
| 3 | 0.975 | 89.76% | 0.897 |
| 4 | 0.936 | 90.10% | 0.900 |
| 5 | 0.890 | 90.06% | 0.900 |

---

## 🎓 About

**Author:** Shivam Pandey
**Education:** BSc Computer Science — University of Mumbai
**Certification:** Diploma in Data Science — IIT Madras

---

## 📄 License

This project is licensed under the MIT License.
