"""
=============================================================
 Sentiment Analysis API — FastAPI Backend
=============================================================
 Model     : BERT-base-cased + LoRA
 Task      : Binary Sentiment Classification
 Author    : Shivam Pandey
 Tech Stack: FastAPI + HuggingFace Transformers + PEFT
=============================================================
"""

# ── Standard Library ──────────────────────────────────────
import time                          # For measuring inference speed
import os                            # For file path operations

# ── FastAPI ───────────────────────────────────────────────
from fastapi import FastAPI, HTTPException   # Core FastAPI & error handling
from pydantic import BaseModel               # For request/response validation

# ── Deep Learning ─────────────────────────────────────────
import torch                                             # PyTorch
from transformers import AutoTokenizer, AutoModelForSequenceClassification  # HuggingFace
from peft import PeftModel                               # For loading LoRA adapter
import os

# =============================================================
#  Configuration — Change paths here if needed
# =============================================================

# Path to saved BERT + LoRA model
# This folder should contain: adapter_config.json, adapter_model.safetensors,
# tokenizer.json, tokenizer_config.json

MODEL_PATH = r"C:\Users\shivam pandey\Downloads\Sentiment_Analysis\model\bert_lora_final"

# Base model name — must match what was used during fine-tuning
BASE_MODEL_NAME = "google-bert/bert-base-cased"

# Maximum token length — must match training configuration
MAX_LENGTH = 128

# Use GPU if available, otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================
#  FastAPI App Initialization
# =============================================================

app = FastAPI(
    title       = "Sentiment Analysis API",
    description = """
    ## Sentiment Analysis using BERT + LoRA

    This API predicts the sentiment of a given text as **Positive** or **Negative**.

    ### Model Details
    - **Base Model** : bert-base-cased (108M parameters)
    - **Fine-tuning** : LoRA (Low-Rank Adaptation) — only ~1-2M trainable params
    - **Dataset** : IMDb Reviews + Amazon Product Reviews (50,000 samples)
    - **Accuracy** : 89.64% on test set
    - **F1 Score** : 0.8964

    ### How to use
    Send a POST request to `/predict` with a JSON body containing `text` field.
    """,
    version     = "1.0.0",
)


# =============================================================
#  Request & Response Models (Pydantic)
#  These define the expected structure of API input & output
# =============================================================

class PredictRequest(BaseModel):
    """
    Request body for /predict endpoint
    - text: The review or sentence to analyze
    """
    text: str

    # Example shown in Swagger UI
    class Config:
        json_schema_extra = {
            "example": {
                "text": "This movie was absolutely amazing! I loved every moment of it."
            }
        }


class PredictResponse(BaseModel):
    """
    Response body returned by /predict endpoint
    - text       : Original input text
    - sentiment  : Predicted label (POSITIVE or NEGATIVE)
    - confidence : Model's confidence score (0 to 1)
    - inference_time_ms : Time taken for prediction in milliseconds
    """
    text            : str
    sentiment       : str
    confidence      : float
    inference_time_ms: float


# =============================================================
#  Model Loading
#  Runs ONCE when API server starts — not on every request
# =============================================================

# Global variables to hold model & tokenizer
# Loaded at startup so every request doesn't reload them
model     = None
tokenizer = None


@app.on_event("startup")
async def load_model():
    """
    Load BERT + LoRA model and tokenizer when server starts.
    This function runs automatically when FastAPI starts.
    Loading here instead of inside predict() ensures model
    is loaded only once — not on every single API request.
    """
    global model, tokenizer

    print(f"Loading model from: {MODEL_PATH}")
    print(f"Device: {DEVICE}")

    # Step 1 — Load base BERT model
    # We need the base architecture first before loading LoRA weights
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels = 2,
        id2label   = {0: "NEGATIVE", 1: "POSITIVE"},
        label2id   = {"NEGATIVE": 0, "POSITIVE": 1}
    )

    # Step 2 — Load LoRA adapter weights on top of base model
    # PeftModel combines: base BERT + our fine-tuned LoRA adapter
    import os
    print("Files in model path:")
    print(os.listdir(MODEL_PATH))
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)

    # Step 3 — Move model to GPU (if available) for faster inference
    model = model.to(DEVICE)

    # Step 4 — Set model to evaluation mode
    # This disables dropout layers which are only needed during training
    model.eval()

    # Step 5 — Load tokenizer from saved model directory
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    print("✅ Model and tokenizer loaded successfully!")
    print(f"✅ Running on: {DEVICE}")


# =============================================================
#  Helper Function — Predict Sentiment
# =============================================================

def predict_sentiment(text: str):
    """
    Takes raw text input and returns sentiment prediction.

    Steps:
    1. Tokenize input text
    2. Move tensors to GPU/CPU
    3. Run model inference (no gradient computation needed)
    4. Convert logits to probabilities using softmax
    5. Return predicted label and confidence score

    Args:
        text (str): Raw input text to classify

    Returns:
        tuple: (sentiment_label, confidence_score, inference_time_ms)
    """

    # Record start time for measuring inference speed
    start_time = time.time()

    # Step 1 — Tokenize the input text
    # truncation=True  : cuts text longer than max_length
    # padding=max_length: pads shorter text to max_length
    # return_tensors='pt': returns PyTorch tensors
    encoding = tokenizer(
        text,
        truncation     = True,
        max_length     = MAX_LENGTH,
        padding        = "max_length",
        return_tensors = "pt"
    )

    # Step 2 — Move input tensors to same device as model
    input_ids      = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    # Step 3 — Run inference without computing gradients
    # torch.no_grad() saves memory and speeds up inference
    # We don't need gradients during prediction — only during training
    with torch.no_grad():
        outputs = model(
            input_ids      = input_ids,
            attention_mask = attention_mask
        )

    # Step 4 — Convert raw logits to probabilities
    # softmax converts scores like [0.2, 0.8] → probabilities that sum to 1.0
    probabilities = torch.softmax(outputs.logits, dim=-1)

    # Step 5 — Get predicted class (0=NEGATIVE, 1=POSITIVE)
    predicted_class = torch.argmax(probabilities, dim=-1).item()

    # Step 6 — Get confidence score for predicted class
    confidence = probabilities[0][predicted_class].item()

    # Step 7 — Calculate inference time in milliseconds
    inference_time_ms = (time.time() - start_time) * 1000

    # Step 8 — Convert class index to label
    sentiment = "POSITIVE" if predicted_class == 1 else "NEGATIVE"

    return sentiment, round(confidence, 4), round(inference_time_ms, 2)


# =============================================================
#  API Endpoints
# =============================================================

@app.get("/")
async def root():
    """
    Root endpoint — Health check.
    Returns basic API information.
    Visit http://localhost:8000 to confirm API is running.
    """
    return {
        "message"    : "Sentiment Analysis API is running!",
        "model"      : "BERT-base-cased + LoRA",
        "accuracy"   : "89.64%",
        "docs"       : "Visit /docs for interactive API documentation",
        "predict"    : "Send POST request to /predict"
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    Returns status of API and whether model is loaded.
    Useful for Docker health checks and monitoring.
    """
    return {
        "status"       : "healthy",
        "model_loaded" : model is not None,
        "device"       : str(DEVICE)
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Main prediction endpoint.

    Accepts text input and returns sentiment prediction.

    - **Input** : JSON with `text` field
    - **Output** : sentiment (POSITIVE/NEGATIVE), confidence score, inference time

    Example Request:
    ```json
    {
        "text": "This product is absolutely terrible. Would not recommend."
    }
    ```

    Example Response:
    ```json
    {
        "text": "This product is absolutely terrible...",
        "sentiment": "NEGATIVE",
        "confidence": 0.9823,
        "inference_time_ms": 45.23
    }
    ```
    """

    # Validate that model is loaded
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code = 503,
            detail      = "Model is not loaded yet. Please try again in a few seconds."
        )

    # Validate that input text is not empty
    if not request.text.strip():
        raise HTTPException(
            status_code = 400,
            detail      = "Input text cannot be empty."
        )

    # Validate text length — warn if too long
    if len(request.text.split()) > 300:
        raise HTTPException(
            status_code = 400,
            detail      = "Text is too long. Please limit to 300 words for best results."
        )

    # Run sentiment prediction
    sentiment, confidence, inference_time_ms = predict_sentiment(request.text)

    # Return structured response
    return PredictResponse(
        text             = request.text,
        sentiment        = sentiment,
        confidence       = confidence,
        inference_time_ms= inference_time_ms
    )


# =============================================================
#  Run Server (for local development only)
#  In Docker, the server is started via CMD in Dockerfile
# =============================================================

if __name__ == "__main__":
    import uvicorn
    # host="0.0.0.0" makes API accessible from outside container
    # port=8000 is the default FastAPI port
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
