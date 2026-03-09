# 🏥 Medical QA Assistant — End-to-End Project

> Fine-tune TinyLlama-1.1B with QLoRA on medical flashcards, serve via FastAPI, and chat through a Gradio UI — all in Python.

---

## 📁 Project Structure

```
medqa_app/
├── api.py               ← FastAPI backend (loads model, serves /ask endpoint)
├── app.py               ← Gradio frontend (chat UI, pure Python)
├── requirements.txt     ← All Python dependencies
├── .gitignore
└── README.md
```

---

## 🧠 Model

| Component | Detail |
|-----------|--------|
| Base model | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| Fine-tuning method | **QLoRA** — 4-bit NF4 quantisation + LoRA adapters |
| LoRA rank / alpha | r=16, α=32 |
| Target modules | q/k/v/o projections + gate/up/down FFN |
| Dataset | `medalpaca/medical_meadow_medical_flashcards` (33,955 Q&A pairs) |
| Training samples | 10,000 · 3 epochs |
| Adapter repo | [abdelazizouayazza/medical-qa-tinyllama-qlora](https://huggingface.co/abdelazizouayazza/medical-qa-tinyllama-qlora) |

---

## 🚀 Quick Start

### 1 · Install dependencies

```bash
cd medqa_app
python -m venv .pvenv
.pvenv\Scripts\activate          # Windows
# source .pvenv/bin/activate     # Mac / Linux

pip install -r requirements.txt
```

> **CPU-only Windows machine?** PyTorch installs automatically in float32 mode.  
> No GPU needed — inference just runs slower (~1–3 min per answer on CPU).

---

### 2 · Run — Option A: Two terminals (recommended)

**Terminal 1 — API backend:**
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```
Wait until you see:
```
✅  Model ready
INFO:     Application startup complete.
```

**Terminal 2 — Gradio frontend:**
```bash
python app.py
```
Open → **http://localhost:7860**

---

### 2 · Run — Option B: Standalone (one terminal, no FastAPI)

Loads the model directly inside Gradio. Simpler, same result.
```bash
python app.py --standalone
```

---

### Extra flags

| Flag | Description |
|------|-------------|
| `--port 7861` | Change Gradio port |
| `--share` | Generate a public `gradio.live` link for sharing |

---

## 🌐 API Reference

Base URL: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

### `GET /health`
Returns model status and device info.

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cpu",
  "gpu_memory_gb": null
}
```

### `POST /ask`
Answer a medical question.

**Request:**
```json
{
  "question": "What are the symptoms of myocardial infarction?",
  "temperature": 0.3,
  "max_new_tokens": 200
}
```

**Response:**
```json
{
  "question": "What are the symptoms of myocardial infarction?",
  "answer": "Classic symptoms include chest pain or pressure...",
  "latency_ms": 4821.3,
  "tokens_generated": 74
}
```

---

## 🐛 Bugs Fixed During Development

| # | Error | Root Cause | Fix |
|---|-------|-----------|-----|
| 1 | `untagged enum ModelWrapper` | `tokenizer.json` in adapter repo was corrupted / version-mismatched with local Rust tokenizers library | Load tokeniser from `BASE_MODEL_ID` with `use_fast=False` |
| 2 | `LlamaTokenizer requires SentencePiece` | Slow tokenizer path needs `sentencepiece` C++ library | `pip install sentencepiece protobuf` |
| 3 | `LoraConfig got unexpected keyword argument 'alora_invocation_tokens'` | Adapter was saved with a newer PEFT version than installed locally | Manually download `adapter_config.json`, strip unknown fields, write clean patched config to temp dir, load from there |
| 4 | `Object of type set is not JSON serializable` | `lora_config.to_dict()` returns `target_modules` as a Python `set` | Convert sets → sorted lists before `json.dump` |
| 5 | `torch.distributed has no attribute tensor` | PyTorch version too old (`<2.1.0`) | `pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu` |
| 6 | `CUBLAS_STATUS_EXECUTION_FAILED` (Kaggle) | `!pip install -U trl` upgraded trl→0.29 which pulled transformers 5.3, breaking pinned 4.40. Mixed versions caused dtype mismatch | Pin all packages in one install block, no bare `-U` |
| 7 | `dtype=` kwarg silently ignored (Kaggle) | Wrong kwarg name — should be `torch_dtype=` | Use `torch_dtype=torch.float16` |
| 8 | Gradient checkpointing crash (Kaggle) | Reentrant checkpointing incompatible with PEFT + PyTorch 2.x | `gradient_checkpointing_kwargs={"use_reentrant": False}` |

---

## 🗺️ Full Pipeline

```
Kaggle (T4 GPU)
│
│  1. Load medalpaca/medical_meadow_medical_flashcards
│  2. Format as Alpaca instruction prompts
│  3. Load TinyLlama-1.1B in 4-bit NF4 (QLoRA)
│  4. Attach LoRA adapters (r=16, α=32)
│  5. Train 3 epochs with SFTTrainer
│  6. Evaluate: loss, perplexity, ROUGE-1/2/L
│  7. Push adapter weights to HuggingFace Hub
│
▼
HuggingFace Hub
│  abdelazizouayazza/medical-qa-tinyllama-qlora
│  (adapter_model.safetensors ~50 MB)
│
▼
VS Code — api.py (FastAPI)
│  1. Load tokeniser from base model (not adapter repo)
│  2. Load TinyLlama in float32 on CPU
│  3. Patch + attach LoRA adapter
│  4. Serve POST /ask endpoint on :8000
│
▼
VS Code — app.py (Gradio)
   Chat UI on http://localhost:7860
   Temperature slider, suggested questions, latency display
```

---

## ⚠️ Disclaimer

This model is for **educational and research purposes only**.  
It is **not** a medical device and must **never** replace professional clinical advice.