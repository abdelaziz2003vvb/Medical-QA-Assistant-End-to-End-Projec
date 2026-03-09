"""
api.py  —  Medical QA FastAPI Backend
======================================
Run:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

import os
import time
import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("medqa-api")

# ── Config  ───────────────────────────────────────────────────────────────────
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_ID    = "abdelazizouayazza/medical-qa-tinyllama-qlora"
PORT          = int(os.getenv("PORT", "8000"))

# ── Global state  ─────────────────────────────────────────────────────────────
_state: dict = {}


# ── Startup / shutdown  ───────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("=" * 55)
    log.info("  Medical QA API  —  loading model")
    log.info(f"  Device : {device}")
    log.info(f"  Base   : {BASE_MODEL_ID}")
    log.info(f"  Adapter: {ADAPTER_ID}")
    log.info("=" * 55)

    # ------------------------------------------------------------------
    # TOKENISER
    # Always load from the BASE model, never from the adapter repo.
    # The adapter repo tokenizer.json is often corrupted / version-
    # mismatched, causing "untagged enum ModelWrapper" on Windows.
    # LoRA adapters never change the tokeniser — loading from base is safe.
    # use_fast=False avoids the Rust tokenizers library entirely.
    # ------------------------------------------------------------------
    log.info("Loading tokeniser from BASE model ...")
    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        use_fast=False,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    log.info(f"Tokeniser OK  (vocab={tok.vocab_size:,})")

    # ------------------------------------------------------------------
    # BASE MODEL
    # 4-bit quantisation only works with CUDA.
    # On CPU we load in float32 (slow but fully functional on Windows).
    # ------------------------------------------------------------------
    load_kwargs = dict(trust_remote_code=True, attn_implementation="eager")

    if device == "cuda":
        log.info("CUDA detected — loading in 4-bit NF4")
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["torch_dtype"] = torch.float16
        load_kwargs["device_map"]  = {"": 0}
    else:
        log.info("No CUDA — loading in float32 on CPU (slow but works)")
        load_kwargs["torch_dtype"] = torch.float32

    log.info("Loading base model ...")
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **load_kwargs)

    # ------------------------------------------------------------------
    # LORA ADAPTER
    # The adapter_config.json on HF Hub was saved with a newer PEFT
    # version that includes fields like 'alora_invocation_tokens' which
    # older local PEFT builds don't recognise.
    # Fix: download the config, strip any unknown fields, build
    # LoraConfig manually, then load only the weights from the Hub.
    # ------------------------------------------------------------------
    log.info("Attaching LoRA adapter ...")
    import json, inspect, tempfile, shutil
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig

    # Download adapter_config.json and strip fields LoraConfig doesn't know
    cfg_path = hf_hub_download(repo_id=ADAPTER_ID, filename="adapter_config.json")
    with open(cfg_path) as f:
        cfg_dict = json.load(f)

    valid_keys = set(inspect.signature(LoraConfig.__init__).parameters.keys()) - {"self"}
    unknown    = [k for k in cfg_dict if k not in valid_keys]
    if unknown:
        log.warning(f"Stripping unknown LoraConfig fields: {unknown}")
        for k in unknown:
            cfg_dict.pop(k)

    # Remove peft_type / task_type keys that LoraConfig doesn't accept directly
    cfg_dict.pop("peft_type",  None)
    cfg_dict.pop("base_model_name_or_path", None)
    cfg_dict.pop("revision",   None)

    lora_config = LoraConfig(**cfg_dict)

    # Write a patched config to a temp dir alongside the adapter weights,
    # then load from that temp dir so PeftModel sees a clean config.
    adapter_weights_path = hf_hub_download(repo_id=ADAPTER_ID, filename="adapter_model.safetensors")
    tmp_dir = tempfile.mkdtemp(prefix="lora_adapter_")
    try:
        shutil.copy(adapter_weights_path, os.path.join(tmp_dir, "adapter_model.safetensors"))
        patched_cfg = lora_config.to_dict()
        patched_cfg["peft_type"] = "LORA"
        # Convert sets → lists so json.dump doesn't crash (target_modules is a set)
        patched_cfg = {k: sorted(v) if isinstance(v, set) else v for k, v in patched_cfg.items()}
        with open(os.path.join(tmp_dir, "adapter_config.json"), "w") as f:
            json.dump(patched_cfg, f, indent=2)
        model = PeftModel.from_pretrained(base_model, tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    model.eval()

    _state["model"]     = model
    _state["tokenizer"] = tok
    _state["device"]    = device

    log.info("Model ready")
    if device == "cuda":
        log.info(f"    VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    yield

    _state.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log.info("Model unloaded.")


# ── App  ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="Medical QA API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ── Schemas  ──────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question:       str   = Field(..., min_length=3, max_length=1000)
    temperature:    float = Field(0.3,  ge=0.0, le=1.0)
    max_new_tokens: int   = Field(200,  ge=50,  le=500)

class AskResponse(BaseModel):
    question:         str
    answer:           str
    latency_ms:       float
    tokens_generated: int


# ── Inference  ────────────────────────────────────────────────────────────────
def _generate(question: str, temperature: float, max_new_tokens: int):
    model = _state["model"]
    tok   = _state["tokenizer"]

    prompt = (
        "### Instruction:\nAnswer this question truthfully\n\n"
        f"### Context:\n{question}\n\n"
        "### Response:\n"
    )
    inputs = tok(
        prompt, return_tensors="pt",
        truncation=True, max_length=512 - max_new_tokens,
    )
    target = next(model.parameters()).device
    inputs = {k: v.to(target) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=max(temperature, 1e-6),
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )

    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_ids, skip_special_tokens=True).strip(), len(new_ids)


# ── Endpoints  ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":        "ok",
        "model_loaded":  "model" in _state,
        "device":        _state.get("device", "unknown"),
        "gpu_memory_gb": (
            round(torch.cuda.memory_allocated()/1e9, 2)
            if torch.cuda.is_available() else None
        ),
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if "model" not in _state:
        raise HTTPException(503, "Model not loaded yet")
    t0 = time.time()
    try:
        answer, n_tok = _generate(req.question, req.temperature, req.max_new_tokens)
    except Exception as e:
        log.error(f"Generation error: {e}", exc_info=True)
        raise HTTPException(500, str(e))
    ms = round((time.time() - t0) * 1000, 1)
    log.info(f"[{ms} ms | {n_tok} tok] {req.question[:60]}")
    return AskResponse(question=req.question, answer=answer, latency_ms=ms, tokens_generated=n_tok)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=PORT, reload=False)