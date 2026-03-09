"""
app.py — Gradio frontend
Medical Q&A chat interface powered by the fine-tuned TinyLlama model.

Run:
    python app.py

The app connects to the FastAPI backend at http://localhost:8000.
Make sure `api.py` is running before launching this.

Or run standalone (calls the model directly, no backend needed):
    python app.py --standalone
"""

import sys
import time
import argparse
import requests
import gradio as gr

# ── Config ────────────────────────────────────────────────────────────────────
API_URL    = "http://localhost:8000"
APP_TITLE  = "🏥 Medical QA Assistant"
APP_DESC   = (
    "Fine-tuned on **33,955 medical flashcards** using **QLoRA** "
    "(TinyLlama-1.1B · 4-bit NF4 · LoRA r=16)  \n"
    "⚠️ *For educational use only — not a substitute for professional medical advice.*"
)

SUGGESTED_QUESTIONS = [
    "What are the classic symptoms of myocardial infarction?",
    "Explain the mechanism of action of beta-blockers.",
    "How does insulin regulate blood glucose?",
    "What is the first-line treatment for Type 2 diabetes?",
    "Describe the pathophysiology of asthma.",
    "What causes hypertension and how is it managed?",
    "What are the stages of wound healing?",
    "Explain the renin-angiotensin-aldosterone system.",
]

# ── Backend call ──────────────────────────────────────────────────────────────
def call_api(question: str, temperature: float, max_new_tokens: int) -> dict:
    """POST to the FastAPI backend and return the JSON response."""
    resp = requests.post(
        f"{API_URL}/ask",
        json={
            "question":       question,
            "temperature":    temperature,
            "max_new_tokens": max_new_tokens,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def check_backend() -> tuple[bool, str]:
    """Check if the FastAPI backend is reachable."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        d = r.json()
        status = (
            f"✅ API connected · device={d['device']}"
            + (f" · VRAM={d['gpu_memory_gb']} GB" if d.get("gpu_memory_gb") else "")
        )
        return True, status
    except Exception as e:
        return False, f"❌ API unreachable ({e}) — start `uvicorn api:app --port 8000`"


# ── Standalone mode (no FastAPI needed) ───────────────────────────────────────
def load_model_standalone():
    """Load the model directly inside Gradio (no separate API process needed)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    ADAPTER_ID    = "abdelazizouayazza/medical-qa-tinyllama-qlora"
    device        = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[standalone] Loading model on {device} …")
    # FIX: Load tokeniser from BASE model, not adapter repo (adapter's tokenizer.json may be corrupted)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True, legacy=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kwargs = dict(trust_remote_code=True)
    if device == "cuda":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"]  = {"": 0}
    else:
        kwargs["torch_dtype"] = torch.float32  # CPU: no quantisation

    base  = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **kwargs)
    model = PeftModel.from_pretrained(base, ADAPTER_ID)
    model.eval()
    print("[standalone] Model ready ✅")
    return model, tok, device


def standalone_generate(model, tok, device, question, temperature, max_new_tokens):
    import torch
    prompt = (
        "### Instruction:\nAnswer this question truthfully\n\n"
        f"### Context:\n{question}\n\n### Response:\n"
    )
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=412)
    target_device = next(model.parameters()).device
    inputs = {k: v.to(target_device) for k, v in inputs.items()}
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-6),
            top_p=0.9, repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    answer  = tok.decode(new_ids, skip_special_tokens=True).strip()
    ms      = round((time.time() - t0) * 1000, 1)
    return answer, ms, len(new_ids)


# ── Chat logic ────────────────────────────────────────────────────────────────
def respond(
    message: str,
    chat_history: list,
    temperature: float,
    max_new_tokens: int,
    standalone_model,
    standalone_tok,
    standalone_device,
):
    """Called by Gradio ChatInterface on every user message."""
    if not message.strip():
        return "", chat_history

    # Build display history
    chat_history = chat_history or []

    try:
        if standalone_model is not None:
            # Standalone mode — direct model call
            answer, ms, n_tok = standalone_generate(
                standalone_model, standalone_tok, standalone_device,
                message, temperature, max_new_tokens,
            )
        else:
            # API mode
            data   = call_api(message, temperature, max_new_tokens)
            answer = data["answer"]
            ms     = data["latency_ms"]
            n_tok  = data["tokens_generated"]

        # Append metadata footer to answer
        meta   = f"\n\n---\n*⚡ {ms:.0f} ms · 🔤 {n_tok} tokens*"
        answer = answer + meta

    except requests.exceptions.ConnectionError:
        answer = (
            "❌ **Cannot reach the backend.**\n\n"
            "Make sure the API is running:\n"
            "```\nuvicorn api:app --host 0.0.0.0 --port 8000\n```"
        )
    except Exception as e:
        answer = f"❌ **Error:** {e}"

    chat_history.append((message, answer))
    return "", chat_history


# ── Gradio UI ─────────────────────────────────────────────────────────────────
def build_ui(standalone_model=None, standalone_tok=None, standalone_device=None):

    # Check backend status once at build time
    api_ok, api_status = check_backend()

    custom_css = """
    /* ── Root & font ──────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    body, .gradio-container {
        font-family: 'IBM Plex Sans', sans-serif !important;
        background: #0b1120 !important;
        color: #e2e8f0 !important;
    }

    /* ── Header ───────────────────────────────────────────────────────── */
    .app-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        border-bottom: 1px solid rgba(99,102,241,0.3);
        padding: 1.5rem 2rem;
        border-radius: 12px 12px 0 0;
        margin-bottom: 1rem;
    }
    .app-header h1 {
        font-size: 1.6rem;
        font-weight: 600;
        color: #f8fafc;
        margin: 0 0 0.25rem;
        letter-spacing: -0.02em;
    }
    .app-header p { color: #94a3b8; font-size: 0.85rem; margin: 0; }

    /* ── Status badge ─────────────────────────────────────────────────── */
    .status-ok   { color: #22c55e; font-size: 0.8rem; font-family: 'IBM Plex Mono'; }
    .status-fail { color: #ef4444; font-size: 0.8rem; font-family: 'IBM Plex Mono'; }

    /* ── Chatbox ──────────────────────────────────────────────────────── */
    .chatbot {
        background: #0f172a !important;
        border: 1px solid rgba(99,102,241,0.2) !important;
        border-radius: 12px !important;
    }
    .chatbot .message.user {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        border-radius: 18px 18px 4px 18px !important;
        color: #fff !important;
        font-size: 0.92rem !important;
    }
    .chatbot .message.bot {
        background: #1e293b !important;
        border: 1px solid rgba(99,102,241,0.15) !important;
        border-radius: 18px 18px 18px 4px !important;
        color: #e2e8f0 !important;
        font-size: 0.92rem !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }

    /* ── Text input ───────────────────────────────────────────────────── */
    .input-row textarea {
        background: #1e293b !important;
        border: 1px solid rgba(99,102,241,0.3) !important;
        border-radius: 10px !important;
        color: #f1f5f9 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-size: 0.92rem !important;
    }
    .input-row textarea:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 2px rgba(99,102,241,0.2) !important;
    }

    /* ── Send button ──────────────────────────────────────────────────── */
    .input-row button.primary {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        border: none !important;
        border-radius: 10px !important;
        color: white !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    .input-row button.primary:hover {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    }

    /* ── Sliders ──────────────────────────────────────────────────────── */
    input[type=range] { accent-color: #6366f1 !important; }

    /* ── Suggestion buttons ───────────────────────────────────────────── */
    .suggestion-btn button {
        background: rgba(99,102,241,0.1) !important;
        border: 1px solid rgba(99,102,241,0.25) !important;
        border-radius: 20px !important;
        color: #a5b4fc !important;
        font-size: 0.78rem !important;
        padding: 0.4rem 0.9rem !important;
        transition: all 0.2s !important;
    }
    .suggestion-btn button:hover {
        background: rgba(99,102,241,0.22) !important;
        border-color: rgba(99,102,241,0.55) !important;
    }

    /* ── Accordion / panel ────────────────────────────────────────────── */
    .gr-accordion {
        background: #0f172a !important;
        border: 1px solid rgba(99,102,241,0.15) !important;
        border-radius: 10px !important;
    }

    /* ── Labels ───────────────────────────────────────────────────────── */
    label span { color: #94a3b8 !important; font-size: 0.82rem !important; }

    /* ── Disclaimer box ───────────────────────────────────────────────── */
    .disclaimer {
        background: rgba(245,158,11,0.08);
        border: 1px solid rgba(245,158,11,0.25);
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-size: 0.78rem;
        color: #fbbf24;
        margin-top: 0.5rem;
    }
    """

    with gr.Blocks(css=custom_css, title=APP_TITLE, theme=gr.themes.Base()) as demo:

        # ── State ─────────────────────────────────────────────────────────────
        chat_state = gr.State([])
        model_s    = gr.State(standalone_model)
        tok_s      = gr.State(standalone_tok)
        dev_s      = gr.State(standalone_device)

        # ── Header ────────────────────────────────────────────────────────────
        gr.HTML(f"""
        <div class="app-header">
            <h1>🏥 Medical QA Assistant</h1>
            <p>
                Fine-tuned on <b>33,955</b> medical flashcards &nbsp;·&nbsp;
                QLoRA (TinyLlama-1.1B · 4-bit NF4 · LoRA r=16) &nbsp;·&nbsp;
                <a href="https://huggingface.co/abdelazizouayazza/medical-qa-tinyllama-qlora"
                   target="_blank" style="color:#818cf8;">
                   🤗 View on HuggingFace
                </a>
            </p>
        </div>
        """)

        # ── API status ────────────────────────────────────────────────────────
        mode_label = "standalone" if standalone_model else "api"
        status_cls = "status-ok" if (api_ok or standalone_model) else "status-fail"
        status_msg = "🟢 Standalone model loaded" if standalone_model else api_status
        gr.HTML(f'<p class="{status_cls}">{status_msg} &nbsp;·&nbsp; mode={mode_label}</p>')

        # ── Main layout ───────────────────────────────────────────────────────
        with gr.Row():

            # ── LEFT: chat ────────────────────────────────────────────────────
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    value=[],
                    label="Conversation",
                    height=520,
                    show_label=False,
                    render_markdown=True,
                    elem_classes=["chatbot"],
                    avatar_images=["👤", "🩺"],
                )

                with gr.Row(elem_classes=["input-row"]):
                    txt = gr.Textbox(
                        placeholder="Ask a medical question…",
                        show_label=False,
                        lines=2,
                        max_lines=5,
                        scale=9,
                    )
                    send_btn = gr.Button("Send ↑", variant="primary", scale=1)

                # ── Suggested questions ───────────────────────────────────────
                gr.Markdown("**💡 Try asking:**", elem_classes=[])
                with gr.Row():
                    for q in SUGGESTED_QUESTIONS[:4]:
                        b = gr.Button(q, size="sm", elem_classes=["suggestion-btn"])
                        b.click(lambda x=q: x, outputs=txt)
                with gr.Row():
                    for q in SUGGESTED_QUESTIONS[4:]:
                        b = gr.Button(q, size="sm", elem_classes=["suggestion-btn"])
                        b.click(lambda x=q: x, outputs=txt)

                gr.HTML("""
                <div class="disclaimer">
                    ⚠️  For educational and research purposes only.
                    This model is not a medical device and should never replace
                    professional clinical advice.
                </div>
                """)

            # ── RIGHT: controls ───────────────────────────────────────────────
            with gr.Column(scale=1, min_width=220):
                gr.Markdown("### ⚙️ Settings")

                temperature = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.3, step=0.05,
                    label="Temperature",
                    info="Lower = precise/factual, higher = creative",
                )
                max_new_tokens = gr.Slider(
                    minimum=50, maximum=500, value=200, step=25,
                    label="Max new tokens",
                    info="Controls answer length",
                )

                clear_btn = gr.Button("🗑  Clear chat", variant="secondary", size="sm")

                gr.Markdown("---")
                gr.Markdown("### 📊 Model Card")
                gr.Markdown("""
| | |
|---|---|
| Base | TinyLlama-1.1B |
| Quant | 4-bit NF4 |
| LoRA r | 16 |
| α | 32 |
| Dataset | 33,955 Q&A |
| Epochs | 3 |
                """)

                with gr.Accordion("🔗 Links", open=False):
                    gr.Markdown("""
- [HuggingFace Model](https://huggingface.co/abdelazizouayazza/medical-qa-tinyllama-qlora)
- [medalpaca dataset](https://huggingface.co/datasets/medalpaca/medical_meadow_medical_flashcards)
- [TinyLlama base](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
                    """)

        # ── Wire events ───────────────────────────────────────────────────────
        def _respond(msg, history, temp, max_tok, m, t, d):
            return respond(msg, history, temp, max_tok, m, t, d)

        submit_inputs  = [txt, chat_state, temperature, max_new_tokens, model_s, tok_s, dev_s]
        submit_outputs = [txt, chat_state]

        txt.submit(_respond, inputs=submit_inputs, outputs=submit_outputs).then(
            lambda h: h, inputs=chat_state, outputs=chatbot
        )
        send_btn.click(_respond, inputs=submit_inputs, outputs=submit_outputs).then(
            lambda h: h, inputs=chat_state, outputs=chatbot
        )
        clear_btn.click(lambda: ([], []), outputs=[chat_state, chatbot])

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--standalone", action="store_true",
        help="Load the model directly (no separate API process needed)",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    s_model, s_tok, s_dev = None, None, None
    if args.standalone:
        s_model, s_tok, s_dev = load_model_standalone()

    demo = build_ui(s_model, s_tok, s_dev)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        show_error=True,
    )