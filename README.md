# Agentic AI Study Buddy for CpE & DSP Students

A cloud-based, Streamlit-powered Agentic AI tutor specializing in **Digital Signal Processing (DSP)** and core Computer Engineering (CpE) subjects, featuring two-layer guardrails, a sandboxed Python DSP Math & Signal Simulator, and verified academic textbook citations.

## 1. Local Setup

### Prerequisites
- Python 3.10 or higher
- An API key from a cloud LLM provider that supports OpenAI-compatible tool calling (**OpenAI**, **Groq**, or **OpenRouter**)

### Installation
```bash
# 1. Navigate to the project directory
cd cpe-dsp-study-buddy

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configure `.streamlit/secrets.toml`
1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`:
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
2. Edit `.streamlit/secrets.toml` with your chosen provider:
   ```toml
   OPENAI_API_KEY = "your-api-key-here"
   OPENAI_BASE_URL = "https://api.openai.com/v1"
   MODEL_ID = "gpt-4o-mini"
   ```
   *(Make sure `.streamlit/secrets.toml` is listed in `.gitignore` so you never push API keys to GitHub.)*

### Run Locally
```bash
streamlit run app.py
```

---

## 2. Deploy to Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository (do **not** push `.streamlit/secrets.toml`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings -> Secrets** and paste the contents of your `.streamlit/secrets.toml`:
   ```toml
   OPENAI_API_KEY = "your-api-key-here"
   OPENAI_BASE_URL = "https://api.openai.com/v1"
   MODEL_ID = "gpt-4o-mini"
   ```
5. Click **Deploy**!
