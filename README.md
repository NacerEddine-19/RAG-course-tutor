# RAG Course Tutor

A French-language RAG (Retrieval-Augmented Generation) tutor that answers questions from your course PDFs. Built with Streamlit, ChromaDB, sentence-transformers, and any OpenAI-compatible LLM (Groq, Gemini, Ollama, etc.).

Ask a question → the system retrieves the most relevant passages from your indexed PDFs → generates a grounded answer with inline citations.

## Features

- **Chat interface** (`app.py`) — Streamlit chat with per-course conversation history, inline source chips, and a collapsible "Passages used" expander.
- **Waiting prompt** — `st.status` shows retrieval → generation progress with timing, then collapses when the answer is ready.
- **Error handling** — every pipeline step (PDF read, chunking, embedding, ChromaDB, retrieval, LLM call, streaming) has try/except with terminal logs and `st.error`/`st.warning` UI feedback.
- **OCR fallback** — scanned/image-only PDF pages are processed with pytesseract + pdf2image when available; degrades gracefully otherwise.
- **Abbreviation-aware chunking** — French abbreviations (M., Dr., janv., etc.) don't break sentence splitting.
- **Evaluation suite** (`evaluate.py` + `pages/Evaluation.py`) — Hit@K, MRR, page recall, correctness (0–2), groundedness, out-of-scope refusal rate, per-step timing, and an Altair dashboard to compare runs.
- **Multi-course** — each `courses/<name>/` folder is an independent course with its own ChromaDB collection.

## Tech stack

| Layer | Library |
|-------|---------|
| UI | Streamlit (chat + multipage dashboard) |
| Vector DB | ChromaDB (cosine similarity) |
| Embeddings | sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| PDF text | pypdf (+ pytesseract/pdf2image OCR fallback) |
| LLM | OpenAI SDK (any OpenAI-compatible endpoint) |
| Evaluation | pandas, altair |

## Project structure

```
RAG/
├── app.py              # Streamlit chat UI
├── rag.py              # RAG pipeline (PDF → chunks → embeddings → retrieve → answer)
├── evaluate.py         # CLI evaluation (Hit@K, MRR, correctness, timing…)
├── pages/Evaluation.py # Streamlit dashboard for evaluation reports
├── eval_questions.json # 30 answerable + 3 out-of-scope questions (culture digitale)
├── requirements.txt    # Pinned Python dependencies
├── env.example         # Copy to .env and fill in your LLM credentials
├── config.toml         # Streamlit theme (move to .streamlit/config.toml)
├── .gitignore          # Blocks .env, chroma_db/, eval_results/, .streamlit/
├── courses/            # One folder per course, each with its PDFs
│   ├── culture digitale/
│   └── Securite/
└── eval_results/       # Timestamped JSON/CSV reports (gitignored)
```

## Setup

1. **Clone the repo**
   ```bash
   git clone <your-repo-url>
   cd RAG
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

3. **Configure the LLM**
   Copy `env.example` to `.env` and fill in your provider:
   ```bash
   copy env.example .env   # Windows
   # or
   cp env.example .env     # Mac/Linux
   ```

   `env.example` includes three options — uncomment the one you want:
   - **Groq** (free tier, no card needed)
   - **Google Gemini** (free tier)
   - **Ollama** (fully local, unlimited — `ollama pull qwen3:8b` then point `LLM_BASE_URL` at `http://localhost:11434/v1`)

   > ⚠️ Never commit `.env`. It contains your API key and is already in `.gitignore`.

   ### Running on Streamlit Community Cloud (public demo)

   Streamlit Cloud **does not read `.env`**. Add your key via the app's
   **Settings → Secrets** UI instead:

   ```toml
   LLM_API_KEY = "gsk_..."
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "openai/gpt-oss-120b"
   ```

   `.streamlit/secrets.toml` is gitignored — **never commit real keys to GitHub**.
   See `.streamlit/secrets.toml.example` for a template.

   ### Public demo: visitors bring their own key

   If no key is set via `.env` or Streamlit secrets, the app shows a
   **"Enter your Groq API key"** box in the sidebar. Visitors paste their own
   free Groq key (from https://console.groq.com) — it stays in their browser
   session only and is **never saved to disk or GitHub**. This keeps your demo
   public without exposing your key.

   When a key *is* configured in secrets, the sidebar shows an optional
   override field so anyone who wants to use their own key can.

4. **Add your course PDFs**
   Put PDFs into `courses/<course name>/`. Each sub-folder becomes one course in the sidebar.

## Run the app

```bash
streamlit run app.py
```

Then open `http://localhost:8501`, pick a course, and click **Index PDFs** in the sidebar. After indexing, ask questions in the chat.

### Streamlit config

`config.toml` sets the theme colors. Streamlit reads it from `.streamlit/config.toml`, so move it there:

```bash
md .streamlit      # Windows (if the folder doesn't exist)
move config.toml .streamlit\config.toml   # Windows
# or
mkdir -p .streamlit && mv config.toml .streamlit/config.toml   # Mac/Linux
```

## Evaluate the pipeline

Run retrieval-only (fast, no API calls):

```bash
python evaluate.py --course "culture digitale"
```

Run with answer generation and LLM judging (uses your LLM quota):

```bash
python evaluate.py --course "culture digitale" --generate --judge --sleep 5
```

Then open the **Evaluation** page in the Streamlit app to view Hit@K charts, per-question results, and run comparisons.

## Example dataset (`eval_questions.json`)

Included in the repo as a ready-to-run example for the **culture digitale** course:

- **30 answerable questions** — types: definition, list, comparison, procedure, table
- **3 out-of-scope questions** — U1 (DAX syntax), U2 (Microsoft 365 price), U3 (2022 World Cup winner)
- Each answerable question has a **reference answer** and **gold passage** (source PDF + page number)

> ⚠️ The referenced PDFs live in `courses/culture digitale/`, which is **not committed** (see `.gitignore`). Add your own course PDFs locally before running the evaluation, or duplicate and edit `eval_questions.json` to match your course's files and page numbers.

To evaluate against a different course, copy `eval_questions.json` to `eval_securite.json` (or any name), update the `source` and `page` in each `gold` entry to point at that course's PDFs, then run:

```bash
python evaluate.py --course "Securite" --dataset eval_securite.json
```

## What the evaluation measures

- **Hit@K** — is the right passage in the top K retrieved chunks?
- **MRR** — how highly is the right passage ranked?
- **Page recall** — for multi-page answers, are all gold pages found?
- **Correctness (0–2)** — LLM-judged accuracy against the reference answer
- **Groundedness** — does the answer only use retrieved context?
- **Refusal rate** — does the tutor decline questions outside the course?
- **Timing** — retrieval, generation, and judge time per question
