# AI Incident Resolution Assistant

An evidence-grounded incident troubleshooting workspace built with **FastAPI**, **scikit-learn** (TF-IDF + cosine similarity), **Google Gemini** (`google-genai`), and a dark-mode **Electric Violet** web interface (`HTML5` / `CSS3` / `Vanilla JavaScript`).

The assistant helps software and production support engineers ingest PDF Standard Operating Procedures (SOPs), search relevant runbook sections for an active incident, review Gemini-generated troubleshooting guidance grounded in retrieved SOP chunks, and analyze manually collected diagnostic outputs for follow-up next steps.

---

## Problem Statement & Use Case

During production incidents, engineers often need to cross-reference long PDF runbooks while triaging live database, infrastructure, or application failures under time pressure. Generic chat assistants risk hallucinating commands or suggesting unsafe state-changing actions without citing internal procedures.

This application provides a **safe, human-in-the-loop workflow**:
1. **Upload authorized PDF SOPs** into the workspace.
2. **Describe an incident** (with an optional incident ID) to retrieve matching SOP excerpts and receive initial troubleshooting guidance grounded strictly in those excerpts.
3. **Run read-only diagnostic checks manually** outside the application and paste the output back in for **follow-up diagnostic analysis** anchored to the original incident and SOP evidence.

---

## Key Features

- **PDF SOP Ingestion & Text Extraction:** Streams uploaded PDFs (up to `5 MB`), validates `.pdf` extension, MIME type, `%PDF-` header bytes, and PDF readability via `pypdf`, extracting text with 1-based page numbering.
- **Character Chunking & Overlap:** Splits each page independently into overlapping character chunks (default `500` chars with `100`-char overlap) while preserving source `page` and sequential `chunk_id`.
- **TF-IDF Lexical Retrieval:** Ranks indexed SOP chunks against incident descriptions and diagnostic context using `TfidfVectorizer` and cosine similarity, returning positive-scoring matches with similarity scores.
- **Gemini-Powered Initial Analysis (`POST /resolve`):** Generates troubleshooting guidance grounded in retrieved SOP evidence, separating documented facts from diagnostic suggestions and skipping LLM calls when evidence is insufficient.
- **Diagnostic Output Follow-Up Analysis (`POST /analyze-diagnostics`):** Evaluates pasted terminal, SQL, or log outputs alongside the original incident description and retrieved SOP chunks, returning five structured sections:
  1. `Diagnostic Observations`
  2. `Interpretation of Diagnostic Output`
  3. `Documented Facts from SOP Evidence`
  4. `Recommended Next Safe Read-Only Steps`
  5. `Evidence Gaps / Information Still Needed`
- **Source Citations:** Every guidance response preserves source metadata (`document_id`, `filename`, `page`, `chunk_id`, `similarity_score`, and excerpt `text`) displayed in expandable UI cards.
- **Safe Human-Reviewed Workflow:** Never executes user-supplied commands, treats SOP text and pasted diagnostic output strictly as untrusted data, and requires human authorization before any risky or state-changing actions.

---

## Architecture & Directory Structure

```text
ai-incident-resolution-assistant/
├── app/
│   ├── __init__.py
│   ├── document_processor.py   # pypdf text extraction & overlapping character chunking
│   ├── llm.py                  # Google Gemini SDK client, prompts, & error mapping
│   ├── main.py                 # FastAPI app, static hosting, /upload-sop, /resolve, /analyze-diagnostics
│   └── retriever.py            # scikit-learn TF-IDF + cosine similarity retrieval
├── static/
│   ├── index.html              # Workspace UI (SOP upload, incident form, diagnostics, results)
│   ├── styles.css              # Electric Violet dark-mode stylesheet
│   └── app.js                  # Safe DOM rendering (createElement/textContent) & fetch API calls
├── tests/
│   ├── sample_test_sop.pdf     # Temporary 2-page sample SOP PDF for automated testing
│   ├── test_document_processor.py
│   ├── test_llm.py             # Mocked Gemini SDK tests
│   ├── test_main.py            # FastAPI TestClient integration tests (mocked LLM)
│   └── test_retriever.py
├── sample_sops/                # Optional local directory for sample SOP files
├── uploads/                    # Runtime storage for uploaded PDFs (contents gitignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Technology Stack

- **Backend:** Python `3.12+`, FastAPI, Uvicorn, Pydantic
- **PDF Processing:** `pypdf`
- **Retrieval:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`)
- **LLM Integration:** `google-genai` (official Google Gemini Python SDK), `python-dotenv`, `httpx`
- **Frontend:** Plain HTML5, CSS3, Vanilla JavaScript (zero Node/React/build tooling)
- **Testing:** Python standard library `unittest` + `unittest.mock` + `fastapi.testclient.TestClient`

---

## Prerequisites & Setup

- **Python:** `3.12` (or `3.10+`)
- **Google Gemini API Key:** A valid `GEMINI_API_KEY` stored outside the repository

### 1. Create and Activate a Virtual Environment

On Linux / macOS / WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API Key (External Environment File)

Store your API key **outside** the project repository so credentials are never committed to version control.

By default, `app/llm.py` loads environment variables from:

```text
~/.config/ai-incident-resolution-assistant/.env
```

Create that directory and `.env` file (or point `AI_INCIDENT_ENV_FILE` to a custom `.env` file path):

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional: override the default model (defaults to gemini-3.5-flash-lite)
GEMINI_MODEL=gemini-3.5-flash-lite
```

You can also set `GEMINI_API_KEY`, `GEMINI_MODEL`, or `AI_INCIDENT_ENV_FILE` directly in your shell environment.

---

## Running the Application

Start the FastAPI server from the project root (single worker recommended due to in-memory SOP storage):

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the local web workspace in your browser:

```text
http://127.0.0.1:8000/
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Electric Violet web workspace (`static/index.html`). |
| `GET` | `/health` | Returns service health JSON (`{"status": "healthy", "service": "ai-incident-resolution-assistant"}`). |
| `POST` | `/upload-sop` | Accepts `multipart/form-data` with a `file` PDF ($\le 5\text{ MB}$), validates PDF readability and extractable text, saves under `uploads/<uuid>.pdf`, and indexes chunks in memory (`201 Created`). |
| `POST` | `/resolve` | Accepts JSON `{ "incident_id": str \| null, "description": str, "top_k": int (1..10, default 3) }`. Retrieves matching SOP chunks and calls Gemini (`guidance_generated`), or returns `insufficient_evidence` without calling Gemini. |
| `POST` | `/analyze-diagnostics` | Accepts JSON `{ "incident_id": str \| null, "description": str, "diagnostic_output": str, "command_context": str \| null, "previous_guidance": str \| null, "top_k": int (1..10, default 3) }` and returns structured 5-section follow-up guidance with source references. |

---

## Running Automated Tests

All unit and endpoint tests mock `google-genai` and `.env` loading—no real Gemini API requests or API keys are required to run the suite:

```bash
python -m unittest discover -s tests -v
```

---

## Temporary Sample Test Data

> **Important:** `tests/sample_test_sop.pdf` is **temporary test data** generated strictly for automated PDF extraction, chunking, retrieval, and endpoint tests. When using the application for real troubleshooting, upload your own authorized organizational SOP PDF documents through the workspace UI or `POST /upload-sop`.

---

## Security Considerations

- **No In-Repo Secrets:** `.env` files are excluded in `.gitignore`, and API keys are loaded from an external config file or environment variables—never hardcoded, logged, or returned in API or frontend responses.
- **Upload Hardening:** `POST /upload-sop` streams uploads in `64 KB` slices with a `5 MB` cap, strips directory traversal from display filenames, stores files under server-generated UUID names, checks `%PDF-` magic bytes and `pypdf` parsing, and deletes partial/failed uploads automatically.
- **Untrusted Input & Prompt-Injection Isolation:** Incident descriptions, pasted diagnostic outputs, and retrieved SOP chunks are wrapped in XML data delimiters and treated strictly as untrusted data.
- **Safe Frontend Rendering:** `static/app.js` renders all backend responses, filenames, and excerpts exclusively via `document.createElement()`, `createTextNode()`, and `textContent` (no `innerHTML`).
- **Sanitized Error Responses:** Internal file paths, API keys, and raw SDK exceptions are never exposed in HTTP `400`, `413`, `500`, or `503` responses.

---

## Current Limitations

- **In-memory document and incident state:** Uploaded chunk indexes (`SOP_CHUNKS`) and document metadata (`UPLOADED_DOCUMENTS`) are stored only in Python process memory (no database or persistent vector store).
- **Resets on server restart or browser refresh:** Restarting the FastAPI server clears indexed chunks in memory; refreshing the browser clears client-side session state (uploaded SOP list and active incident context).
- **Single-worker limitation:** Running multiple Uvicorn workers isolates in-memory chunks per worker process.
- **TF-IDF lexical retrieval:** Retrieval matches exact/normalized vocabulary overlap rather than semantic embeddings, and diagnostic retrieval inspects up to the first `2,000` characters of `diagnostic_output`.
- **No automatic execution of diagnostic commands:** Engineers must run read-only commands manually outside the tool and paste the output.
- **No ticketing-system integration:** Incident IDs are accepted for reference tracking only (no Jira, ServiceNow, or PagerDuty integration).
- **Gemini API dependency:** Live guidance generation requires a valid `GEMINI_API_KEY`, network access, and available Gemini API quota.

---

## Future Improvements

- Persistent SQLite / vector store indexing for SOP chunks and document management endpoints (`GET /documents`, `DELETE /documents/{id}`).
- Semantic embedding or hybrid lexical + vector retrieval.
- Multi-turn incident session persistence across browser reloads.
- Ticketing and observability integrations (Jira, PagerDuty, Prometheus/Loki read-only adapters).
