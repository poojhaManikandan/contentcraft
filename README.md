# ContentCraft

**AI-Based Content Generation and Text Summarization System**

ContentCraft is a Python and Streamlit writing assistant that generates content, summarizes
text and documents, rewrites passages and extracts keywords.

ContentCraft is **fully local and API-key-free**. Every AI request is handled by
[Ollama](https://ollama.com) running on your own laptop using the `qwen2.5:3b` model. There is no
Gemini, OpenAI, Groq, OpenRouter or other cloud AI call, and therefore no API key, account or paid
service is required.

> **Privacy:** your text and prompts stay between the Streamlit process and Ollama on your
> machine. Nothing is sent to a third-party AI provider.

---

## 1. Features

| Module | What it does | Needs Ollama? |
| --- | --- | --- |
| Content Generator | Blogs, articles, essays, emails, reports, social posts and study notes with five tones | Yes |
| Text Summarizer | Extractive TF-IDF summaries and abstractive Qwen summaries in short, medium or detailed lengths | Abstractive only |
| Document Summarizer | Reads PDF, DOCX and TXT files, chunks long text and creates a final summary plus key points | Abstractive only |
| Text Rewriter | Rewrites text as professional, academic, simple English, formal or concise | Yes |
| Keyword Extractor | TF-IDF keywords, scores and important sentences | No |
| Export Center | Copy results or download TXT, DOCX and PDF files | No |

Additional UI features:

- Sidebar navigation and a dashboard.
- Ollama connection status with the selected model name and a **Test connection** button.
- Clear setup help when Ollama is offline or the model is missing.
- Loading indicators and honest error messages; no fake AI results.
- LAN access hint for presentations.
- Results stay in the browser session; there is no database and no login.

---

## 2. Technology Stack

- Python 3.11+ (tested with Python 3.13)
- Streamlit for the web interface
- Ollama with `qwen2.5:3b` for all language-model work
- NLTK for sentence tokenization and stopwords
- scikit-learn for TF-IDF
- PyMuPDF for PDF text extraction and PDF export
- python-docx for DOCX extraction and export
- requests for the Ollama HTTP API
- pandas for displaying keyword tables

Extractive summarization and keyword extraction run entirely in Python and do not use the LLM.

---

## 3. Project Structure

```text
contentcraft/
|-- app.py                          # Streamlit UI, dashboard and navigation
|-- ollama_service.py               # Reusable local Ollama service entry point
|-- requirements.txt
|-- README.md
|-- Dockerfile
|-- docker-compose.yml              # Optional app + Ollama stack
|-- .streamlit/
|   |-- config.toml                 # Theme, upload limit, LAN address
|   `-- secrets.toml.example        # Optional Ollama settings
|-- ai_engine/
|   |-- errors.py                   # Shared ModelError
|   |-- local_model.py              # Ollama HTTP client and status checks
|   |-- model_client.py             # TextModel interface
|   |-- prompts.py                  # Prompt templates
|   `-- provider.py                 # Local Ollama provider selection
|-- modules/
|   |-- content_generator.py
|   |-- document_processor.py
|   |-- keyword_extractor.py
|   |-- summarizer.py
|   `-- text_rewriter.py
|-- utils/
|   |-- export_manager.py
|   `-- text_cleaner.py
|-- assets/styles.css
`-- tests/
    |-- test_app.py                 # Streamlit UI smoke tests
    |-- test_core.py                # Module and Ollama client tests
    `-- test_ollama_service.py      # Local service and provider tests
```

---

## 4. Installation

### 4.1 Install Python dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the NLTK data once:

```powershell
python -m nltk.downloader punkt punkt_tab stopwords
```

The app also downloads the data automatically on first use when needed.

### 4.2 Install Ollama

1. Download Ollama from <https://ollama.com/download>.
2. Install it and make sure the Ollama application is running.
3. Verify the server:

```powershell
Invoke-WebRequest http://localhost:11434/api/tags -UseBasicParsing
```

You should receive JSON. If the request is refused, start Ollama with `ollama serve`.

### 4.3 Download the model

```powershell
ollama pull qwen2.5:3b
ollama list
```

The model is about 2 GB and runs comfortably on a typical laptop with 8 GB of RAM.

---

## 5. Running ContentCraft

### 5.1 Normal local run

```powershell
streamlit run app.py
```

Open <http://localhost:8501>. The sidebar should show **Local model ready** and
`qwen2.5:3b`.

### 5.2 Presentation mode (same Wi-Fi)

Start the app so other devices on your network can reach it:

```powershell
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

`.streamlit/config.toml` already sets `address = "0.0.0.0"`, so the button/command above works
from any shell.

Find your laptop's local IP address:

```powershell
ipconfig
```

Look for the IPv4 address of your Wi-Fi adapter, for example `192.168.1.42`. Your professor and
classmates can then open:

```text
http://192.168.1.42:8501
```

The sidebar shows this URL automatically when a LAN address is detected.

Important network guidance:

- Keep **Ollama** on `http://localhost:11434`. Do not forward or expose port `11434`.
- Only expose Streamlit port `8501` on the trusted local network.
- On Windows, allow Python/Streamlit through the firewall for **Private networks** only:

```powershell
netsh advfirewall firewall add rule name="ContentCraft 8501" dir=in action=allow protocol=TCP localport=8501 profile=private
```

- If the page does not load from another device, check that both devices are on the same Wi-Fi,
  that the access point does not use client isolation, and that the firewall rule above exists.
- Stop the app when the presentation ends.

All visitors share the same Ollama instance on your laptop. Ollama handles one generation at a
time by default, so simultaneous large requests may queue. Keep demonstrations to a few users at
once for the smoothest experience.

---

## 6. Configuration

Defaults are read from environment variables first, then from Streamlit secrets.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model used for generation, summaries and rewrites |
| `OLLAMA_NUM_CTX` | `8192` | Context window requested from Ollama |

Example PowerShell session:

```powershell
$env:OLLAMA_MODEL = "qwen2.5:3b"
$env:OLLAMA_HOST = "http://localhost:11434"
streamlit run app.py
```

Optional `.streamlit/secrets.toml`:

```toml
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_NUM_CTX = "8192"
```

**No API keys are used anywhere in this project.** The sidebar allows changing the Ollama URL and
model for the current session without editing files.

---

## 7. How It Works

1. `app.py` initializes session state and reads the Ollama URL and model.
2. `get_model()` returns an `OllamaService` from `ollama_service.py` for the selected settings.
3. `OllamaService` (in `ai_engine/local_model.py`) calls the Ollama HTTP API:
   - `GET /api/tags` to check that Ollama is running and the model is installed.
   - `POST /api/generate` to generate content, summaries and rewrites.
4. All AI modules receive the same model object through the `TextModel` interface:
   - `modules/content_generator.py`
   - `modules/summarizer.py`
   - `modules/document_processor.py`
   - `modules/text_rewriter.py`
5. Extractive summarization and keyword extraction use NLTK and scikit-learn TF-IDF and never call
   Ollama.
6. `utils/export_manager.py` builds TXT, DOCX and PDF files in memory for Streamlit downloads.

Prompts live in `ai_engine/prompts.py` so behaviour is easy to review and tune. The UI checks the
Ollama connection before AI actions and shows a direct error if the server is offline or the model
is missing. It never switches to a cloud provider and never fabricates results.

---

## 8. Testing

Run the full test suite:

```powershell
python -m unittest discover -s tests -v
```

The suite covers:

- Ollama offline handling, missing model, successful generation and timeouts.
- Local-only provider selection that ignores cloud API keys.
- Content generation, rewriting, extractive and abstractive summarization.
- Long-document chunking and map-reduce summaries.
- PDF, DOCX and TXT extraction and invalid files.
- Keyword extraction.
- TXT, DOCX and PDF exports.
- Every Streamlit page and the extractive summary and keyword UI flows.

Manual checks:

| Scenario | Expected result |
| --- | --- |
| Ollama running, model installed | Sidebar shows **Local model ready** |
| Ollama not running | Sidebar shows **Ollama offline** with setup help |
| Model not installed | Sidebar shows **Model not installed** and `ollama pull qwen2.5:3b` |
| Content generation | Text appears with a loading spinner |
| Short and long summaries | Extractive works offline; abstractive uses Ollama |
| PDF/DOCX/TXT uploads | Text is extracted and summarized |
| Rewrite | Text is rewritten in the selected style |
| Keyword extraction | Works without Ollama |
| Several LAN users | Each browser gets an independent Streamlit session |
| Request timeout | A clear timeout message appears; the app keeps running |

To simulate an unavailable Ollama without stopping it:

```powershell
$env:OLLAMA_HOST = "http://127.0.0.1:1"
streamlit run app.py
```

Set the normal URL again or use the sidebar to restore the connection.

---

## 9. Docker (optional)

Build and start the app together with Ollama:

```powershell
docker compose up -d --build
```

The `ollama-pull` service waits for Ollama to become healthy, downloads the model, and only then
lets the app container start. The first run therefore takes as long as the model download (about
2 GB for `qwen2.5:3b`); later runs reuse the `ollama_models` volume and start immediately.

Open <http://localhost:8501>. The Compose file points the app at Ollama at
`http://ollama:11434`. Model files are stored in the `ollama_models` volume. Ollama is bound to
`127.0.0.1` on the host, so it is not exposed to the network.

To use a different model, set `OLLAMA_MODEL` before starting Compose; the same value is used by the
app and the pull service:

```powershell
$env:OLLAMA_MODEL = "qwen2.5:7b"
docker compose up -d --build
```

To re-download the model or recover from a failed pull:

```powershell
docker compose run --rm ollama-pull
```

---

## 10. Troubleshooting

### "Ollama is not reachable at ..."

- Start the Ollama application, or run `ollama serve`.
- Confirm the sidebar URL is `http://localhost:11434`.
- Verify with `Invoke-WebRequest http://localhost:11434/api/tags -UseBasicParsing`.

### "Model 'qwen2.5:3b' is not installed"

```powershell
ollama pull qwen2.5:3b
ollama list
```

### The first response is slow

The first request loads the model into memory. Later requests are faster. Very long documents are
summarized in chunks, so they take longer than short text.

### "Generation timed out"

- Try a shorter input or a smaller target word count.
- Close other memory-heavy applications.
- Keep the app to a few simultaneous users on a laptop.

### Other devices cannot open the LAN URL

- Start Streamlit with `--server.address 0.0.0.0`.
- Use the IPv4 address of the laptop, not `localhost`, on the other device.
- Allow port `8501` through the firewall for private networks.
- Make sure both devices are on the same Wi-Fi and the network allows device-to-device traffic.

### Slow or unstable generation with many users

Ollama processes requests on one laptop. For a classroom demo, ask users to generate one item at a
time. A smaller `OLLAMA_NUM_CTX` reduces memory use at the cost of shorter context.

---

## 11. Limitations

- Content is generated by a 3B local model. Review facts, numbers and wording before submitting
  work. The app instructs the model not to invent statistics or citations, but it can still make
  mistakes.
- No web search, retrieval-augmented generation or fact-checking is included.
- Scanned image-only PDFs are not supported; OCR is not part of this project.
- Results are not saved. They live in the Streamlit session and disappear when the session ends.
- The app has no login. Anyone who can reach the LAN URL can use it while it is running. Do not
  expose it to the public internet without adding authentication.
- Ollama port `11434` must stay private. Only the Streamlit port should be shared on the trusted
  network.

---

## 12. Quick Command Reference

```powershell
# setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords

# local model
ollama pull qwen2.5:3b
ollama list

# run locally
streamlit run app.py

# presentation mode
streamlit run app.py --server.address 0.0.0.0 --server.port 8501

# tests
python -m unittest discover -s tests -v

# docker
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:3b
```

---

**No API keys. No cloud AI. Just Ollama on your laptop.**
