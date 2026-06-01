# FotoOwl — Image-to-Video Multiagent Pipeline

A LangGraph multiagent system that turns event photos + a creative brief into a rendered Remotion video.

## 🆓 100% Free — Runs Locally via Ollama

No API key. No quota. No internet after setup. Everything runs on your machine.

---

## Models Used (all free via Ollama)

| Node | Model | Why |
|------|-------|-----|
| Intent Parser | llama3.2 | Fast, great at JSON extraction |
| Image Analyser | llava | Only local model that can see images |
| Storyboard Writer | llama3.2 | Good structured creative output |
| Script Generator | codellama | Code-specialized, best for TSX |
| Compiler & Fixer | codellama | Same, targeted fix |
| Renderer | no LLM | Deterministic CLI |

---

## Architecture

```
User prompt + image folder
         │
         ▼
   Intent Parser  (llama3.2)
         │  VideoIntent object
         ▼
   Image Analyser (llava — local vision)
         │  analyses + selected images
         ▼
   Storyboard Writer  (llama3.2) ◄── RAG: style guides
         │  Storyboard JSON
         ▼
   Script Generator   (codellama) ◄── RAG: Remotion API snippets
         │  Video.tsx
         ▼
   Compiler & Fixer   (codellama) ◄── RAG: error-specific snippets
         │
    compile ok → Renderer → output.mp4
    compile fail + retries → Script Generator (loop)
    max retries → FailureReport JSON
```

---

## Setup & Run

### Step 1 — Install Ollama

Download from: **https://ollama.com/download**
(Windows / Mac / Linux all supported)

### Step 2 — Pull the 3 models (one time only)

```bash
ollama pull llama3.2
ollama pull llava
ollama pull codellama
```

> llama3.2 ≈ 2GB, llava ≈ 4GB, codellama ≈ 3.8GB
> Total: ~10GB disk space

### Step 3 — Start Ollama

```bash
ollama serve
```

Keep this running in a separate terminal.

### Step 4 — Install Python deps

```bash
cd fotoowl
uv pip install -r requirements.txt
```

### Step 5 — Install Remotion (Node.js)

```bash
cd remotion_project
npm install
cd ..
```

### Step 6 — Add your images

```bash
mkdir images
# copy your .jpg / .png photos into images/
```

### Step 7 — Run

```bash
python main.py --images ./images --prompt "Cinematic wedding reel, slow and emotional, warm tones"
```

```bash
python main.py --images ./images --prompt "Upbeat birthday party, fast cuts, bold captions"
```

### Step 8 — Check outputs

```
sample_output/
├── storyboard.json       ← how images were arranged
├── Video.tsx             ← generated Remotion script
├── pipeline_state.json   ← full agent trace
└── output.mp4            ← final video
```

### Run tests (no models needed — all mocked)

```bash
python -m pytest tests/ -v
```

---

## RAG Design

Two Chroma collections (local, no server needed):

| Collection | Chunking | Used by |
|-----------|---------|---------|
| style_guides | Whole entry per chunk (~150 words). Style attributes (pacing, color, transitions) describe one coherent aesthetic — splitting loses that relationship. | Storyboard Writer |
| remotion_api | Per-function/component (~20-60 lines). Each snippet is independently retrievable. Small chunks let the Fixer pinpoint the exact relevant snippet from an error message. | Script Generator + Compiler Fixer |

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `Connection refused` on port 11434 | Run `ollama serve` in a separate terminal |
| `model not found` | Run `ollama pull llama3.2` etc. |
| `No module named langchain_ollama` | Run `uv pip install -r requirements.txt` |
| llava not seeing images | Make sure image is .jpg or .png, not .heic |
| npm not found | Install Node.js from nodejs.org |
