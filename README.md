# FotoOwl — Image-to-Video Multiagent Pipeline

A LangGraph multiagent system that turns a folder of event photos + a creative brief into a rendered Remotion video — automatically, with no human editor.

---

## Architecture

```
User prompt + image folder
         │
         ▼
   Intent Parser  (gpt-4o-mini)
         │  VideoIntent object
         ▼
   Image Analyser (gpt-4o vision)
         │  analyses + selected images
         ▼
   Storyboard Writer  (gpt-4o) ◄── RAG: style guides
         │  Storyboard JSON
         ▼
   Script Generator   (gpt-4o)  ◄── RAG: Remotion API snippets
         │  Video.tsx
         ▼
   Compiler & Fixer   (gpt-4o-mini) ◄── RAG: error-specific snippets
         │
    ┌────┴──────────────────┐
    │ compile ok?           │ compile fail (retry_count < max_retries)
    ▼                       └──────► Script Generator (retry with error context)
   Renderer (no LLM)
         │                  compile fail (retry_count >= max_retries)
         │                  └──────► Fail Node → FailureReport JSON
         ▼
   output.mp4 + pipeline_state.json
```

### LangGraph graph diagram (Mermaid)

```mermaid
stateDiagram-v2
    [*] --> intent_parser
    intent_parser --> image_analyser
    image_analyser --> storyboard_writer
    storyboard_writer --> script_generator
    script_generator --> compiler_fixer
    compiler_fixer --> renderer : compile ok
    compiler_fixer --> script_generator : compile fail, retries remain
    compiler_fixer --> fail : max retries exceeded
    renderer --> [*]
    fail --> [*]
```

---

## Model Selection Rationale

| Node | Model | Reason |
|------|-------|--------|
| Intent Parser | gpt-4o-mini | Pure extraction — maps a sentence to enum values. No creativity. Cheap. |
| Image Analyser | gpt-4o | Vision capability required. Quality of scene selection directly impacts the final video. |
| Storyboard Writer | gpt-4o | Creative narrative task. Pacing, captions, emotional arc all require high-quality generation. |
| Script Generator | gpt-4o | Code correctness is critical. gpt-4o produces far fewer TypeScript errors than mini. |
| Compiler & Fixer | gpt-4o-mini | The fix is targeted and structured (here's the error, here's the relevant doc, fix it). Mini handles this well at lower cost. On a retry, correctness matters more — if mini fails twice, gpt-4o would be the next escalation. |
| Renderer | no LLM | Deterministic subprocess — `npx remotion render`. No reasoning required. |

**Development tip**: Run with gpt-4o-mini for all nodes during development to save costs, then switch to gpt-4o for final output. The pipeline stays functionally correct — quality degrades slightly on the Script Generator node but the retry loop compensates.

---

## RAG Design

Two Chroma collections, each with a different chunking strategy:

### `style_guides` collection
- **What**: Short documents (~150 words each) describing visual treatment per style — pacing, transitions, colour grade, caption tone.
- **Chunking**: One document = one chunk (whole entry). Style entries describe a coherent aesthetic; splitting them loses the relationship between pacing and caption tone, which must be understood together.
- **Used by**: Storyboard Writer — retrieves the 2 most relevant style entries before generating the storyboard.

### `remotion_api` collection
- **What**: Code snippets showing Remotion API usage — one function/component per snippet (~20-60 lines each).
- **Chunking**: Per-function, per-component. Each snippet is independently useful and retrievable. Small chunks mean the Compiler & Fixer can retrieve exactly the snippet relevant to a specific compile error without noise.
- **Used by**: Script Generator (retrieves relevant patterns before writing code) and Compiler & Fixer (retrieves the snippet most relevant to the error text on each retry).

---

## Setup

### Prerequisites
- Python 3.11+
- Node.js 18+
- An OpenAI API key

### Install

```bash
# Clone and install Python deps
git clone https://github.com/bhupeshther003/fotoowl-pipeline
cd fotoowl-pipeline
pip install -r requirements.txt

# Install Remotion (Node)
cd remotion_project
npm install
cd ..

# Configure
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Run

```bash
# Download the provided image folder from Google Drive into ./images/
# then run:

python main.py \
  --images ./images \
  --prompt "Cinematic wedding reel, slow and emotional, warm tones, minimal text"

# Try a different prompt on the same images to see prompt-driven variation:
python main.py \
  --images ./images \
  --prompt "Upbeat birthday reel, fast cuts, bold captions, energetic"
```

### Run tests (no API key needed)

```bash
pytest tests/ -v
```

---

## Sample Output

The `sample_output/` folder contains:
- `storyboard.json` — example storyboard for a cinematic prompt
- `Video.tsx` — example generated Remotion script
- `pipeline_state.json` — full pipeline trace

---

## Known Limitations & What I'd Do Differently

1. **Remotion render in CI**: tsc + npx render requires Node in the Python environment. The test suite mocks `subprocess.run` cleanly, but a CI pipeline would need Docker with both Python and Node.

2. **Image upload**: The pipeline reads local images. In production (FotoOwl's actual use case), images would come from cloud storage — S3 or GCS. Adding a `image_downloader_node` before the analyser would be a natural first extension.

3. **Multi-head attention on images**: Currently all images are analysed in one batch vision call. For 30+ images, batching into groups of 8 with partial results merged would be more reliable.

4. **Retry escalation**: On a failed retry, I'd escalate from gpt-4o-mini to gpt-4o for the fix attempt (currently both use mini). Easy to add — just change the model in the second tsc path of `compiler_fixer_node`.

5. **Storyboard variety**: The RAG style guide seed data is small (5 entries). A richer guide set would produce more differentiated storyboards across unusual prompts.
