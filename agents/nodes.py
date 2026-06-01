"""
FotoOwl pipeline nodes — using Ollama (100% FREE, runs locally, no API key, no quota).

Model routing:
  - Intent Parser:     llama3.2        — fast, small, good at extraction
  - Image Analyser:    llava           — local vision model (sees images)
  - Storyboard Writer: llama3.2        — good at structured creative output
  - Script Generator:  codellama       — code-specific model, best for TSX
  - Compiler & Fixer:  codellama       — same, targeted fix
  - Renderer:          no LLM          — deterministic CLI only

SETUP (one time):
  1. Install Ollama: https://ollama.com/download
  2. Pull models:
       ollama pull llama3.2
       ollama pull llava
       ollama pull codellama
  3. Keep Ollama running: ollama serve

All models run on YOUR machine — no internet needed after download.
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from pydantic import BaseModel
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from state import (
    PipelineState,
    VideoIntent,
    Storyboard,
    SceneSpec,
    CompileResult,
    FailureReport,
)
from rag.store import query_style_guides, query_remotion_api
import chromadb


# ─── LLM clients ──────────────────────────────────────────────────────────────

def _fast() -> ChatOllama:
    """llama3.2 — fast general model for extraction and creative tasks."""
    return ChatOllama(model="llama3.2", temperature=0, format="json")

def _vision() -> ChatOllama:
    """llava — local vision model, can see images."""
    return ChatOllama(model="llava", temperature=0, format="json")

def _coder() -> ChatOllama:
    """codellama — specialized for TypeScript/TSX code generation."""
    return ChatOllama(model="codellama", temperature=0, format="json")


# ─── Helper: encode image to base64 ───────────────────────────────────────────

def _encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ─── Helper: parse structured output from Ollama JSON response ────────────────
# Ollama with format="json" always returns valid JSON string.
# We parse it and validate with the Pydantic model manually.

def _parse(response_text: str, model_class):
    import json as _json
    data = _json.loads(response_text)
    return model_class(**data)


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 1 — Intent Parser
# ═══════════════════════════════════════════════════════════════════════════════

def intent_parser_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Parse raw user prompt → structured VideoIntent.
    Model: llama3.2 — extraction task, runs fast locally.
    """
    llm = _fast()

    prompt = f"""You are a video creative director. Extract structured intent from this user brief.

User brief: {state.raw_prompt}

Respond ONLY with a JSON object with these exact fields:
{{
  "pacing": "slow" or "medium" or "fast",
  "visual_style": "cinematic" or "upbeat" or "corporate" or "minimal" or "dramatic",
  "caption_tone": "emotional" or "bold" or "professional" or "minimal" or "playful",
  "transition_preference": "fade" or "slide" or "cut" or "zoom" or "dissolve",
  "color_grade": "warm" or "cool" or "neutral" or "vibrant",
  "raw_prompt": "{state.raw_prompt}"
}}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = _parse(response.content, VideoIntent)
    result.raw_prompt = state.raw_prompt
    return {"video_intent": result}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 2 — Image Analyser
# ═══════════════════════════════════════════════════════════════════════════════

class ImageAnalysis(BaseModel):
    filename: str
    description: str
    mood: str
    quality_score: int
    include_in_reel: bool
    suggested_caption: str

class ImageAnalysisBatch(BaseModel):
    analyses: list[ImageAnalysis]


def image_analyser_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Analyse images using llava (local vision model).
    Model: llava — only local model that can actually see images.
    Images sent one at a time (llava handles one image per call best).
    """
    folder = Path(state.image_folder)
    image_paths = sorted([
        str(p) for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ])

    intent = state.video_intent
    llm = _vision()
    analyses = []

    for path in image_paths:
        img_b64 = _encode_image(path)
        filename = Path(path).name

        prompt = f"""Analyse this photo for a {intent.visual_style} video reel with {intent.pacing} pacing and {intent.caption_tone} tone.

Respond ONLY with JSON:
{{
  "filename": "{filename}",
  "description": "what you see in the image",
  "mood": "the emotional mood",
  "quality_score": 1 to 10 integer,
  "include_in_reel": true or false,
  "suggested_caption": "short caption matching the tone"
}}"""

        response = llm.invoke([
            HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ])
        ])
        try:
            analysis = _parse(response.content, ImageAnalysis)
            analyses.append(analysis.model_dump())
        except Exception:
            # If vision fails for one image, skip it gracefully
            analyses.append({
                "filename": filename, "description": "Could not analyse",
                "mood": "unknown", "quality_score": 5,
                "include_in_reel": True, "suggested_caption": filename
            })

    selected = [
        str(folder / a["filename"])
        for a in analyses if a["include_in_reel"]
    ]
    return {"image_analyses": analyses, "selected_images": selected}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 3 — Storyboard Writer
# ═══════════════════════════════════════════════════════════════════════════════

def storyboard_writer_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Write storyboard from analyses + intent.
    Model: llama3.2 — creative structured output.
    RAG: fetches style guide context before generating.
    """
    intent = state.video_intent

    # RAG retrieval
    style_docs = query_style_guides(rag_client, f"{intent.visual_style} {intent.pacing} {intent.caption_tone}", n=1)
    style_context = style_docs[0] if style_docs else ""

    selected_analyses = [a for a in state.image_analyses if a["include_in_reel"]]
    images_list = "\n".join(
        f'- {a["filename"]}: {a["description"]} | mood: {a["mood"]} | caption: {a["suggested_caption"]}'
        for a in selected_analyses
    )
    n = len(selected_analyses)

    # Build scenes template for the prompt
    scenes_template = json.dumps([
        {
            "scene_index": i,
            "image_path": selected_analyses[i]["filename"] if i < len(selected_analyses) else f"img{i}.jpg",
            "duration_frames": 90,
            "caption": selected_analyses[i]["suggested_caption"] if i < len(selected_analyses) else "",
            "transition_in": intent.transition_preference,
            "animation": "fadeIn",
            "notes": ""
        }
        for i in range(n)
    ], indent=2)

    llm = _fast()
    prompt = f"""You are a video editor. Create a storyboard for a {intent.visual_style} video reel.

Style guide: {style_context}
Pacing: {intent.pacing} | Tone: {intent.caption_tone} | Transition: {intent.transition_preference}

Images available:
{images_list}

Respond ONLY with this JSON structure (fill in real values, keep all {n} scenes):
{{
  "title": "video title here",
  "total_duration_frames": {n * 90},
  "fps": 30,
  "style_notes": "brief style notes",
  "scenes": {scenes_template}
}}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = _parse(response.content, Storyboard)
    return {"storyboard": result}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 4 — Script Generator
# ═══════════════════════════════════════════════════════════════════════════════

class RemotionScript(BaseModel):
    script_tsx: str

def script_generator_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Generate Remotion TSX composition from storyboard.
    Model: codellama — code-specialized, best for TypeScript/TSX.
    RAG: fetches Remotion API snippets before writing.
    """
    intent = state.video_intent

    # RAG retrieval
    api_docs = query_remotion_api(rag_client, f"Remotion {intent.transition_preference} animation caption sequence", n=3)
    api_context = "\n---\n".join(api_docs)

    error_context = ""
    if state.last_compile_error:
        error_context = f"\n\nFIX THIS COMPILE ERROR:\n{state.last_compile_error}\n"

    scenes_json = state.storyboard.model_dump_json(indent=2)

    llm = _coder()
    prompt = f"""Generate a complete Remotion TSX file for a video composition.

REMOTION API REFERENCE:
{api_context}
{error_context}

STORYBOARD:
{scenes_json}

Rules:
- Component named MyVideo, accepts props: {{ scenes: SceneSpec[] }}
- Use staticFile() for images, useCurrentFrame, interpolate, Sequence from 'remotion'
- Export RemotionRoot registering the Composition
- TypeScript strict mode compatible

Respond ONLY with JSON:
{{ "script_tsx": "...full TSX file content as a string..." }}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = _parse(response.content, RemotionScript)
    return {"remotion_script": result.script_tsx}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 5a — Compiler & Fixer
# ═══════════════════════════════════════════════════════════════════════════════

def compiler_fixer_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Write script to disk, run tsc, attempt LLM fix on failure.
    Model: codellama — targeted code fix.
    """
    script_path = Path("remotion_project/src/Video.tsx")
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(state.remotion_script)

    tsc_result = subprocess.run(
        ["npx", "tsc", "--noEmit", "--jsx", "react", "--esModuleInterop", "true"],
        cwd="remotion_project",
        capture_output=True, text=True, timeout=30,
    )

    if tsc_result.returncode == 0:
        return {"compile_result": CompileResult(success=True), "last_compile_error": None}

    error_msg = tsc_result.stdout + tsc_result.stderr

    # RAG: find snippet relevant to the error
    api_fix_docs = query_remotion_api(rag_client, error_msg[:200], n=2)
    fix_context = "\n---\n".join(api_fix_docs)

    class FixedScript(BaseModel):
        fixed_tsx: str
        explanation: str

    llm = _coder()
    fix_prompt = f"""Fix this TypeScript/Remotion compile error. Return the FULL corrected file.

REMOTION DOCS:
{fix_context}

ERROR:
{error_msg}

CURRENT SCRIPT:
{state.remotion_script}

Respond ONLY with JSON:
{{ "fixed_tsx": "...complete corrected TSX...", "explanation": "what you fixed" }}"""

    fix_response = llm.invoke([HumanMessage(content=fix_prompt)])

    try:
        fix = _parse(fix_response.content, FixedScript)
        script_path.write_text(fix.fixed_tsx)

        tsc_result2 = subprocess.run(
            ["npx", "tsc", "--noEmit", "--jsx", "react", "--esModuleInterop", "true"],
            cwd="remotion_project",
            capture_output=True, text=True, timeout=30,
        )

        if tsc_result2.returncode == 0:
            return {
                "compile_result": CompileResult(success=True, fixed_script=fix.fixed_tsx),
                "remotion_script": fix.fixed_tsx,
                "last_compile_error": None,
                "retry_count": state.retry_count + 1,
            }
        error_msg = tsc_result2.stdout + tsc_result2.stderr
    except Exception:
        pass

    return {
        "compile_result": CompileResult(success=False, error_message=error_msg, error_type="TypeScript"),
        "last_compile_error": error_msg,
        "retry_count": state.retry_count + 1,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 5b — Renderer
# ═══════════════════════════════════════════════════════════════════════════════

def renderer_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """Trigger Remotion CLI render. No LLM."""
    output_path = Path("sample_output/output.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    render_result = subprocess.run(
        ["npx", "remotion", "render", "remotion_project/src/index.ts", "MyVideo", str(output_path)],
        capture_output=True, text=True, timeout=300,
    )

    if render_result.returncode == 0:
        return {"output_video_path": str(output_path), "pipeline_status": "success"}

    return {
        "output_video_path": None,
        "pipeline_status": "failed",
        "failure_report": FailureReport(
            reason="Remotion render failed",
            last_error=render_result.stderr,
            retry_count=state.retry_count,
            storyboard=state.storyboard,
            last_script=state.remotion_script,
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Routing
# ═══════════════════════════════════════════════════════════════════════════════

def route_after_compiler(state: PipelineState) -> str:
    if state.compile_result and state.compile_result.success:
        return "renderer"
    if state.retry_count < state.max_retries:
        return "script_generator"
    return "fail"


def fail_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    return {
        "pipeline_status": "failed",
        "failure_report": FailureReport(
            reason=f"Compilation failed after {state.retry_count} retries.",
            last_error=state.last_compile_error or "unknown error",
            retry_count=state.retry_count,
            storyboard=state.storyboard,
            last_script=state.remotion_script,
        ),
    }
