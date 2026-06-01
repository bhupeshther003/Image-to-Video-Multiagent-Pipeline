"""
The five agent nodes for the FotoOwl pipeline.

Model routing rationale (documented per node):
  - Intent Parser:     gpt-4o-mini  — simple extraction task, cheap, fast
  - Image Analyser:    gpt-4o       — vision capability required, quality matters
  - Storyboard Writer: gpt-4o       — creative, narrative task; quality over cost
  - Script Generator:  gpt-4o       — code generation; correctness critical
  - Compiler & Fixer:  gpt-4o-mini  — targeted, structured fix; cheap is fine
  - Renderer:          no LLM       — deterministic CLI call only

All LLM calls use structured outputs (Pydantic models via .with_structured_output).
No free-text response parsing anywhere.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI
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
# Instantiated lazily at first use so tests can patch before init.

def _mini() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)

def _full() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o", temperature=0.3)


# ─── Helper: encode image to base64 for vision API ────────────────────────────

def _encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _image_ext(path: str) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    return "jpeg" if ext == "jpg" else ext


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 1 — Intent Parser
# ═══════════════════════════════════════════════════════════════════════════════

def intent_parser_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Parse the raw user prompt into a structured VideoIntent object.
    This runs first; every downstream agent reads from video_intent.
    Model: gpt-4o-mini — extraction only, no creativity needed.
    """
    llm = _mini().with_structured_output(VideoIntent)

    result: VideoIntent = llm.invoke([
        SystemMessage(content=(
            "You are a video creative director. Extract structured intent from the user's "
            "brief. Choose exactly from the allowed enum values for each field."
        )),
        HumanMessage(content=f"User brief: {state.raw_prompt}"),
    ])
    result.raw_prompt = state.raw_prompt
    return {"video_intent": result}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 2 — Image Analyser
# ═══════════════════════════════════════════════════════════════════════════════

class _ImageAnalysis:
    """Internal helper — not exposed in state directly."""
    pass

from pydantic import BaseModel

class ImageAnalysis(BaseModel):
    filename: str
    description: str
    mood: str
    quality_score: int          # 1-10
    include_in_reel: bool
    suggested_caption: str

class ImageAnalysisBatch(BaseModel):
    analyses: list[ImageAnalysis]


def image_analyser_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Analyse each image using GPT-4o vision.
    Selects the best subset based on quality and fit with the video intent.
    Model: gpt-4o — vision required; quality matters here.
    """
    folder = Path(state.image_folder)
    image_paths = sorted([
        str(p) for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ])

    intent = state.video_intent
    llm = _full().with_structured_output(ImageAnalysisBatch)

    # Build a multi-image message (vision)
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"Analyse these event photos for a video reel.\n"
                f"Video style: {intent.visual_style}, pacing: {intent.pacing}, "
                f"tone: {intent.caption_tone}.\n"
                f"For each image: describe it, assess mood, rate quality 1-10, "
                f"decide whether to include it in the reel (pick the best 6-8), "
                f"and suggest a short caption matching the tone."
            ),
        }
    ]
    for path in image_paths:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/{_image_ext(path)};base64,{_encode_image(path)}"
            },
        })
        content.append({"type": "text", "text": f"Filename: {Path(path).name}"})

    result: ImageAnalysisBatch = llm.invoke([HumanMessage(content=content)])

    analyses = [a.model_dump() for a in result.analyses]
    selected = [
        str(folder / a["filename"])
        for a in analyses
        if a["include_in_reel"]
    ]
    return {"image_analyses": analyses, "selected_images": selected}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 3 — Storyboard Writer
# ═══════════════════════════════════════════════════════════════════════════════

def storyboard_writer_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Write a structured storyboard from the image analyses and video intent.
    Retrieves style guide context from the RAG store before generating.
    Model: gpt-4o — creative narrative task; quality is the priority.
    """
    intent = state.video_intent

    # RAG retrieval: fetch style context relevant to this intent
    rag_query = f"{intent.visual_style} {intent.pacing} {intent.caption_tone} video style"
    style_docs = query_style_guides(rag_client, rag_query, n=2)
    style_context = "\n---\n".join(style_docs)

    analyses_summary = json.dumps(
        [
            {
                "filename": a["filename"],
                "description": a["description"],
                "mood": a["mood"],
                "suggested_caption": a["suggested_caption"],
            }
            for a in state.image_analyses
            if a["include_in_reel"]
        ],
        indent=2,
    )

    llm = _full().with_structured_output(Storyboard)

    result: Storyboard = llm.invoke([
        SystemMessage(content=(
            "You are a video editor creating a storyboard. "
            "Use the style guide and image analyses to produce a structured storyboard. "
            "Each scene must reference an actual image filename from the analyses. "
            "Duration is in frames at 30 fps. Match pacing to the intent.\n\n"
            f"STYLE GUIDE CONTEXT:\n{style_context}"
        )),
        HumanMessage(content=(
            f"Video intent: {intent.model_dump()}\n\n"
            f"Selected images:\n{analyses_summary}\n\n"
            f"Produce a storyboard with {len(state.selected_images)} scenes."
        )),
    ])
    return {"storyboard": result}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 4 — Script Generator
# ═══════════════════════════════════════════════════════════════════════════════

class RemotionScript(BaseModel):
    script_tsx: str   # full TypeScript/TSX content for the Remotion composition

def script_generator_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Generate a runnable Remotion composition TSX file from the storyboard.
    Retrieves relevant Remotion API snippets from the RAG store.
    On a retry pass, also receives the last compile error as context.
    Model: gpt-4o — code generation; correctness is critical.
    """
    storyboard = state.storyboard
    intent = state.video_intent

    # RAG retrieval: fetch Remotion API snippets relevant to the storyboard
    rag_query = (
        f"Remotion {intent.transition_preference} transition "
        f"{intent.pacing} animation caption sequence composition"
    )
    api_docs = query_remotion_api(rag_client, rag_query, n=4)
    api_context = "\n---\n".join(api_docs)

    error_context = ""
    if state.last_compile_error:
        error_context = (
            f"\n\nPREVIOUS COMPILE ERROR (fix this specifically):\n"
            f"{state.last_compile_error}\n"
            f"This is retry attempt {state.retry_count} of {state.max_retries}."
        )

    storyboard_json = state.storyboard.model_dump_json(indent=2)

    llm = _full().with_structured_output(RemotionScript)

    result: RemotionScript = llm.invoke([
        SystemMessage(content=(
            "You are a Remotion (React video framework) expert. "
            "Generate a complete, compilable TSX file for a Remotion composition "
            "based on the storyboard. Use staticFile() for images. "
            "Use useCurrentFrame, interpolate, Sequence from 'remotion'. "
            "The component must be named 'MyVideo' and accept props: { scenes: SceneSpec[] }. "
            "Export a RemotionRoot that registers the Composition.\n\n"
            f"REMOTION API REFERENCE:\n{api_context}"
            f"{error_context}"
        )),
        HumanMessage(content=f"Storyboard:\n{storyboard_json}"),
    ])
    return {"remotion_script": result.script_tsx}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 5a — Compiler & Fixer
# ═══════════════════════════════════════════════════════════════════════════════

def compiler_fixer_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Write the script to disk, run tsc (TypeScript compiler) to check it.
    On failure, use the error + a targeted RAG lookup to attempt an inline fix.
    Model: gpt-4o-mini — targeted fix; structure matters more than creativity.
    """
    script_path = Path("remotion_project/src/Video.tsx")
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(state.remotion_script)

    # Run tsc dry-run (no emit) from the Remotion project directory
    tsc_result = subprocess.run(
        ["npx", "tsc", "--noEmit", "--jsx", "react", "--esModuleInterop", "true"],
        cwd="remotion_project",
        capture_output=True,
        text=True,
        timeout=30,
    )

    if tsc_result.returncode == 0:
        return {
            "compile_result": CompileResult(success=True),
            "last_compile_error": None,
        }

    error_msg = tsc_result.stdout + tsc_result.stderr

    # RAG retrieval: find the snippet most relevant to the specific error
    api_fix_docs = query_remotion_api(rag_client, error_msg[:200], n=2)
    fix_context = "\n---\n".join(api_fix_docs)

    # Attempt an LLM-driven inline fix
    class FixedScript(BaseModel):
        fixed_tsx: str
        explanation: str

    llm = _mini().with_structured_output(FixedScript)
    fix: FixedScript = llm.invoke([
        SystemMessage(content=(
            "You are a TypeScript/Remotion expert. Fix the compile error in the script. "
            "Return the FULL corrected script (not just the diff).\n\n"
            f"RELEVANT REMOTION DOCS:\n{fix_context}"
        )),
        HumanMessage(content=(
            f"COMPILE ERROR:\n{error_msg}\n\n"
            f"CURRENT SCRIPT:\n{state.remotion_script}"
        )),
    ])

    # Write fixed script and re-run tsc
    script_path.write_text(fix.fixed_tsx)
    tsc_result2 = subprocess.run(
        ["npx", "tsc", "--noEmit", "--jsx", "react", "--esModuleInterop", "true"],
        cwd="remotion_project",
        capture_output=True,
        text=True,
        timeout=30,
    )

    if tsc_result2.returncode == 0:
        return {
            "compile_result": CompileResult(success=True, fixed_script=fix.fixed_tsx),
            "remotion_script": fix.fixed_tsx,
            "last_compile_error": None,
            "retry_count": state.retry_count + 1,
        }

    return {
        "compile_result": CompileResult(
            success=False,
            error_message=tsc_result2.stdout + tsc_result2.stderr,
            error_type="TypeScript",
        ),
        "last_compile_error": tsc_result2.stdout + tsc_result2.stderr,
        "retry_count": state.retry_count + 1,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 5b — Renderer
# ═══════════════════════════════════════════════════════════════════════════════

def renderer_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """
    Trigger the Remotion CLI to render the final video.
    No LLM involved — this is a deterministic subprocess call.
    """
    output_path = Path("sample_output/output.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    render_result = subprocess.run(
        [
            "npx", "remotion", "render",
            "remotion_project/src/index.ts",
            "MyVideo",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    if render_result.returncode == 0:
        return {
            "output_video_path": str(output_path),
            "pipeline_status": "success",
        }

    # Render failed — still mark success=False but don't crash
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
# Conditional edge: route after Compiler
# ═══════════════════════════════════════════════════════════════════════════════

def route_after_compiler(state: PipelineState) -> str:
    """
    Conditional routing after the Compiler & Fixer node:
      - compile succeeded  → "renderer"
      - compile failed, retries remain → "script_generator"  (loop back)
      - compile failed, max retries hit → "fail"
    """
    if state.compile_result and state.compile_result.success:
        return "renderer"
    if state.retry_count < state.max_retries:
        return "script_generator"
    return "fail"


def fail_node(state: PipelineState, rag_client: chromadb.ClientAPI) -> dict:
    """Terminal node when max retries are exhausted."""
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
