"""
Shared typed state for the FotoOwl Image-to-Video multiagent pipeline.
All nodes read from and write to this single object via LangGraph's StateGraph.
"""
from __future__ import annotations
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages


# ─── Structured sub-objects ───────────────────────────────────────────────────

class VideoIntent(BaseModel):
    """Parsed representation of the user's free-text creative brief."""
    pacing: Literal["slow", "medium", "fast"]
    visual_style: Literal["cinematic", "upbeat", "corporate", "minimal", "dramatic"]
    caption_tone: Literal["emotional", "bold", "professional", "minimal", "playful"]
    transition_preference: Literal["fade", "slide", "cut", "zoom", "dissolve"]
    color_grade: Literal["warm", "cool", "neutral", "vibrant"]
    raw_prompt: str


class SceneSpec(BaseModel):
    """One scene in the storyboard."""
    scene_index: int
    image_path: str
    duration_frames: int          # at 30 fps
    caption: str
    transition_in: str
    animation: str                # e.g. "fadeIn", "slideUp", "zoomIn"
    notes: str = ""


class Storyboard(BaseModel):
    """Full narrative storyboard produced by the Storyboard Writer."""
    title: str
    total_duration_frames: int
    fps: int = 30
    scenes: list[SceneSpec]
    style_notes: str


class CompileResult(BaseModel):
    """Output of the Compiler & Fixer node."""
    success: bool
    error_message: Optional[str] = None
    error_type: Optional[str] = None   # e.g. "TypeScript", "import", "syntax"
    fixed_script: Optional[str] = None


class FailureReport(BaseModel):
    """Structured exit when max retries are exceeded."""
    reason: str
    last_error: str
    retry_count: int
    storyboard: Optional[Storyboard] = None
    last_script: Optional[str] = None


# ─── Main pipeline state ──────────────────────────────────────────────────────

class PipelineState(BaseModel):
    """
    Single shared state object for the entire LangGraph StateGraph.
    Every node reads fields it needs and writes back only what it produced.
    """
    # ── Inputs ────────────────────────────────────────────────────────────────
    image_folder: str = ""
    raw_prompt: str = ""

    # ── Parsed intent (Intent Parser output) ──────────────────────────────────
    video_intent: Optional[VideoIntent] = None

    # ── Image analysis (Image Analyser output) ────────────────────────────────
    image_analyses: list[dict] = Field(default_factory=list)
    selected_images: list[str] = Field(default_factory=list)

    # ── Storyboard (Storyboard Writer output) ─────────────────────────────────
    storyboard: Optional[Storyboard] = None

    # ── Remotion script (Script Generator output) ─────────────────────────────
    remotion_script: Optional[str] = None

    # ── Compile & fix loop ────────────────────────────────────────────────────
    compile_result: Optional[CompileResult] = None
    retry_count: int = 0
    max_retries: int = 3
    last_compile_error: Optional[str] = None  # passed back to Script Generator

    # ── Final outputs ─────────────────────────────────────────────────────────
    output_video_path: Optional[str] = None
    failure_report: Optional[FailureReport] = None
    pipeline_status: Literal["running", "success", "failed"] = "running"
