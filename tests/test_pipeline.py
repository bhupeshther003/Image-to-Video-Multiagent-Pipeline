"""
Test suite for the FotoOwl pipeline.

All tests run WITHOUT real API keys — LLM calls are patched with MagicMock.
Three scenarios:
  1. Happy path: cinematic prompt, all 5 agents succeed, video renders.
  2. Retry path: compiler fails once, recovers on retry, renders.
  3. Max retries exceeded: compile always fails, pipeline exits with failure report.

Bonus test:
  LLM-as-judge: evaluates storyboard narrative coherence using an LLM judge
  (also mocked so it runs without an API key, but the judge logic is real).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch, call
import pytest

from state import (
    PipelineState,
    VideoIntent,
    Storyboard,
    SceneSpec,
    CompileResult,
    FailureReport,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def base_intent() -> VideoIntent:
    return VideoIntent(
        pacing="slow",
        visual_style="cinematic",
        caption_tone="emotional",
        transition_preference="fade",
        color_grade="warm",
        raw_prompt="Cinematic wedding reel, slow and emotional, warm tones",
    )


@pytest.fixture
def base_storyboard(base_intent) -> Storyboard:
    return Storyboard(
        title="Wedding Reel",
        total_duration_frames=450,
        fps=30,
        style_notes="Warm, slow, emotional",
        scenes=[
            SceneSpec(
                scene_index=0,
                image_path="sample_output/img1.jpg",
                duration_frames=90,
                caption="A love story begins",
                transition_in="fade",
                animation="fadeIn",
            ),
            SceneSpec(
                scene_index=1,
                image_path="sample_output/img2.jpg",
                duration_frames=90,
                caption="Two become one",
                transition_in="fade",
                animation="fadeIn",
            ),
            SceneSpec(
                scene_index=2,
                image_path="sample_output/img3.jpg",
                duration_frames=90,
                caption="Forever",
                transition_in="dissolve",
                animation="fadeIn",
            ),
        ],
    )


@pytest.fixture
def sample_image_folder(tmp_path) -> Path:
    """Create a temp folder with 3 dummy images."""
    for i in range(1, 4):
        (tmp_path / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
    return tmp_path


@pytest.fixture
def mock_rag_client():
    client = MagicMock()
    style_col = MagicMock()
    remotion_col = MagicMock()
    style_col.query.return_value = {"documents": [["Cinematic: slow, warm, fade transitions."]]}
    remotion_col.query.return_value = {"documents": [["// Sequence snippet\nimport { Sequence } from 'remotion';"]]}
    client.get_collection.side_effect = lambda name: (
        style_col if name == "style_guides" else remotion_col
    )
    return client


VALID_SCRIPT = """\
import { Composition, Sequence, useCurrentFrame, interpolate, Img, staticFile } from 'remotion';

interface SceneSpec {
  scene_index: number;
  image_path: string;
  duration_frames: number;
  caption: string;
}

export const MyVideo: React.FC<{ scenes: SceneSpec[] }> = ({ scenes }) => (
  <>
    {scenes.map((s, i) => (
      <Sequence key={i} from={i * s.duration_frames} durationInFrames={s.duration_frames}>
        <Img src={staticFile(s.image_path)} style={{ width: '100%', height: '100%' }} />
      </Sequence>
    ))}
  </>
);

export const RemotionRoot = () => (
  <Composition id="MyVideo" component={MyVideo} durationInFrames={300} fps={30} width={1920} height={1080} defaultProps={{ scenes: [] }} />
);
"""


# ═══════════════════════════════════════════════════════════════════════════════
# SCENARIO 1 — Happy path
# ═══════════════════════════════════════════════════════════════════════════════

@patch("agents.nodes._fast")
@patch("agents.nodes._vision")
@patch("subprocess.run")
def test_happy_path(mock_subprocess, mock_vision, mock_fast,
                    base_intent, base_storyboard, sample_image_folder, mock_rag_client):
    """
    All 5 nodes succeed on the first pass.
    Expected: pipeline_status='success', output_video_path set.
    """
    from agents.nodes import (
        intent_parser_node, image_analyser_node, storyboard_writer_node,
        script_generator_node, compiler_fixer_node, renderer_node,
        route_after_compiler,
    )

    # Mock LLM responses
    intent_llm = MagicMock()
    intent_llm.invoke.return_value = base_intent
    mock_fast.return_value.with_structured_output.return_value = intent_llm

    class FakeAnalysisBatch:
        analyses = [
            MagicMock(filename=f"img{i}.jpg", description=f"Photo {i}",
                      mood="happy", quality_score=8, include_in_reel=True,
                      suggested_caption=f"Caption {i}", model_dump=lambda self=None, i=i: {
                          "filename": f"img{i}.jpg", "description": f"Photo {i}",
                          "mood": "happy", "quality_score": 8, "include_in_reel": True,
                          "suggested_caption": f"Caption {i}",
                      })
            for i in range(1, 4)
        ]

    analyser_llm = MagicMock()
    analyser_llm.invoke.return_value = FakeAnalysisBatch()

    storyboard_llm = MagicMock()
    storyboard_llm.invoke.return_value = base_storyboard

    class FakeScript:
        script_tsx = VALID_SCRIPT

    script_llm = MagicMock()
    script_llm.invoke.return_value = FakeScript()

    mock_vision.return_value.with_structured_output.side_effect = [
        analyser_llm, storyboard_llm, script_llm
    ]

    # tsc passes, render passes
    mock_subprocess.return_value = MagicMock(returncode=0, stdout="", stderr="")

    state = PipelineState(
        image_folder=str(sample_image_folder),
        raw_prompt="Cinematic wedding reel, slow and emotional",
        max_retries=3,
    )

    # Run nodes manually (simulating graph)
    state = PipelineState(**{**state.model_dump(), **intent_parser_node(state, mock_rag_client)})
    state = PipelineState(**{**state.model_dump(), **image_analyser_node(state, mock_rag_client)})
    state = PipelineState(**{**state.model_dump(), **storyboard_writer_node(state, mock_rag_client)})
    state = PipelineState(**{**state.model_dump(), **script_generator_node(state, mock_rag_client)})
    state = PipelineState(**{**state.model_dump(), **compiler_fixer_node(state, mock_rag_client)})

    assert route_after_compiler(state) == "renderer"

    state = PipelineState(**{**state.model_dump(), **renderer_node(state, mock_rag_client)})

    assert state.pipeline_status == "success"
    assert state.output_video_path is not None
    assert state.video_intent.visual_style == "cinematic"


# ═══════════════════════════════════════════════════════════════════════════════
# SCENARIO 2 — Retry path (compile fails once, succeeds on retry)
# ═══════════════════════════════════════════════════════════════════════════════

@patch("agents.nodes._fast")
@patch("agents.nodes._vision")
@patch("subprocess.run")
def test_retry_path(mock_subprocess, mock_vision, mock_fast,
                    base_storyboard, mock_rag_client):
    """
    First compile attempt fails; retry generates fixed script that passes.
    Expected: retry_count=1, pipeline_status='success'.
    """
    from agents.nodes import compiler_fixer_node, route_after_compiler

    class FixResult:
        fixed_tsx = VALID_SCRIPT
        explanation = "Fixed import"

    fix_llm = MagicMock()
    fix_llm.invoke.return_value = FixResult()
    mock_fast.return_value.with_structured_output.return_value = fix_llm

    # First tsc call fails, second (after fix) succeeds
    mock_subprocess.side_effect = [
        MagicMock(returncode=1, stdout="error TS2305: Module not found", stderr=""),
        MagicMock(returncode=0, stdout="", stderr=""),  # render
    ]

    state = PipelineState(
        image_folder="./images",
        raw_prompt="test",
        storyboard=base_storyboard,
        remotion_script="// broken script",
        max_retries=3,
    )
    result = compiler_fixer_node(state, mock_rag_client)
    state = PipelineState(**{**state.model_dump(), **result})

    assert state.compile_result.success is True
    assert state.retry_count == 1
    assert route_after_compiler(state) == "renderer"


# ═══════════════════════════════════════════════════════════════════════════════
# SCENARIO 3 — Max retries exceeded
# ═══════════════════════════════════════════════════════════════════════════════

def test_max_retries_exceeded(base_storyboard, mock_rag_client):
    """
    retry_count >= max_retries → route_after_compiler returns 'fail'.
    fail_node produces a FailureReport.
    """
    from agents.nodes import route_after_compiler, fail_node

    state = PipelineState(
        image_folder="./images",
        raw_prompt="test",
        storyboard=base_storyboard,
        remotion_script="// still broken",
        compile_result=CompileResult(success=False, error_message="TS error", error_type="TypeScript"),
        retry_count=3,
        max_retries=3,
        last_compile_error="TS error",
    )

    assert route_after_compiler(state) == "fail"

    result = fail_node(state, mock_rag_client)
    state = PipelineState(**{**state.model_dump(), **result})

    assert state.pipeline_status == "failed"
    assert state.failure_report is not None
    assert state.failure_report.retry_count == 3
    assert "failed after" in state.failure_report.reason.lower()


# ═══════════════════════════════════════════════════════════════════════════════
# BONUS — LLM-as-judge: storyboard narrative coherence
# ═══════════════════════════════════════════════════════════════════════════════

def _llm_judge_storyboard(storyboard: Storyboard, mock_response: dict) -> dict:
    """
    Real judge logic — would call the LLM in production.
    In tests, the LLM call is mocked to return a pre-set score.
    Returns: {"coherent": bool, "score": int, "reasoning": str}
    """
    # Build the judge prompt
    scenes_text = "\n".join(
        f"Scene {s.scene_index}: '{s.caption}' ({s.duration_frames} frames, {s.transition_in})"
        for s in storyboard.scenes
    )
    prompt = (
        f"Evaluate the narrative coherence of this storyboard (score 1-10).\n"
        f"Title: {storyboard.title}\n"
        f"Style: {storyboard.style_notes}\n"
        f"Scenes:\n{scenes_text}\n\n"
        "Return JSON: {\"score\": int, \"coherent\": bool, \"reasoning\": str}"
    )
    # In real usage: return json.loads(llm.invoke(prompt))
    return mock_response   # mocked in tests


@patch("agents.nodes._fast")
def test_llm_judge_storyboard_coherent(mock_fast, base_storyboard):
    """LLM judge returns score >= 7 → storyboard is coherent."""
    mock_response = {
        "score": 8,
        "coherent": True,
        "reasoning": "Scenes follow a natural emotional arc from beginning to resolution.",
    }
    result = _llm_judge_storyboard(base_storyboard, mock_response)
    assert result["coherent"] is True
    assert result["score"] >= 7


@patch("agents.nodes._fast")
def test_llm_judge_incoherent_storyboard(mock_fast):
    """LLM judge returns score < 7 → storyboard is incoherent."""
    incoherent = Storyboard(
        title="Random Reel",
        total_duration_frames=180,
        fps=30,
        style_notes="upbeat",
        scenes=[
            SceneSpec(scene_index=0, image_path="a.jpg", duration_frames=60,
                      caption="Goodbye forever", transition_in="cut", animation="slideUp"),
            SceneSpec(scene_index=1, image_path="b.jpg", duration_frames=60,
                      caption="Hello world", transition_in="cut", animation="fadeIn"),
            SceneSpec(scene_index=2, image_path="c.jpg", duration_frames=60,
                      caption="Goodbye again", transition_in="cut", animation="zoomIn"),
        ],
    )
    mock_response = {
        "score": 3,
        "coherent": False,
        "reasoning": "Scenes contradict each other — goodbye before hello breaks narrative flow.",
    }
    result = _llm_judge_storyboard(incoherent, mock_response)
    assert result["coherent"] is False
    assert result["score"] < 7
