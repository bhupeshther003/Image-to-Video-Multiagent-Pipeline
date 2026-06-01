"""
Entry point for the FotoOwl Image-to-Video pipeline.

Usage:
    python main.py --images ./images --prompt "Cinematic wedding reel, slow and emotional, warm tones"
    python main.py --images ./images --prompt "Upbeat birthday reel, fast cuts, bold captions"

The pipeline writes:
    sample_output/storyboard.json     — storyboard JSON
    sample_output/Video.tsx           — generated Remotion script
    sample_output/pipeline_state.json — full pipeline trace
    sample_output/output.mp4          — rendered video (if render succeeds)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.store import build_rag_store
from graph import build_graph
from state import PipelineState


def run_pipeline(image_folder: str, prompt: str, max_retries: int = 3) -> PipelineState:
    print("🔧  Building RAG store...")
    rag_client = build_rag_store()

    print("🔧  Compiling LangGraph...")
    graph = build_graph(rag_client)

    initial_state = PipelineState(
        image_folder=image_folder,
        raw_prompt=prompt,
        max_retries=max_retries,
    )

    print("🚀  Running pipeline...")
    final_state_dict: dict = {}
    for step in graph.stream(initial_state, stream_mode="values"):
        node_name = list(step.keys())[-1] if step else "?"
        print(f"   ✓  {node_name}")
        final_state_dict = step

    # Reconstruct typed state from final dict
    final_state = PipelineState(**final_state_dict) if final_state_dict else initial_state

    # ── Write outputs ─────────────────────────────────────────────────────────
    out = Path("sample_output")
    out.mkdir(exist_ok=True)

    if final_state.storyboard:
        (out / "storyboard.json").write_text(
            final_state.storyboard.model_dump_json(indent=2)
        )
        print(f"📄  Storyboard → {out / 'storyboard.json'}")

    if final_state.remotion_script:
        (out / "Video.tsx").write_text(final_state.remotion_script)
        print(f"📄  Script     → {out / 'Video.tsx'}")

    (out / "pipeline_state.json").write_text(
        final_state.model_dump_json(indent=2, exclude={"remotion_script"})
    )
    print(f"📄  Trace      → {out / 'pipeline_state.json'}")

    if final_state.pipeline_status == "success":
        print(f"🎬  Video      → {final_state.output_video_path}")
    elif final_state.failure_report:
        print(f"❌  Pipeline failed: {final_state.failure_report.reason}")
        (out / "failure_report.json").write_text(
            final_state.failure_report.model_dump_json(indent=2)
        )

    return final_state


def main():
    parser = argparse.ArgumentParser(description="FotoOwl Image-to-Video pipeline")
    parser.add_argument("--images", required=True, help="Path to folder of event images")
    parser.add_argument("--prompt", required=True, help="Creative brief for the video")
    parser.add_argument("--max-retries", type=int, default=3, help="Max compile retries")
    args = parser.parse_args()

    if not Path(args.images).is_dir():
        print(f"Error: {args.images} is not a directory", file=sys.stderr)
        sys.exit(1)

    state = run_pipeline(args.images, args.prompt, args.max_retries)
    sys.exit(0 if state.pipeline_status == "success" else 1)


if __name__ == "__main__":
    main()
