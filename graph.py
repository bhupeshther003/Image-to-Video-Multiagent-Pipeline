"""
LangGraph StateGraph — the pipeline graph definition.

Graph structure:
    START
      │
      ▼
  intent_parser
      │
      ▼
  image_analyser
      │
      ▼
  storyboard_writer
      │
      ▼
  script_generator  ◄──────────────────┐
      │                                 │ (retry: compile failed, retries remain)
      ▼                                 │
  compiler_fixer ──── route_after_compiler
      │                                 │
      │ (compile ok)                    │ (max retries hit)
      ▼                                 ▼
  renderer                           fail_node
      │                                 │
      ▼                                 ▼
     END                               END
"""
from __future__ import annotations

import functools
from typing import Any
import chromadb

from langgraph.graph import StateGraph, START, END

from state import PipelineState
from agents.nodes import (
    intent_parser_node,
    image_analyser_node,
    storyboard_writer_node,
    script_generator_node,
    compiler_fixer_node,
    renderer_node,
    fail_node,
    route_after_compiler,
)


def _bind(fn, rag_client: chromadb.ClientAPI):
    """Bind the RAG client into a node function (nodes receive state + client)."""
    @functools.wraps(fn)
    def wrapper(state: PipelineState) -> dict:
        return fn(state, rag_client)
    return wrapper


def build_graph(rag_client: chromadb.ClientAPI) -> Any:
    """
    Build and compile the LangGraph StateGraph.
    Returns a compiled graph ready for .invoke() or .stream().
    """
    builder = StateGraph(PipelineState)

    # ── Register nodes ────────────────────────────────────────────────────────
    builder.add_node("intent_parser",      _bind(intent_parser_node,      rag_client))
    builder.add_node("image_analyser",     _bind(image_analyser_node,     rag_client))
    builder.add_node("storyboard_writer",  _bind(storyboard_writer_node,  rag_client))
    builder.add_node("script_generator",   _bind(script_generator_node,   rag_client))
    builder.add_node("compiler_fixer",     _bind(compiler_fixer_node,     rag_client))
    builder.add_node("renderer",           _bind(renderer_node,           rag_client))
    builder.add_node("fail",               _bind(fail_node,               rag_client))

    # ── Linear edges ──────────────────────────────────────────────────────────
    builder.add_edge(START,              "intent_parser")
    builder.add_edge("intent_parser",    "image_analyser")
    builder.add_edge("image_analyser",   "storyboard_writer")
    builder.add_edge("storyboard_writer","script_generator")
    builder.add_edge("script_generator", "compiler_fixer")

    # ── Conditional edge: retry loop or proceed ────────────────────────────────
    builder.add_conditional_edges(
        "compiler_fixer",
        route_after_compiler,
        {
            "script_generator": "script_generator",   # retry
            "renderer":         "renderer",            # compile ok
            "fail":             "fail",                # max retries
        },
    )

    # ── Terminal edges ────────────────────────────────────────────────────────
    builder.add_edge("renderer", END)
    builder.add_edge("fail",     END)

    return builder.compile()
