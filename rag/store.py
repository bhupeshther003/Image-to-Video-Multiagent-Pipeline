"""
RAG layer — two Chroma collections:
  1. style_guides   — short entries per video style (cinematic, upbeat, corporate…)
  2. remotion_api   — Remotion API code snippets for the Script Generator and Fixer

Chunking strategy:
  - Style guides:  whole entry per chunk (they are short, ~150 words each).
                   Embedding a full style entry gives semantic context about pacing,
                   transitions, and mood together — splitting it loses coherence.
  - Code snippets: per-function / per-component chunk (~20-60 lines).
                   Each snippet is independently useful and retrievable on its own.
                   Keeping them small means the error-based retrieval in the Fixer
                   can surface the exact relevant snippet without padding.
"""
from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions

# ─── Seed data ────────────────────────────────────────────────────────────────

STYLE_GUIDES: list[dict] = [
    {
        "id": "style_cinematic",
        "style": "cinematic",
        "content": (
            "Cinematic style: slow pacing (3–5 seconds per scene), warm colour grade, "
            "subtle Ken Burns zoom animations, dissolve or cross-fade transitions. "
            "Captions are sparse — one emotive phrase per scene, centred, lower-third position. "
            "Music should feel orchestral or ambient. Avoid fast cuts. "
            "Let each image breathe. Emphasise emotional moments with longer holds. "
            "Colour grade: warm golden tones, slight vignette, desaturated shadows."
        ),
    },
    {
        "id": "style_upbeat",
        "style": "upbeat",
        "content": (
            "Upbeat style: fast pacing (1–2 seconds per scene), vibrant colour grade, "
            "slide-in or zoom-in animations, sharp cut transitions. "
            "Captions are bold and energetic — short punchy phrases, large font, "
            "sometimes overlaid mid-frame. "
            "Music should feel pop or electronic. Prefer variety in animation direction "
            "across consecutive scenes to add energy. Colour grade: high saturation, bright highlights."
        ),
    },
    {
        "id": "style_corporate",
        "style": "corporate",
        "content": (
            "Corporate style: medium pacing (2–3 seconds per scene), neutral colour grade, "
            "subtle fade or slide transitions. "
            "Captions are professional — title-case, left-aligned or centred, moderate font size. "
            "Emphasise clarity over creativity. Avoid jarring cuts. "
            "Keep animations minimal — gentle fade-in or slight scale-up. "
            "Colour grade: cool neutral, clean whites, slight contrast boost."
        ),
    },
    {
        "id": "style_minimal",
        "style": "minimal",
        "content": (
            "Minimal style: slow to medium pacing (2–4 seconds per scene), "
            "black-and-white or desaturated colour grade, simple cross-fade transitions. "
            "Captions are very sparse — one word or a short phrase, small font. "
            "Rely on the images themselves to tell the story. "
            "Animations are nearly imperceptible — slight opacity fade. "
            "Colour grade: monochrome or very low saturation."
        ),
    },
    {
        "id": "style_dramatic",
        "style": "dramatic",
        "content": (
            "Dramatic style: variable pacing — slow builds interrupted by fast cuts. "
            "High-contrast colour grade, deep blacks, strong shadows. "
            "Transitions: cut, with occasional dramatic zoom or whip-pan effect. "
            "Captions are impactful — bold, large, sometimes staggered word-by-word. "
            "Colour grade: desaturated mid-tones, crushed blacks, selective colour pops."
        ),
    },
]

REMOTION_SNIPPETS: list[dict] = [
    {
        "id": "snippet_composition",
        "topic": "Composition",
        "content": """\
// Registering a Remotion composition
import { Composition } from 'remotion';
import { MyVideo } from './MyVideo';

export const RemotionRoot = () => (
  <Composition
    id="MyVideo"
    component={MyVideo}
    durationInFrames={300}
    fps={30}
    width={1920}
    height={1080}
    defaultProps={{ scenes: [] }}
  />
);
""",
    },
    {
        "id": "snippet_sequence",
        "topic": "Sequence",
        "content": """\
// Sequence: render a component starting at a specific frame offset
import { Sequence } from 'remotion';

export const TimelineExample = () => (
  <>
    <Sequence from={0} durationInFrames={90}>
      <Scene1 />
    </Sequence>
    <Sequence from={90} durationInFrames={60}>
      <Scene2 />
    </Sequence>
  </>
);
""",
    },
    {
        "id": "snippet_useCurrentFrame",
        "topic": "useCurrentFrame interpolate",
        "content": """\
// Driving animations with useCurrentFrame + interpolate
import { useCurrentFrame, interpolate } from 'remotion';

export const FadeIn: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const frame = useCurrentFrame();
  const opacity = interpolate(frame, [0, 20], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  return <div style={{ opacity }}>{children}</div>;
};
""",
    },
    {
        "id": "snippet_staticFile",
        "topic": "staticFile image",
        "content": """\
// Loading an image from the public folder using staticFile
import { Img, staticFile } from 'remotion';

export const Photo: React.FC<{ filename: string }> = ({ filename }) => (
  <Img
    src={staticFile(filename)}
    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
  />
);
""",
    },
    {
        "id": "snippet_spring",
        "topic": "spring animation",
        "content": """\
// Physics-based spring animation
import { spring, useCurrentFrame, useVideoConfig } from 'remotion';

export const SpringZoom: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const scale = spring({ frame, fps, config: { damping: 200 } });
  return (
    <div style={{ transform: `scale(${scale})` }}>{children}</div>
  );
};
""",
    },
    {
        "id": "snippet_caption",
        "topic": "caption text overlay",
        "content": """\
// Animated caption text with fade-in
import { useCurrentFrame, interpolate } from 'remotion';

export const Caption: React.FC<{ text: string }> = ({ text }) => {
  const frame = useCurrentFrame();
  const opacity = interpolate(frame, [0, 15], [0, 1], { extrapolateRight: 'clamp' });
  return (
    <div
      style={{
        position: 'absolute', bottom: 80, left: 0, right: 0,
        textAlign: 'center', color: '#fff', fontSize: 48,
        fontFamily: 'sans-serif', fontWeight: 700, opacity,
        textShadow: '0 2px 8px rgba(0,0,0,0.7)',
      }}
    >
      {text}
    </div>
  );
};
""",
    },
    {
        "id": "snippet_kenburns",
        "topic": "Ken Burns pan zoom animation",
        "content": """\
// Ken Burns zoom effect on a still image
import { useCurrentFrame, useVideoConfig, interpolate } from 'remotion';
import { Img, staticFile } from 'remotion';

export const KenBurns: React.FC<{ src: string; durationInFrames: number }> = ({
  src,
  durationInFrames,
}) => {
  const frame = useCurrentFrame();
  const scale = interpolate(frame, [0, durationInFrames], [1.0, 1.08], {
    extrapolateRight: 'clamp',
  });
  return (
    <div style={{ overflow: 'hidden', width: '100%', height: '100%' }}>
      <Img
        src={staticFile(src)}
        style={{
          width: '100%', height: '100%', objectFit: 'cover',
          transform: `scale(${scale})`, transformOrigin: 'center center',
        }}
      />
    </div>
  );
};
""",
    },
    {
        "id": "snippet_transition_slide",
        "topic": "slide transition between scenes",
        "content": """\
// Slide-in transition: moves element from right, fades in
import { useCurrentFrame, interpolate } from 'remotion';

export const SlideIn: React.FC<{ children: React.ReactNode; direction?: 'left' | 'right' }> = ({
  children,
  direction = 'right',
}) => {
  const frame = useCurrentFrame();
  const x = interpolate(frame, [0, 20], [direction === 'right' ? 100 : -100, 0], {
    extrapolateRight: 'clamp',
  });
  const opacity = interpolate(frame, [0, 20], [0, 1], { extrapolateRight: 'clamp' });
  return (
    <div style={{ transform: `translateX(${x}px)`, opacity }}>{children}</div>
  );
};
""",
    },
]


# ─── Collection builder ────────────────────────────────────────────────────────

def build_rag_store(persist_dir: str = "./chroma_db") -> chromadb.ClientAPI:
    """
    Create (or load) the Chroma vector store with two collections.
    Uses the default SentenceTransformer embedding function (all-MiniLM-L6-v2)
    which runs locally with no API key required.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    ef = embedding_functions.DefaultEmbeddingFunction()

    # ── Collection 1: style guides ────────────────────────────────────────────
    style_col = client.get_or_create_collection(
        name="style_guides",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    if style_col.count() == 0:
        style_col.add(
            ids=[s["id"] for s in STYLE_GUIDES],
            documents=[s["content"] for s in STYLE_GUIDES],
            metadatas=[{"style": s["style"]} for s in STYLE_GUIDES],
        )

    # ── Collection 2: Remotion API code snippets ──────────────────────────────
    remotion_col = client.get_or_create_collection(
        name="remotion_api",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    if remotion_col.count() == 0:
        remotion_col.add(
            ids=[s["id"] for s in REMOTION_SNIPPETS],
            documents=[s["content"] for s in REMOTION_SNIPPETS],
            metadatas=[{"topic": s["topic"]} for s in REMOTION_SNIPPETS],
        )

    return client


def query_style_guides(client: chromadb.ClientAPI, query: str, n: int = 2) -> list[str]:
    col = client.get_collection("style_guides")
    results = col.query(query_texts=[query], n_results=n)
    return results["documents"][0]


def query_remotion_api(client: chromadb.ClientAPI, query: str, n: int = 3) -> list[str]:
    col = client.get_collection("remotion_api")
    results = col.query(query_texts=[query], n_results=n)
    return results["documents"][0]
