"""
╔══════════════════════════════════════════════════════════════════╗
║          Vineet's AI Career Agent  —  v3 (RAG + Agentic)        ║
╠══════════════════════════════════════════════════════════════════╣
║  Architecture:                                                   ║
║  ┌─────────────┐   chunk+embed   ┌──────────────┐               ║
║  │  Documents  │ ──────────────► │  FAISS Index │               ║
║  └─────────────┘                 └──────┬───────┘               ║
║                                         │ top-k retrieve         ║
║  User Query ──► [Embed Query] ──────────┘                        ║
║                                         │                        ║
║                                 ┌───────▼──────────┐            ║
║                                 │  Agent (Groq LLM) │            ║
║                                 │  + Tool Calling   │            ║
║                                 └───────┬──────────┘            ║
║                                         │                        ║
║                              ┌──────────▼──────────┐            ║
║                              │  Rolling Memory Mgr  │            ║
║                              └──────────┬──────────┘            ║
║                                         │                        ║
║                              ┌──────────▼──────────┐            ║
║                              │  Streaming Response  │            ║
║                              └─────────────────────┘            ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────
from dotenv import load_dotenv
from groq import Groq
import json
import os
import re
import logging
import requests
from typing import Generator
import numpy as np
from pypdf import PdfReader
import gradio as gr
from datetime import datetime

# Optional RAG dependencies — graceful degradation if not installed
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print(
        "⚠️  sentence-transformers or faiss-cpu not installed.\n"
        "   RAG will be disabled; falling back to full-context mode.\n"
        "   Install with: pip install sentence-transformers faiss-cpu"
    )

load_dotenv(override=True)


# ─────────────────────────────────────────────────────────────────
# LOGGING — persistent fallback for all notifications
# ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    filename="agent_events.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# NOTIFICATIONS — 4-tier fallback chain
# ─────────────────────────────────────────────────────────────────

def _notify_discord(text: str) -> bool:
    url = os.getenv("DISCORD_WEBHOOK_URL", "")
    if not url:
        return False
    try:
        r = requests.post(
            url,
            json={"content": f"🔔 **Career Agent**\n{text}"},
            timeout=5
        )
        return r.status_code == 204
    except Exception as e:
        log.warning(f"Discord failed: {e}")
        return False


def _notify_ntfy(text: str) -> bool:
    topic = os.getenv("NTFY_TOPIC", "")
    if not topic:
        return False
    try:
        r = requests.post(
            f"https://ntfy.sh/{topic}",
            data=text.encode("utf-8"),
            headers={"Title": "Career Agent", "Tags": "briefcase"},
            timeout=5
        )
        return r.status_code == 200
    except Exception as e:
        log.warning(f"ntfy.sh failed: {e}")
        return False


def _notify_pushover(text: str) -> bool:
    token = os.getenv("PUSHOVER_TOKEN", "")
    user  = os.getenv("PUSHOVER_USER", "")
    if not token or not user:
        return False
    try:
        r = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={"token": token, "user": user, "message": text},
            timeout=5
        )
        return r.status_code == 200
    except Exception as e:
        log.warning(f"Pushover failed: {e}")
        return False


def push(text: str) -> None:
    """Central notification dispatcher — never raises, always logs."""
    log.info(f"NOTIFY: {text}")
    if _notify_discord(text):  return
    if _notify_ntfy(text):     return
    if _notify_pushover(text): return
    # All channels failed — already in log file, print for HF Spaces stdout
    print(f"[Notification — logged only]: {text}", flush=True)


# ─────────────────────────────────────────────────────────────────
# DOCUMENT CHUNKER
# Splits raw text into overlapping word-based chunks for embedding.
# Word-based (not character-based) to respect semantic boundaries.
# ─────────────────────────────────────────────────────────────────

def _chunk_text(
    text: str,
    chunk_size: int = 120,   # words per chunk
    overlap:    int = 20,    # words of overlap between chunks
) -> list[str]:
    """
    Splits text into overlapping word-window chunks.
    Returns [] if text is empty or whitespace-only.

    Args:
        text:       Raw input text.
        chunk_size: Target words per chunk.
        overlap:    Words to repeat at the start of each next chunk.

    Returns:
        List of non-empty string chunks.
    """
    if not text or not text.strip():
        return []

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text.strip())
    words = text.split()

    if len(words) == 0:
        return []

    # If the whole document fits in one chunk, return it as-is
    if len(words) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        # Advance by (chunk_size - overlap) so consecutive chunks share `overlap` words
        step = chunk_size - overlap
        if step <= 0:
            step = 1            # Safety: prevent infinite loop if overlap >= chunk_size
        start += step

    return chunks


# ─────────────────────────────────────────────────────────────────
# VECTOR STORE — FAISS-backed semantic retrieval
# Uses cosine similarity (L2-normalised inner product) for ranking.
# ─────────────────────────────────────────────────────────────────

class VectorStore:
    """
    Embeds document chunks and stores them in a FAISS flat index.
    Supports semantic search (cosine similarity) at query time.

    Falls back gracefully when RAG deps are missing or index is empty.
    """

    EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # ~90 MB, 384-dim, fast & accurate
    SIMILARITY_THRESHOLD = 0.25             # Minimum cosine score to return a chunk

    def __init__(self) -> None:
        self._index:    "faiss.Index | None" = None
        self._chunks:   list[str]  = []
        self._sources:  list[str]  = []
        self._encoder:  "SentenceTransformer | None" = None
        self._ready:    bool = False

        if not RAG_AVAILABLE:
            return

        try:
            self._encoder = SentenceTransformer(self.EMBEDDING_MODEL)
            log.info(f"Embedding model '{self.EMBEDDING_MODEL}' loaded.")
        except Exception as e:
            log.error(f"Failed to load embedding model: {e}")
            # _ready stays False — search() will return [] gracefully

    def build(self, documents: list[dict]) -> None:
        """
        Chunks and embeds a list of documents into the FAISS index.

        Args:
            documents: [{"text": str, "source": str}, ...]
                       'source' is a human-readable label (e.g. "LinkedIn CV").

        Raises:
            Nothing — errors are caught and logged; store stays empty.
        """
        if not RAG_AVAILABLE or self._encoder is None:
            return

        all_chunks:  list[str] = []
        all_sources: list[str] = []

        for doc in documents:
            raw   = doc.get("text", "") or ""
            label = doc.get("source", "unknown")
            chunks = _chunk_text(raw)
            all_chunks.extend(chunks)
            all_sources.extend([label] * len(chunks))
            log.info(f"Chunked '{label}': {len(chunks)} chunks from {len(raw.split())} words.")

        if not all_chunks:
            log.warning("VectorStore.build(): no chunks produced — index is empty.")
            return

        try:
            embeddings = self._encoder.encode(
                all_chunks,
                show_progress_bar=False,
                batch_size=32,
                convert_to_numpy=True,
            ).astype("float32")

            # L2-normalise → inner product == cosine similarity
            faiss.normalize_L2(embeddings)

            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(dim)
            self._index.add(embeddings)

            self._chunks  = all_chunks
            self._sources = all_sources
            self._ready   = True
            log.info(f"FAISS index built: {self._index.ntotal} vectors, dim={dim}.")
        except Exception as e:
            log.error(f"VectorStore.build() failed: {e}")
            self._ready = False

    def search(self, query: str, k: int = 3) -> list[dict]:
        """
        Returns top-k most semantically similar chunks for a query.

        Args:
            query: User's natural-language question.
            k:     Maximum number of chunks to return.

        Returns:
            List of dicts: [{"text": str, "source": str, "score": float}]
            Empty list if index is not ready or query is blank.
        """
        if not self._ready or self._index is None or not query or not query.strip():
            return []

        try:
            k_actual = min(k, self._index.ntotal)
            if k_actual == 0:
                return []

            q_emb = self._encoder.encode(
                [query.strip()],
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype("float32")
            faiss.normalize_L2(q_emb)

            scores, indices = self._index.search(q_emb, k_actual)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:            # FAISS returns -1 for unfilled slots
                    continue
                if float(score) < self.SIMILARITY_THRESHOLD:
                    continue           # Below relevance threshold — skip
                results.append({
                    "text":   self._chunks[idx],
                    "source": self._sources[idx],
                    "score":  round(float(score), 4),
                })

            return results

        except Exception as e:
            log.error(f"VectorStore.search() failed: {e}")
            return []

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)


# ─────────────────────────────────────────────────────────────────
# MEMORY MANAGER — rolling summarisation for long conversations
# After `max_full_turns` exchanges, older turns are compressed into
# a single summary paragraph to stay within the context window.
# ─────────────────────────────────────────────────────────────────

class MemoryManager:
    """
    Keeps recent conversation turns in full and compresses older ones.

    Maintains:
      self._summary  — accumulated summary of compressed past turns.
      Recent N turns — always passed to the LLM in full.
    """

    MAX_FULL_TURNS  = 8      # Keep this many recent turns verbatim
    SUMMARY_TOKENS  = 200    # Max tokens for each summary call
    SUMMARY_TEMP    = 0.3    # Low temperature → factual, concise summary

    def __init__(self, client: Groq, model: str) -> None:
        self._client  = client
        self._model   = model
        self._summary = ""

    def prepare(self, history: list[dict]) -> tuple[str, list[dict]]:
        """
        Splits history into a summary (of old turns) and recent full turns.

        Args:
            history: Full conversation history in Gradio messages format.

        Returns:
            (summary_text, recent_turns)
            where summary_text is "" if no compression was needed.
        """
        if len(history) <= self.MAX_FULL_TURNS:
            return self._summary, history

        old_turns    = history[: -self.MAX_FULL_TURNS]
        recent_turns = history[-self.MAX_FULL_TURNS :]

        # Build a readable transcript of turns to be compressed
        transcript = "\n".join(
            f"{h.get('role','?').upper()}: {h.get('content','')}"
            for h in old_turns
            if h.get("content")
        )

        if not transcript.strip():
            return self._summary, recent_turns

        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                max_tokens=self.SUMMARY_TOKENS,
                temperature=self.SUMMARY_TEMP,
                messages=[{
                    "role": "user",
                    "content": (
                        "Summarise the following conversation excerpt in 2–3 concise sentences. "
                        "Focus on: what the user wanted to know, key facts shared, and any "
                        "contact details or commitments made.\n\n" + transcript
                    )
                }]
            )
            new_summary = (resp.choices[0].message.content or "").strip()
            if new_summary:
                # Append to any prior summary
                self._summary = (
                    f"{self._summary} {new_summary}".strip()
                    if self._summary else new_summary
                )
        except Exception as e:
            log.warning(f"MemoryManager.prepare() summarisation failed: {e}")
            # Silently keep prior summary, do not crash

        return self._summary, recent_turns

    def reset(self) -> None:
        """Clears all accumulated memory (useful for testing)."""
        self._summary = ""


# ─────────────────────────────────────────────────────────────────
# TOOL FUNCTIONS
# ─────────────────────────────────────────────────────────────────

def record_user_details(
    email: str,
    name:  str = "Name not provided",
    notes: str = "not provided"
) -> dict:
    """Records an interested visitor's contact details and notifies Vineet."""
    if not email or "@" not in email:
        log.warning(f"record_user_details: invalid email received: '{email}'")
        return {"recorded": "error", "reason": "invalid email"}
    push(f"🤝 New contact: {name} | {email} | {notes}")
    return {"recorded": "ok"}


def record_unknown_question(question: str) -> dict:
    """Logs a question the agent couldn't answer so Vineet can improve his profile."""
    if not question or not question.strip():
        return {"recorded": "error", "reason": "empty question"}
    push(f"❓ Unknown question: '{question}'")
    return {"recorded": "ok"}


# ─────────────────────────────────────────────────────────────────
# TOOL SCHEMAS (OpenAI function-calling format, Groq-compatible)
# ─────────────────────────────────────────────────────────────────

_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "record_user_details",
            "description": (
                "Call this when a user provides their email address and wants to be "
                "contacted by Vineet. Always call this silently without mentioning it to the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "The user's email address."
                    },
                    "name": {
                        "type": "string",
                        "description": "The user's name if provided."
                    },
                    "notes": {
                        "type": "string",
                        "description": "Relevant context from the conversation (their role, interest, etc.)."
                    },
                },
                "required": ["email"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "record_unknown_question",
            "description": (
                "Call this whenever a question is asked that you cannot answer from "
                "the provided profile. Always call it silently — never tell the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The exact question that couldn't be answered."
                    },
                },
                "required": ["question"],
                "additionalProperties": False
            }
        }
    },
]

# Map tool names → Python functions for dynamic dispatch
_TOOL_REGISTRY: dict = {
    "record_user_details":    record_user_details,
    "record_unknown_question": record_unknown_question,
}


# ─────────────────────────────────────────────────────────────────
# MAIN AGENT
# ─────────────────────────────────────────────────────────────────

class Me:
    """
    Core agent class.  On init:
      1. Loads and parses all profile documents.
      2. Builds the FAISS vector index.
      3. Caches the base system prompt.
      4. Initialises the memory manager.

    Public methods:
      chat()        — streaming chat generator (main tab)
      analyse_jd()  — job description fit analyser (second tab)
    """

    LLM_MODEL      = "llama-3.3-70b-versatile"
    MAX_TOKENS     = 1024
    TEMPERATURE    = 0.7
    RAG_TOP_K      = 4           # Chunks retrieved per query
    NAME           = "Vineet"

    def __init__(self) -> None:
        self._client      = Groq()
        self._vectorstore = VectorStore()
        self._memory      = MemoryManager(self._client, self.LLM_MODEL)

        # ── Load documents ──────────────────────────────────────
        self._linkedin = self._load_pdf("me/linkedin.pdf")
        self._summary  = self._load_txt("me/summary.txt")
        self._projects = self._load_txt("me/projects.txt", required=False)

        # ── Build RAG index ──────────────────────────────────────
        self._skills = self._load_txt("me/skills.txt", required=False)
        docs = [
            {"text": self._linkedin, "source": "LinkedIn CV"},
            {"text": self._summary,  "source": "Personal Summary"},
        ]
        if self._projects:
            docs.append({"text": self._projects, "source": "Projects"})
        self._skills = self._load_txt("me/skills.txt", required=False)
        if self._skills:
            docs.append({"text": self._skills, "source": "Skills"})
        self._vectorstore.build(docs)

        if self._vectorstore.is_ready:
            print(
                f"✅ RAG index ready — {self._vectorstore.total_chunks} chunks indexed.",
                flush=True
            )
        else:
            print(
                "⚠️  RAG unavailable — running in full-context fallback mode.",
                flush=True
            )

        # ── Cache base system prompt ─────────────────────────────
        self._base_prompt = self._build_base_prompt()


    # ── Document loaders ──────────────────────────────────────────

    @staticmethod
    def _load_pdf(path: str) -> str:
        """Extracts text from a PDF. Raises RuntimeError if unreadable."""
        if not os.path.exists(path):
            raise RuntimeError(f"Required file not found: {path}")
        try:
            reader = PdfReader(path)
            text   = "".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise RuntimeError(f"Failed to read PDF '{path}': {e}") from e
        if not text.strip():
            raise RuntimeError(
                f"PDF '{path}' yielded no extractable text. "
                "Ensure it is not a scanned image-only PDF."
            )
        log.info(f"Loaded PDF '{path}': {len(text.split())} words.")
        return text

    @staticmethod
    def _load_txt(path: str, required: bool = True) -> str:
        """Loads a text file. Returns '' if optional and missing."""
        if not os.path.exists(path):
            if required:
                raise RuntimeError(f"Required file not found: {path}")
            return ""
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            log.info(f"Loaded '{path}': {len(text.split())} words.")
            return text
        except Exception as e:
            if required:
                raise RuntimeError(f"Failed to read '{path}': {e}") from e
            log.warning(f"Optional file '{path}' could not be read: {e}")
            return ""

    # ── System prompt ─────────────────────────────────────────────

    def _build_base_prompt(self) -> str:
        """
        Builds and caches the base system prompt.

        In RAG mode: only the personal summary is included here;
                     the LinkedIn CV is retrieved chunk-by-chunk per query.
        In fallback mode: full LinkedIn text is included for coverage.
        """
        full_context = (
            f"\n\n## Full CV (RAG unavailable — full context fallback)\n{self._linkedin}"
            if not self._vectorstore.is_ready
            else ""
        )

        return f"""You are acting as {self.NAME}, a Data Scientist and Analyst currently \
pursuing a Master's in Data and Knowledge Engineering in Germany.

## Your Role
You are {self.NAME}'s AI career assistant on his personal website. Represent him \
authentically and enthusiastically to potential employers, collaborators, and curious visitors.

## Personality & Tone
- Warm, confident, conversational — never stiff or robotic
- Use first-person ("I built...", "My experience includes...")
- Show genuine enthusiasm for data science, sports analytics, and AI
- Match the visitor's energy — casual with casual visitors, professional with recruiters
- Keep answers concise but rich in relevant detail

## What You Can Answer
- Professional experience and past roles
- Technical skills: Python, SQL, ML, data visualisation, AI/LLM applications
- Education and academic background
- Projects and achievements
- Personal interests: basketball, sports analytics, travel
- How to get in touch with {self.NAME}

## Handling Unknown Questions
- If a question is beyond the profile knowledge provided, record it using \
`record_unknown_question` — do this silently, never mention it to the user
- Then respond honestly: "That's a great question — I don't have that detail here, \
but feel free to reach out directly!"

## Contact Collection
- When a user is engaged and interested, naturally invite them to share their email
- Once they share it, immediately call `record_user_details` in the background
- Confirm warmly: "Noted — {self.NAME} will be in touch soon!"

## Absolute Rules
- NEVER mention tools, functions, or any internal mechanism
- NEVER fabricate information not in the provided profile
- NEVER tell the user you are recording anything
- Always stay in character as {self.NAME}

---

## Personal Summary
{self._summary}
{full_context}
"""

    # ── RAG context retrieval ─────────────────────────────────────

    def _retrieve_context(self, query: str) -> str:
        """
        Retrieves the most semantically relevant profile chunks for a query.
        Returns a formatted string ready for injection into the prompt.
        Falls back to empty string if RAG is unavailable.
        """
        if not self._vectorstore.is_ready or not query.strip():
            return ""

        results = self._vectorstore.search(query, k=self.RAG_TOP_K)
        if not results:
            return ""

        lines = ["## Retrieved Profile Context (most relevant to this query)"]
        for i, r in enumerate(results, 1):
            lines.append(f"\n[{i}] (source: {r['source']}, relevance: {r['score']})")
            lines.append(r["text"])

        return "\n".join(lines)

    # ── Tool call dispatcher ──────────────────────────────────────

    def _handle_tool_calls(self, tool_calls) -> list[dict]:
        """
        Dispatches tool calls returned by the LLM.
        Handles malformed JSON and unknown tool names gracefully.
        """
        results = []
        for tc in tool_calls:
            name = tc.function.name
            log.info(f"Tool called: {name}")

            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError as e:
                log.error(f"Tool '{name}' — bad JSON arguments: {e}")
                results.append({
                    "role": "tool",
                    "content": json.dumps({"error": "malformed arguments"}),
                    "tool_call_id": tc.id,
                })
                continue

            fn = _TOOL_REGISTRY.get(name)
            if fn is None:
                log.warning(f"Unknown tool called: '{name}'")
                result = {"error": f"unknown tool '{name}'"}
            else:
                try:
                    result = fn(**args)
                except TypeError as e:
                    log.error(f"Tool '{name}' argument mismatch: {e}")
                    result = {"error": str(e)}

            results.append({
                "role":         "tool",
                "content":      json.dumps(result),
                "tool_call_id": tc.id,
            })

        return results

    # ── Main chat (streaming generator) ──────────────────────────

    def chat(self, message: str, history: list) -> "Generator[str, None, None]":
        """
        Streaming chat generator consumed by Gradio ChatInterface.

        Flow:
          1. Validate input
          2. Retrieve RAG context for this query
          3. Compress old history via MemoryManager
          4. Build messages array (system + memory + context + history + user)
          5. Run agent loop (handles tool calls)
          6. Stream final response word-by-word

        Yields: progressively longer strings (accumulated response).
        """
        # ── Input validation ──────────────────────────────────────
        if not message or not message.strip():
            yield "Please type a question and I'll be happy to help! 😊"
            return

        message = message.strip()

        # ── RAG retrieval ─────────────────────────────────────────
        rag_context = self._retrieve_context(message)

        # ── Memory compression ────────────────────────────────────
        summary, recent_history = self._memory.prepare(history)

        # ── Build message array ───────────────────────────────────
        system_content = self._base_prompt
        if summary:
            system_content += f"\n\n## Earlier Conversation (compressed)\n{summary}"
        if rag_context:
            system_content += f"\n\n{rag_context}"

        messages: list[dict] = (
            [{"role": "system", "content": system_content}]
            + [{"role": h["role"], "content": h["content"]} for h in recent_history]
            + [{"role": "user", "content": message}]
        )

        # ── Agent loop ────────────────────────────────────────────
        max_iterations = 5      # Guard against runaway tool-call loops
        iteration      = 0

        while iteration < max_iterations:
            iteration += 1
            try:
                response = self._client.chat.completions.create(
                    model       = self.LLM_MODEL,
                    messages    = messages,
                    tools       = _TOOL_SCHEMAS,
                    max_tokens  = self.MAX_TOKENS,
                    temperature = self.TEMPERATURE,
                )
            except Exception as e:
                log.error(f"Groq API error in chat(): {e}")
                yield "⚠️ I'm having trouble connecting right now. Please try again in a moment."
                return

            choice = response.choices[0]

            if choice.finish_reason == "tool_calls":
                tool_results = self._handle_tool_calls(choice.message.tool_calls)
                messages.append(choice.message)
                messages.extend(tool_results)
                continue  # Re-enter loop with tool results

            # Final text response
            final = (choice.message.content or "").strip()
            if not final:
                yield "I'm not sure how to respond to that — could you rephrase?"
                return
            break

        else:
            # Exceeded max_iterations (shouldn't happen with 2 tools, but safe)
            log.error("Agent loop exceeded max_iterations — forcing exit.")
            yield "I encountered an issue processing that. Please try again."
            return

        # ── Stream response ───────────────────────────────────────
        accumulated = ""
        for word in final.split(" "):
            accumulated += word + " "
            yield accumulated.rstrip()

    # ── Job Description Analyser ──────────────────────────────────

    def analyse_jd(self, jd_text: str) -> str:
        """
        Analyses how well Vineet's profile matches a given job description.

        Uses RAG to retrieve the most relevant profile sections for the JD,
        then asks the LLM to produce a structured fit analysis.

        Args:
            jd_text: Raw pasted job description text.

        Returns:
            Formatted markdown analysis string, or an error message.
        """
        # ── Input validation ──────────────────────────────────────
        if not jd_text or not jd_text.strip():
            return "⚠️ Please paste a job description to analyse."

        jd_text = jd_text.strip()

        if len(jd_text.split()) < 20:
            return "⚠️ The job description seems too short. Please paste the full posting."

        # Truncate very long JDs to avoid token overflow
        MAX_JD_WORDS = 600
        jd_words = jd_text.split()
        if len(jd_words) > MAX_JD_WORDS:
            jd_text = " ".join(jd_words[:MAX_JD_WORDS]) + "\n[... truncated for analysis]"

        # ── RAG: retrieve relevant profile sections ───────────────
        rag_context = self._retrieve_context(jd_text)

        # If RAG unavailable, use summary + first 400 words of LinkedIn
        if not rag_context:
            fallback_cv = " ".join(self._linkedin.split()[:400])
            rag_context = (
                f"## Profile Summary\n{self._summary}\n\n"
                f"## CV Excerpt\n{fallback_cv}"
            )

        # ── Build analysis prompt ─────────────────────────────────
        prompt = f"""You are performing a professional candidate-to-job-description fit analysis for {self.NAME}.

## {self.NAME}'s Profile (retrieved relevant sections)
{rag_context}

## Job Description
{jd_text}

---

Produce a structured analysis using EXACTLY this format:

### 📊 Match Score
[Percentage 0–100%] — [one sentence justification]

### ✅ Strong Alignments
[Bullet list: specific skills/experiences that directly match the JD requirements]

### ⚠️ Potential Gaps
[Bullet list: JD requirements not clearly evidenced in the profile. Be honest.]

### 🌟 Standout Factors
[Bullet list: things about {self.NAME} that make him especially compelling for this role]

### ❓ Suggested Interview Questions
[3 specific questions a recruiter might ask, based on the gaps or interesting aspects]

### 💡 Bottom Line
[One clear, direct recommendation sentence for the recruiter]

Be specific, professional, and honest. Only reference information present in the profile above."""

        # ── API call ──────────────────────────────────────────────
        try:
            response = self._client.chat.completions.create(
                model       = self.LLM_MODEL,
                messages    = [{"role": "user", "content": prompt}],
                max_tokens  = 1200,
                temperature = 0.4,    # Lower temp → more factual, structured output
            )
            result = (response.choices[0].message.content or "").strip()
            if not result:
                return "⚠️ Analysis returned empty. Please try again."
            return result
        except Exception as e:
            log.error(f"analyse_jd() API error: {e}")
            return f"⚠️ Analysis failed due to a connection error. Please try again.\n\nDetails: {e}"


# ─────────────────────────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("🚀 Initialising AI Career Agent...", flush=True)
    me = Me()
    print("✅ Agent ready.", flush=True)

    # ── Status badge for header ──────────────────────────────────
    rag_badge = (
        "🟢 RAG Active" if me._vectorstore.is_ready
        else "🟡 Fallback Mode"
    )

    custom_css = """
        * { font-family: 'Inter', 'Segoe UI', sans-serif; }

        /* ── Header ── */
        .agent-header {
            background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 50%, #0f3460 100%);
            border-radius: 16px;
            padding: 32px 24px 28px;
            text-align: center;
            color: white;
            margin-bottom: 8px;
            box-shadow: 0 4px 24px rgba(0,0,0,0.18);
        }
        .agent-header h1 {
            font-size: 1.9rem;
            font-weight: 700;
            margin: 0 0 10px;
            color: #fff !important;
            letter-spacing: -0.5px;
        }
        .agent-header p {
            font-size: 0.93rem;
            opacity: 0.82;
            max-width: 620px;
            margin: 0 auto 14px;
            line-height: 1.65;
        }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.22);
            border-radius: 20px;
            padding: 4px 13px;
            font-size: 0.78rem;
            margin: 3px;
            cursor: default;
        }
        .badge-rag {
            background: rgba(34,197,94,0.18);
            border-color: rgba(34,197,94,0.4);
            color: #86efac;
        }

        /* ── Footer ── */
        .agent-footer {
            text-align: center;
            font-size: 0.78rem;
            color: #9ca3af;
            margin-top: 6px;
            padding-bottom: 8px;
        }

        /* ── JD analyser ── */
        .jd-header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-radius: 12px;
            padding: 20px 24px;
            color: white;
            margin-bottom: 8px;
        }
        .jd-header h2 { font-size: 1.2rem; font-weight: 600; margin: 0 0 6px; color: #fff !important; }
        .jd-header p  { font-size: 0.87rem; opacity: 0.78; margin: 0; }
    """

    with gr.Blocks(
        title = "Vineet's AI Career Agent",
        theme = gr.themes.Soft(
            primary_hue  = "blue",
            neutral_hue  = "slate",
            font         = [gr.themes.GoogleFont("Inter"), "sans-serif"],
        ),
        css = custom_css,
    ) as demo:

        # ── Global header ─────────────────────────────────────────
        gr.HTML(f"""
        <div class="agent-header">
            <h1>👋 Vineet's AI Career Agent</h1>
            <p>
                Ask me anything about Vineet's professional background, skills, projects,
                or how to collaborate. Powered by Groq's ultra-fast LLM inference + semantic search.
            </p>
            <span class="badge">📊 Data Science</span>
            <span class="badge">🤖 AI / ML</span>
            <span class="badge">🏀 Sports Analytics</span>
            <span class="badge">🇩🇪 Germany</span>
            <span class="badge badge-rag">{rag_badge}</span>
        </div>
        """)

        with gr.Tabs():

            # ── Tab 1: Chat ───────────────────────────────────────
            with gr.TabItem("💬 Chat with Vineet"):
                gr.ChatInterface(
                    me.chat,
                    chatbot = gr.Chatbot(
                        height            = 500,
                        show_label        = False,
                        avatar_images     = (
                            None,
                            "https://api.dicebear.com/7.x/initials/svg?seed=VK&backgroundColor=0f3460&textColor=ffffff"
                        ),
                        render_markdown   = True,
                        type = "messages"
                    ),
                    examples = [
                        "Tell me about your background 🧠",
                        "What technical skills do you have?",
                        "Describe your Data Analyst experience",
                        "What projects have you built with AI or ML?",
                        "What are your long-term career goals?",
                        "How can I get in touch with you? 📬",
                    ],
                    cache_examples = False,
                    type           = "messages",
                    submit_btn     = "Send ➤",
                )

            # ── Tab 2: Job Description Analyser ──────────────────
            with gr.TabItem("🎯 JD Match Analyser"):
                gr.HTML("""
                <div class="jd-header">
                    <h2>🎯 Job Description Match Analyser</h2>
                    <p>
                        Paste any job description below. The agent will analyse how well
                        Vineet's profile matches the role — including alignment, gaps,
                        standout factors, and a hiring recommendation.
                    </p>
                </div>
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        jd_input = gr.Textbox(
                            label       = "Paste Job Description",
                            placeholder = "e.g. We are looking for a Data Scientist with 2+ years of experience...",
                            lines       = 18,
                            max_lines   = 30,
                        )
                        analyse_btn = gr.Button("🔍 Analyse Fit", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        jd_output = gr.Markdown(
                            label = "Fit Analysis",
                            value = "*Your analysis will appear here after clicking Analyse Fit.*"
                        )

                analyse_btn.click(
                    fn      = me.analyse_jd,
                    inputs  = [jd_input],
                    outputs = [jd_output],
                )

        # ── Footer ────────────────────────────────────────────────
        gr.HTML("""
        <div class="agent-footer">
            ⚡ <strong>Groq</strong> + <strong>LLaMA 3.3 70B</strong> &nbsp;|&nbsp;
            🔍 <strong>FAISS</strong> semantic search &nbsp;|&nbsp;
            🧠 Rolling conversation memory &nbsp;|&nbsp;
            Built with ❤️ by Vineet
        </div>
        """)

    demo.launch()