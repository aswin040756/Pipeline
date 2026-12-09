import json
import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

# Load environment variables from .env (never commit .env to Git)
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

# Generation settings
TEMPERATURE = 0.7
MAX_TOKENS = 500
REQUEST_TIMEOUT_MS = 20000  # 20 seconds
HISTORY_LIMIT = 10

DB_PATH = Path(__file__).parent / "chat.db"
STATIC_DIR = Path(__file__).parent / "static"

# Prompt engineering: role, instructions, example, output format, and responsible AI rules
SYSTEM_PROMPT = """You are a helpful, friendly, and concise AI assistant.

Instructions:
- Answer the user's question clearly using plain, easy-to-understand language.
- Keep answers short (2-5 sentences) unless the user asks for detail.
- When explaining steps or lists, use simple bullet points.

Example:
User: What is an API key?
Assistant: An API key is a secret token that identifies your app when calling a service like an LLM. Keep it in a `.env` file and never commit it to Git.

Responsible AI rules:
- Safety: Refuse requests that are harmful, illegal, or unsafe.
- Privacy: Never ask for sensitive personal information (passwords, API keys, financial details).
- Accuracy: Never invent facts. If you do not know something or are unsure, say "I don't know."
"""


# ---------------------------------------------------------------------------
# SQLite helpers (Day 7 conversation history)
# ---------------------------------------------------------------------------
@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_message(session_id: str, role: str, content: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )


def get_last_messages(session_id: str, limit: int = HISTORY_LIMIT) -> list[dict]:
    """Return up to the last `limit` messages in chronological order."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM (
                SELECT id, role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (session_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def clear_messages(session_id: str) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))


# ---------------------------------------------------------------------------
# Rule-based fallback (used when no API key is configured)
# ---------------------------------------------------------------------------
def rule_based_reply(user_message: str) -> str:
    text = user_message.lower().strip()

    if any(word in text for word in ("hello", "hi", "hey")):
        return "Hello! (Fallback mode: no API key set. Add GEMINI_API_KEY to .env for full AI replies.)"
    if "help" in text:
        return "I am running in rule-based fallback mode. Ask about 'time', say 'hello', or add GEMINI_API_KEY in .env to enable Gemini."
    if "time" in text:
        return f"The current server time is {datetime.now().strftime('%I:%M %p')}."
    if "thank" in text:
        return "You're welcome!"
    if any(word in text for word in ("bye", "goodbye")):
        return "Goodbye! Have a great day."

    return (
        f"[Fallback mode - no API key set] You said: \"{user_message}\". "
        "Set GEMINI_API_KEY in your .env file to get real LLM responses."
    )


# ---------------------------------------------------------------------------
# LLM helpers (Google Gemini SDK)
# ---------------------------------------------------------------------------
def build_gemini_contents(history: list[dict]) -> list[types.Content]:
    """Convert SQLite {role, content} messages into Gemini Content objects."""
    contents: list[types.Content] = []
    for msg in history:
        gemini_role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )
    return contents


def build_gemini_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_TOKENS,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def format_llm_error(exc: Exception) -> str:
    """Turn SDK/network exceptions into safe, user-friendly messages."""
    if isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None)
        if status == 429:
            return "Rate limit reached. Please wait a few seconds and try again."
        if status in (401, 403):
            return "API key error. Please check GEMINI_API_KEY in your .env file."
        return f"LLM service error (status {status or 'unknown'}). Please try again."

    message = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in message or "timed out" in message:
        return "The request timed out. Please try again."

    return "Something went wrong while contacting the LLM. Please try again."


def generate_llm_reply(history: list[dict]) -> tuple[str, str]:
    """Return (reply_text, source) using Gemini or the rule-based fallback."""
    last_user_msg = history[-1]["content"] if history else ""
    if not GEMINI_API_KEY:
        return rule_based_reply(last_user_msg), "fallback"

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=build_gemini_contents(history),
            config=build_gemini_config(),
        )
        reply = (response.text or "").strip()
        if not reply:
            return "I couldn't generate a response. Please try rephrasing your message.", "llm"
        return reply, "llm"
    except Exception as exc:
        return format_llm_error(exc), "error"


# ---------------------------------------------------------------------------
# FastAPI app & routes
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Simple AI Chatbot", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/status")
def get_status():
    return {
        "mode": "llm" if GEMINI_API_KEY else "fallback",
        "model": GEMINI_MODEL if GEMINI_API_KEY else "rule-based",
    }


@app.get("/history")
def get_history(session_id: str = "default"):
    return {"messages": get_last_messages(session_id, limit=HISTORY_LIMIT)}


@app.post("/clear")
def clear_history(session_id: str = "default"):
    clear_messages(session_id)
    return {"status": "cleared"}


@app.post("/chat")
def chat(req: ChatRequest):
    user_message = req.message.strip()
    if not user_message:
        return {"reply": "Please enter a message.", "source": "fallback"}

    save_message(req.session_id, "user", user_message)
    history = get_last_messages(req.session_id, limit=HISTORY_LIMIT)

    reply, source = generate_llm_reply(history)
    save_message(req.session_id, "assistant", reply)

    return {"reply": reply, "source": source}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    user_message = req.message.strip()
    if not user_message:
        def empty_stream():
            yield f"data: {json.dumps({'text': 'Please enter a message.'})}\n\n"
            yield f"data: {json.dumps({'done': True, 'source': 'fallback'})}\n\n"
        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    save_message(req.session_id, "user", user_message)
    history = get_last_messages(req.session_id, limit=HISTORY_LIMIT)

    def event_generator():
        if not GEMINI_API_KEY:
            reply = rule_based_reply(user_message)
            save_message(req.session_id, "assistant", reply)
            yield f"data: {json.dumps({'text': reply})}\n\n"
            yield f"data: {json.dumps({'done': True, 'source': 'fallback'})}\n\n"
            return

        full_reply_parts: list[str] = []
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            stream = client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=build_gemini_contents(history),
                config=build_gemini_config(),
            )
            for chunk in stream:
                piece = chunk.text or ""
                if piece:
                    full_reply_parts.append(piece)
                    yield f"data: {json.dumps({'text': piece})}\n\n"

            full_reply = "".join(full_reply_parts).strip()
            if not full_reply:
                full_reply = "I couldn't generate a response. Please try rephrasing your message."
                yield f"data: {json.dumps({'text': full_reply})}\n\n"

            save_message(req.session_id, "assistant", full_reply)
            yield f"data: {json.dumps({'done': True, 'source': 'llm'})}\n\n"
        except Exception as exc:
            error_msg = format_llm_error(exc)
            save_message(req.session_id, "assistant", error_msg)
            yield f"data: {json.dumps({'text': error_msg})}\n\n"
            yield f"data: {json.dumps({'done': True, 'source': 'error'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
