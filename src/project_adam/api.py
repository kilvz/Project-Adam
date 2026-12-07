import json
import time
import logging
import asyncio
import queue
import uuid
import threading
from typing import List
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

from . import get_cached_agent

logger = logging.getLogger(__name__)

app = FastAPI(title="Project Adam API", version="1.0.0")

# Browser clients (the human-evaluation page) call this API cross-origin.
# Restrict allow_origins before exposing it publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "adam-cognet"

# The agent keeps per-user state on one object, so requests must not interleave.
_CHAT_LOCK = threading.Lock()


def _locked_chat(agent, *args, **kwargs):
    with _CHAT_LOCK:
        return agent.chat(*args, **kwargs)

# ── Mount MCP SSE transport for persistent MCP access ───────────────
from .mcp_server import mcp as _mcp_server  # noqa: E402
_mcp_sse_app = _mcp_server.sse_app()
app.mount("/mcp", _mcp_sse_app)
logger.info("MCP SSE transport mounted at /mcp (endpoints: /mcp/sse, /mcp/messages/)")


def get_agent():
    return get_cached_agent()


def _error_stream(message: str):
    """Return a streaming response with a single error message."""
    async def event_stream():
        yield f"data: {json.dumps({'token': message})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _completions_error_stream(req, message: str):
    """Return an OpenAI-compatible SSE stream with a single error message."""
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    async def event_stream():
        yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
        yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': message}, 'finish_reason': None}]})}\n\n"
        yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(event_stream(), media_type="text/event-stream")


class ChatRequest(BaseModel):
    message: str
    user_id: str = ""
    # Optional raw senses, base64-encoded. Image = any format Pillow reads;
    # audio = PCM WAV bytes. They are encoded by VisionEncoder/AudioEncoder and
    # added to working memory next to the text turn.
    image_base64: str = ""
    audio_base64: str = ""

class ChatResponse(BaseModel):
    reply: str
    user_id: str = ""


class ResearchRequest(BaseModel):
    query: str
    user_id: str = ""


class ResearchResponse(BaseModel):
    packet: dict | None = None


# ── OpenAI-compatible endpoints ─────────────────────────────────────

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Message]
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int = 128

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        agent = get_agent()
        if agent._model_status == "loading":
            return ChatResponse(reply="My model is currently loading. Please wait a moment and try again.")
        if agent._model_status == "error":
            return ChatResponse(reply=f"My model encountered an error: {agent._model_error}")
        import base64
        senses = {}
        if req.image_base64:
            senses["image"] = base64.b64decode(req.image_base64)
        if req.audio_base64:
            senses["audio"] = base64.b64decode(req.audio_base64)
        if req.user_id:
            senses["user_id"] = req.user_id
        reply = _locked_chat(agent, req.message, **senses)
        user = agent._current_user if hasattr(agent, "_current_user") else None
        return ChatResponse(reply=reply, user_id=user or req.user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest):
    agent = get_agent()
    packet = agent.plugins.research(req.query)
    return ResearchResponse(packet=packet)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    agent = get_agent()
    if agent._model_status == "loading":
        return _error_stream("My model is currently loading. Please wait a moment and try again.")
    if agent._model_status == "error":
        return _error_stream(f"My model encountered an error: {agent._model_error}")
    q = queue.Queue()

    def token_callback(tok):
        q.put(tok)

    def generate():
        try:
            _locked_chat(agent, req.message, token_callback=token_callback)
            q.put(None)
        except Exception as e:
            q.put(e)

    import threading
    thread = threading.Thread(target=generate, daemon=True)
    thread.start()

    async def event_stream():
        while True:
            try:
                tok = await asyncio.get_event_loop().run_in_executor(None, q.get)
            except Exception:
                break
            if tok is None:
                break
            if isinstance(tok, Exception):
                yield f"data: {json.dumps({'error': str(tok)})}\n\n"
                break
            yield f"data: {json.dumps({'token': tok})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── OpenAI-compatible endpoints ─────────────────────────────────────

@app.get("/v1/models")
def list_models():
    agent = get_agent()
    return {
        "object": "list",
        "data": [
            {
                "id": agent.model_name or MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "project_adam",
                "status": agent._model_status,
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    agent = get_agent()
    user_text = req.messages[-1].content if req.messages else ""

    if agent._model_status == "loading":
        msg = "My model is currently loading. Please wait a moment and try again."
        if req.stream:
            return _completions_error_stream(req, msg)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=req.model,
            choices=[{"index": 0, "message": {"role": "assistant", "content": msg}, "finish_reason": "stop"}],
        )
    if agent._model_status == "error":
        msg = f"My model encountered an error: {agent._model_error}"
        if req.stream:
            return _completions_error_stream(req, msg)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=req.model,
            choices=[{"index": 0, "message": {"role": "assistant", "content": msg}, "finish_reason": "stop"}],
        )

    if req.stream:
        return _chat_completions_stream(agent, user_text, req)

    reply = _locked_chat(agent, user_text)
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=req.model,
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": "stop",
        }],
    )


def _chat_completions_stream(agent, user_text, req):
    q = queue.Queue()

    def token_callback(tok):
        q.put(tok)

    def generate():
        try:
            _locked_chat(agent, user_text, token_callback=token_callback)
            q.put(None)
        except Exception as e:
            q.put(e)

    import threading
    thread = threading.Thread(target=generate, daemon=True)
    thread.start()

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    async def event_stream():
        yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
        while True:
            try:
                tok = await asyncio.get_event_loop().run_in_executor(None, q.get)
            except Exception:
                break
            if tok is None:
                yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                yield "data: [DONE]\n\n"
                break
            if isinstance(tok, Exception):
                yield f"data: {json.dumps({'error': {'message': str(tok)}})}\n\n"
                break
            yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': tok}, 'finish_reason': None}]})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Model Management Endpoints ──────────────────────────────────────────


class LoadModelRequest(BaseModel):
    model_id: str


@app.post("/v1/models/load")
def load_model(req: LoadModelRequest):
    """Switch the backend LLM to a different model.

    Accepts HuggingFace model IDs or local paths.
    While loading, chat endpoints return a friendly "model loading" message.
    """
    agent = get_agent()
    result = agent.load_model(req.model_id)
    return result


@app.get("/v1/models/status")
def model_status():
    """Get the current backend model's state.

    Returns model_name, status ("ready"/"loading"/"unloaded"/"error"),
    and optional error message.
    """
    agent = get_agent()
    return {
        "model_name": agent.model_name or "(none)",
        "status": agent._model_status,
        "error": agent._model_error,
    }


@app.get("/users")
def list_users():
    agent = get_agent()
    profiles = agent.user_profiles.profiles
    return [
        {
            "name": p["name"],
            "interaction_count": p.get("interaction_count", 0),
            "avg_sentiment": p.get("avg_sentiment", 0.0),
            "topics": list(p.get("topics", {}).keys()),
        }
        for p in profiles.values()
    ]


@app.get("/users/{name}")
def get_user(name: str):
    agent = get_agent()
    profile = agent.user_profiles.profiles.get(name.strip().capitalize())
    if not profile:
        raise HTTPException(status_code=404, detail="User not found")
    return profile


@app.get("/memory/episodic")
def search_episodic(
    query: str = Query(..., description="Search query"),
    k: int = Query(5, ge=1, le=20),
):
    agent = get_agent()
    results = agent.episodic_memory.search(query, k=k)
    return [
        {"text": text, "similarity": round(sim, 4), "reward": reward}
        for text, sim, reward in results
    ]


@app.get("/memory/semantic")
def search_semantic(
    query: str = Query(..., description="Search query"),
    k: int = Query(3, ge=1, le=20),
):
    agent = get_agent()
    results = agent.semantic_memory.retrieve(query, k=k)
    return [
        {"category": cat, "facts": facts, "similarity": round(sim, 4)}
        for cat, facts, sim in results
    ]


# ── Persona Management Endpoints ──────────────────────────────────────


@app.get("/v1/personas")
async def list_personas():
    """List available personas."""
    agent = get_agent()
    return {"personas": agent.persona_manager.list_personas()}


@app.get("/v1/personas/{name}")
async def get_persona(name: str):
    """Get persona info without switching."""
    agent = get_agent()
    return agent.persona_manager.get_persona_info(name)


@app.post("/v1/personas/{name}/switch")
async def switch_persona(name: str):
    """Switch to a different persona."""
    agent = get_agent()
    return agent.switch_persona(name)


@app.post("/v1/personas/{name}/generate")
async def generate_persona(name: str, description: str = ""):
    """Generate a new persona via teacher API."""
    agent = get_agent()
    try:
        path = agent.persona_manager.generate_persona(name, description, agent)
        info = agent.persona_manager.get_persona_info(name)
        return {"status": "created", "path": str(path), "info": info}
    except Exception as e:
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)
