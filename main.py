import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager

from models import ChatRequest, ChatResponse
from database import (
    connect_db,
    close_db,
    get_session,
    create_session,
    append_messages,
    get_messages,
    delete_session,
)
from gemini_service import get_gemini_response


@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_db()
    yield
    await close_db()


app = FastAPI(
    title="AgriAdvisor - Farmer Advisory Chatbot",
    description="AI-powered agricultural guidance for smallholder farmers in Nigeria",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
async def serve_frontend():
    return FileResponse("frontend/index.html")


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "AgriAdvisor Chatbot"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    # Generate a new session_id if not provided
    session_id = request.session_id or str(uuid.uuid4())

    # Ensure session exists in MongoDB
    session_doc = await get_session(session_id)
    if not session_doc:
        await create_session(session_id)

    # Fetch existing conversation history
    history = await get_messages(session_id)

    # Get Gemini response (history excludes the current message — it's passed separately)
    reply = await get_gemini_response(request.message, history)

    # Persist both messages to MongoDB
    await append_messages(session_id, request.message, reply)

    # Get updated history length
    updated_history = await get_messages(session_id)

    return ChatResponse(
        session_id=session_id,
        reply=reply,
        history_length=len(updated_history),
    )


@app.get("/api/session/{session_id}")
async def get_session_history(session_id: str):
    doc = await get_session(session_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Session not found")
    # Convert ObjectId/_id and datetime for JSON serialization
    doc["session_id"] = doc.pop("_id")
    doc["created_at"] = doc["created_at"].isoformat()
    doc["last_active"] = doc["last_active"].isoformat()
    for msg in doc.get("messages", []):
        if "timestamp" in msg and hasattr(msg["timestamp"], "isoformat"):
            msg["timestamp"] = msg["timestamp"].isoformat()
    return doc


@app.delete("/api/session/{session_id}")
async def clear_session(session_id: str):
    doc = await get_session(session_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Session not found")
    await delete_session(session_id)
    return {"message": f"Session {session_id} deleted successfully"}
