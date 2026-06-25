import os
from datetime import datetime
from typing import Optional, List
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
from models import Session, Message

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "farmer_advisory")

client: Optional[AsyncIOMotorClient] = None


async def connect_db():
    global client
    client = AsyncIOMotorClient(MONGO_URI)
    # Ping to confirm connection
    await client.admin.command("ping")
    print(f"✅ Connected to MongoDB: {MONGO_URI}")


async def close_db():
    global client
    if client:
        client.close()
        print("MongoDB connection closed.")


def get_collection():
    return client[DB_NAME]["sessions"]


async def get_session(session_id: str) -> Optional[dict]:
    col = get_collection()
    return await col.find_one({"_id": session_id})


async def create_session(session_id: str) -> dict:
    col = get_collection()
    now = datetime.utcnow()
    doc = {
        "_id": session_id,
        "created_at": now,
        "last_active": now,
        "messages": [],
    }
    await col.insert_one(doc)
    return doc


async def append_messages(session_id: str, user_msg: str, assistant_msg: str):
    col = get_collection()
    now = datetime.utcnow()
    user_entry = {"role": "user", "content": user_msg, "timestamp": now}
    assistant_entry = {"role": "assistant", "content": assistant_msg, "timestamp": now}
    await col.update_one(
        {"_id": session_id},
        {
            "$push": {"messages": {"$each": [user_entry, assistant_entry]}},
            "$set": {"last_active": now},
        },
    )


async def get_messages(session_id: str) -> List[dict]:
    doc = await get_session(session_id)
    if not doc:
        return []
    return doc.get("messages", [])


async def delete_session(session_id: str):
    col = get_collection()
    await col.delete_one({"_id": session_id})
