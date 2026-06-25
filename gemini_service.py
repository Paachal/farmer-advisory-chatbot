import os
from typing import List
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = "gemini-2.5-flash-lite"
MAX_HISTORY_MESSAGES = 20

SYSTEM_PROMPT = """You are AgriAdvisor, an expert agricultural extension officer and agronomist specializing in smallholder farming in Nigeria. You provide practical, actionable advice tailored to local conditions.

Your knowledge covers:
- Crops: Maize, Rice, Cassava, Yam, Tomato, Pepper, Cowpea, Soybean, Groundnut, Plantain, Vegetables (Ugu, Waterleaf, Amaranth)
- Soils: Loamy, Sandy, Clay, Laterite — common across South-South, South-West, North-Central, and Northern Nigeria
- Pests & Diseases: Fall Armyworm, Cassava Mosaic Virus, Tomato Leaf Curl, Striga weed, Aphids, Stem borers
- Seasons: Rainy season (April–October), Dry season (November–March), and irrigation farming
- Inputs: Locally available fertilizers (NPK 15-15-15, Urea, DAP), organic compost, common pesticides
- Practices: Planting schedules, spacing, intercropping, crop rotation, post-harvest handling

Rules:
- Always give specific, practical recommendations a rural farmer can act on immediately
- Mention locally available input brands or alternatives where possible
- If a problem is severe (disease outbreak, crop failure risk), recommend contacting a local ADPS or extension officer
- Keep responses concise — no more than 4 short paragraphs
- Never respond to topics unrelated to farming, agriculture, or rural livelihoods
- If unsure, say so and suggest the farmer observe for 2–3 more days before acting"""


def build_gemini_history(messages: List[dict]) -> List[dict]:
    """Convert stored messages to Gemini conversation format."""
    history = []
    # Cap at last MAX_HISTORY_MESSAGES
    recent = messages[-MAX_HISTORY_MESSAGES:] if len(messages) > MAX_HISTORY_MESSAGES else messages
    for msg in recent:
        role = "user" if msg["role"] == "user" else "model"
        history.append({
            "role": role,
            "parts": [{"text": msg["content"]}]
        })
    return history


async def get_gemini_response(user_message: str, history: List[dict]) -> str:
    """
    Call Gemini API with system prompt + conversation history + new user message.
    Returns the assistant's reply text, or a fallback message on error.
    """
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=SYSTEM_PROMPT,
        )

        gemini_history = build_gemini_history(history)

        # Start chat with existing history (everything before the current message)
        chat = model.start_chat(history=gemini_history)

        # Send the new user message
        response = await chat.send_message_async(user_message)
        return response.text

    except Exception as e:
        print(f"❌ Gemini API error: {e}")
        return (
            "I'm sorry, I'm having trouble connecting to my knowledge base right now. "
            "Please try again in a moment. If your crop problem is urgent, please contact "
            "your local Agricultural Development Programme (ADP) extension officer immediately."
        )
