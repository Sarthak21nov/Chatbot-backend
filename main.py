import os
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from database import init_db, save_message, get_context
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
init_db()

# Set GEMINI_API_KEY in your environment variables
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    # 1. Save user message
    save_message(req.session_id, "user", req.message)
    
    # 2. Fetch recent conversation context
    history = get_context(req.session_id, limit=12)
    formatted_prompt = "\n".join([f"{m['role']}: {m['content']}" for m in history])
    
    # 3. Call LLM API
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=formatted_prompt
    )
    reply = response.text
    
    # 4. Save AI reply
    save_message(req.session_id, "assistant", reply)
    
    return {"reply": reply}