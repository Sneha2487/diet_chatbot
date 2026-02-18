import datetime
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
#how can we write the prompt
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# Load environment variables from .env file
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URI")

client = MongoClient(mongo_uri)
db = client["chat"]
collection = db["users"]

app = FastAPI()

class ChatRequest(BaseModel):
    user_id: str
    question: str

# course origin is basically used to allowing all the ip addresses to access our FASTAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True
)

#setup the prompt
prompt = ChatPromptTemplate.from_messages(
    [
        #system prompt is the prompt that will be sent before the query.
        #user prompt is the prompt that will be sent after the query or that will be sent by the user.

        #("system", "You are a fitness bot, tell me the ans with respect to the fitness things."),
        ("system", "You are a diet specialist, give me the output accordingly."),
        ("placeholder", "{history}"),
        ("user", "{question}")
    ]
)

llm = ChatGroq(api_key=groq_api_key, model="openai/gpt-oss-20b")
chain = prompt | llm

def get_history(user_id):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)
    history = []

    for chat in chats:
        history.append((chat["role"], chat["message"]))
    return history

@app.get("/")
def home():
    return {"message": "Welcome to the Diet Specialist Chatbot API!"}

@app.post("/chat")
def chat(request: ChatRequest):
    history = get_history(request.user_id)
    response = chain.invoke({"history": history, "question": request.question})

    collection.insert_one({
        "user_id": request.user_id, 
        "role": "user", 
        "message": request.question,
        "timestamp": datetime.utcnow()
    })

    collection.insert_one({
        "user_id": request.user_id, 
        "role": "assistant", 
        "message": response.content,
        "timestamp": datetime.utcnow()
    }) 
    
    return {"response": response.content}
