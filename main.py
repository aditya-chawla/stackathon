import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv
from pymongo import MongoClient
from pydantic import BaseModel
import httpx
from bson import ObjectId

load_dotenv()

# Environment variables
MONGODB_URI = os.getenv("MONGODB_URI", "dummy")
DB_NAME = os.getenv("MONGODB_DB_NAME", "companydb")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION_NAME", "knowledge_chunks")
VECTOR_INDEX_NAME = os.getenv("MONGODB_VECTOR_INDEX_NAME", "company_kb_vector_index")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "dummy")
LLM_API_KEY = os.getenv("LLM_API_KEY", "dummy")
LLM_URL = "https://api.openai.com/v1/chat/completions"  # Change if using different LLM

mongo_client = MongoClient(MONGODB_URI) if MONGODB_URI != "dummy" else None
db = mongo_client[DB_NAME] if mongo_client else None
collection = db[COLLECTION_NAME] if db else None

app = FastAPI(title="Comment RAG Reply Service")

# Models
class GenerateReplyRequest(BaseModel):
    commentText: str
    brandId: Optional[str] = None

class SourceInfo(BaseModel):
    chunkId: str
    score: float

class GenerateReplyResponse(BaseModel):
    commentText: str
    brandId: Optional[str]
    replyText: str
    sources: List[SourceInfo]

# Voyage embedding helper
async def embed_with_voyage(text: str) -> List[float]:
    if VOYAGE_API_KEY == "dummy":
        return [0.0, 0.0, 0.0]
    
    url = "https://api.voyageai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {VOYAGE_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "voyage-3",
        "input": [text],
    }
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, json=body, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(f"Voyage embedding failed: {resp.text}")
        data = resp.json()
    return data["data"][0]["embedding"]

# MongoDB vector search helper
def retrieve_context(embedding: List[float], brand_id: Optional[str]):
    if not collection:
        print("No Mongo collection configured")
        return []

    vector_stage = {
        "$vectorSearch": {
            "index": VECTOR_INDEX_NAME,
            "path": "embedding",
            "queryVector": embedding,
            "numCandidates": 200,
            "limit": 8,
        }
    }
    if brand_id:
        vector_stage["$vectorSearch"]["filter"] = {"brandId": brand_id}

    pipeline = [
        vector_stage,
        {
            "$project": {
                "_id": 1,
                "text": 1,
                "sourceUrl": 1,
                "sourceTitle": 1,
                "updatedAt": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    docs = list(collection.aggregate(pipeline))
    context_chunks = []
    for d in docs:
        context_chunks.append(
            {
                "id": str(d["_id"]) if isinstance(d["_id"], ObjectId) else str(d["_id"]),
                "text": d.get("text", ""),
                "sourceUrl": d.get("sourceUrl"),
                "sourceTitle": d.get("sourceTitle"),
                "updatedAt": d.get("updatedAt"),
                "score": float(d.get("score", 0.0)),
            }
        )
    print(f"Retrieved {len(context_chunks)} chunks")
    return context_chunks

# LLM generation helper
async def generate_reply_llm(comment_text: str, brand_id: Optional[str], context_chunks: List[dict]):
    if LLM_API_KEY == "dummy":
        return f"Thanks for your comment about {brand_id or 'our brand'}! (LLM not configured)"
    
    # Build context text
    context_lines = [f"{i+1}. {c['text'][:300]}..." for i, c in enumerate(context_chunks[:4])]
    context_text = "\n".join(context_lines) if context_lines else "No relevant information found."

    prompt = f"""You are a social media assistant for brand "{brand_id or 'our company'}".

User comment: "{comment_text}"

Relevant brand information:
{context_text}

Write a polite, concise reply (max 2 sentences, under 140 characters). 
- Thank customers who give positive feedback
- For competitor mentions, gently suggest trying our services
- Never invent pricing, policies, or guarantees not in the context above
- End with a friendly CTA if appropriate"""

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "gpt-4o-mini",  # or your preferred model
        "messages": [
            {"role": "system", "content": "You are a helpful social media reply assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 100,
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(LLM_URL, json=body, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(f"LLM call failed: {resp.text}")
        data = resp.json()
    
    return data["choices"][0]["message"]["content"].strip()

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "mongoConfigured": MONGODB_URI != "dummy",
        "voyageConfigured": VOYAGE_API_KEY != "dummy",
        "llmConfigured": LLM_API_KEY != "dummy",
        "dbName": DB_NAME,
        "collectionName": COLLECTION_NAME,
    }

@app.post("/generate-reply", response_model=GenerateReplyResponse)
async def generate_reply_endpoint(payload: GenerateReplyRequest):
    if not payload.commentText or not isinstance(payload.commentText, str):
        raise HTTPException(status_code=400, detail="commentText must be a non-empty string")

    # 1) Embed comment
    embedding = await embed_with_voyage(payload.commentText)
    print(f"Embedding length: {len(embedding)}")

    # 2) Retrieve RAG context
    context_chunks = retrieve_context(embedding, payload.brandId)

    # 3) Generate real reply with LLM
    reply_text = await generate_reply_llm(payload.commentText, payload.brandId, context_chunks)

    # 4) Return sources
    sources = [
        SourceInfo(chunkId=c["id"], score=c["score"])
        for c in context_chunks[:3]
    ]

    return GenerateReplyResponse(
        commentText=payload.commentText,
        brandId=payload.brandId,
        replyText=reply_text,
        sources=sources,
    )
