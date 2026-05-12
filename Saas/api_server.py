"""
洋酒广告 AI 设计 SaaS 系统 - FastAPI 后端服务
============================================
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, Dict
import uvicorn
from dotenv import load_dotenv

load_dotenv()

from wine_ad_agent import WineAdAgent
from vector_store import VectorStore

app = FastAPI(
    title="洋酒广告 AI 设计系统",
    description="基于 DeepSeek + RAG 的洋酒广告文案生成系统",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = os.path.join(os.path.dirname(__file__), "frontend")

agent = WineAdAgent()
vector_store = VectorStore()


class AdCopyRequest(BaseModel):
    product_name: str
    style: str = "高端奢华"
    target_audience: str = "25-45岁商务人士"


class SloganRequest(BaseModel):
    brand_name: str
    product_type: str = "洋酒"


class ChatRequest(BaseModel):
    message: str


@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>欢迎使用洋酒广告 AI 设计系统</h1>"


@app.get("/styles.css")
async def styles():
    css_path = os.path.join(frontend_path, "styles.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), headers={"Content-Type": "text/css"})
    return ""


@app.get("/app.js")
async def scripts():
    js_path = os.path.join(frontend_path, "app.js")
    if os.path.exists(js_path):
        with open(js_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), headers={"Content-Type": "application/javascript"})
    return ""


@app.post("/api/chat")
async def chat(request: ChatRequest):
    try:
        response = agent.chat(request.message)
        return {"success": True, "response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ad/copy")
async def generate_ad_copy(request: AdCopyRequest):
    try:
        result = agent.generate_ad_copy({
            "product_name": request.product_name,
            "style": request.style,
            "target_audience": request.target_audience
        })
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/slogan")
async def generate_slogan(request: SloganRequest):
    try:
        result = agent.generate_slogan({
            "brand_name": request.brand_name,
            "product_type": request.product_type
        })
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/templates/search")
async def search_templates(keyword: str):
    try:
        results = vector_store.search(keyword, "templates", n_results=5)
        return {"success": True, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cases/search")
async def search_cases(keyword: str):
    try:
        results = vector_store.search(keyword, "cases", n_results=5)
        return {"success": True, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    try:
        return {
            "success": True,
            "stats": {
                "templates_count": vector_store.count("templates"),
                "cases_count": vector_store.count("cases")
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 洋酒广告 AI 设计 SaaS 系统")
    print("=" * 60)
    print("前端页面: http://localhost:8000")
    print("API 文档:  http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
