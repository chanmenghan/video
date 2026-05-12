"""
金融量化 RAG 系统 - FastAPI 后端服务
====================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

from rag_engine import FinancialAgent, FinancialRAG
from data_fetcher import AKShareDataFetcher

app = FastAPI(
    title="金融量化 RAG 系统",
    description="基于 DeepSeek Agent 的智能金融分析 API",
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


class ChatRequest(BaseModel):
    message: str


class StockAddRequest(BaseModel):
    symbol: str


class NewsAddRequest(BaseModel):
    symbol: str
    days: int = 7


class StrategyAddRequest(BaseModel):
    name: str
    description: str
    params: Dict
    backtest: Dict


rag_agent = FinancialAgent()
rag_system = FinancialRAG()
data_fetcher = AKShareDataFetcher()


@app.get("/", response_class=HTMLResponse)
async def root():
    with open(os.path.join(frontend_path, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.get("/styles.css")
async def styles():
    with open(os.path.join(frontend_path, "styles.css"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), headers={"Content-Type": "text/css"})


@app.get("/app.js")
async def scripts():
    with open(os.path.join(frontend_path, "app.js"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), headers={"Content-Type": "application/javascript"})


@app.post("/api/chat")
async def chat(request: ChatRequest):
    try:
        response = rag_agent.chat(request.message)
        return {"success": True, "response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/stock/add")
async def add_stock(request: StockAddRequest):
    try:
        result = rag_agent.add_stock_to_knowledge_base(request.symbol)
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/news/add")
async def add_news(request: NewsAddRequest):
    try:
        result = rag_agent.add_news_to_knowledge_base(request.symbol, request.days)
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/macro/add")
async def add_macro():
    try:
        result = rag_agent.add_macro_to_knowledge_base()
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/strategy/add")
async def add_strategy(request: StrategyAddRequest):
    try:
        strategy_data = {
            "name": request.name,
            "description": request.description,
            "params": request.params,
            "backtest": request.backtest
        }
        result = rag_system.add_strategy(strategy_data)
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stock/search")
async def search_stock(keyword: str):
    try:
        results = data_fetcher.search_stock_info(keyword)
        return {"success": True, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stock/realtime")
async def get_realtime(symbol: str):
    try:
        result = data_fetcher.get_stock_realtime_quote(symbol)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stock/history")
async def get_history(symbol: str):
    try:
        result = data_fetcher.get_stock_history(symbol)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/market/sentiment")
async def get_market_sentiment():
    try:
        result = data_fetcher.get_market_sentiment()
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/macro/data")
async def get_macro_data():
    try:
        result = data_fetcher.get_macro_data()
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/knowledge/count")
async def get_knowledge_count():
    try:
        count = rag_system.vector_store.count()
        return {"success": True, "count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 启动金融量化 RAG 系统")
    print("=" * 60)
    print("前端页面: http://localhost:8000")
    print("API 文档:  http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
