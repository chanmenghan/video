import os
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

CHROMA_DB_PATH = "./chroma_db"

TOP_K = 5

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

DATA_CATEGORIES = {
    "stock": "股票数据",
    "macro": "宏观经济数据",
    "financial": "财务报表数据",
    "news": "财经新闻",
    "strategy": "量化策略"
}

SIMILARITY_THRESHOLD = 0.7