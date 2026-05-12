import os
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "chroma_db")

TEMPLATES_PATH = os.path.join(os.path.dirname(__file__), "data", "templates")
CAPABILITIES_PATH = os.path.join(os.path.dirname(__file__), "data", "capabilities")

PDF_RESUME_PATH = os.path.join(os.path.dirname(__file__), "data", "resumes")
