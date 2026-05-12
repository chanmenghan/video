import os
import time
import uuid
import requests
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(env_path)

app = FastAPI(title="AI Image Generation API", version="2.0.0")

frontend_path = os.path.join(os.path.dirname(__file__), "frontend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    from langchain_deepseek import ChatDeepSeek
    from langchain_core.messages import SystemMessage, HumanMessage
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False

try:
    from image_agent import ImageAgent, ImageGenerationRequest, DASHSCOPE_SDK_AVAILABLE
    AGENT_AVAILABLE = True
except ImportError:
    AGENT_AVAILABLE = False
    ImageAgent = None
    DASHSCOPE_SDK_AVAILABLE = False


class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = "blurry, low quality, distorted, deformed, watermark, signature"
    width: int = 1024
    height: int = 1024
    steps: int = 30
    cfg: float = 7.0
    use_ai_optimize: bool = True
    model: str = "wanx2.1-t2i-turbo"
    art_movement: str = None
    material: str = None
    lighting: str = None
    color: str = None
    composition: str = None


class ChatRequest(BaseModel):
    message: str


@app.get("/")
async def root():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return {"message": "AI Image Generation API", "frontend": "not found"}


@app.get("/index.html")
async def index():
    return await root()


image_agent = None
llm = None

if AGENT_AVAILABLE:
    image_agent = ImageAgent()

if AI_AVAILABLE:
    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.7,
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )


@app.get("/status")
async def status():
    agent_status = {}
    if image_agent:
        agent_status = image_agent.is_ready()

    return {
        "api_available": AI_AVAILABLE,
        "agent_available": AGENT_AVAILABLE,
        "provider": "Alibaba Cloud WanX",
        "wanx_connected": agent_status.get("connected", False),
        "api_key_set": agent_status.get("api_key_set", False)
    }


@app.post("/generate")
async def generate(request: GenerateRequest):
    if not image_agent:
        raise HTTPException(status_code=500, detail="ImageAgent 未初始化")

    if not image_agent._check_connection():
        raise HTTPException(status_code=503, detail="未配置 DASHSCOPE_API_KEY，请检查环境变量")

    if request.use_ai_optimize and AI_AVAILABLE:
        try:
            optimize_prompt = llm.invoke([
                SystemMessage(content="你是一个AI生图提示词专家。根据用户的描述，生成优化后的英文提示词，使生成的图片更加专业和精美。直接输出提示词，不要其他解释。"),
                HumanMessage(content=f"优化以下生图需求，生成英文提示词: {request.prompt}")
            ])
            final_prompt = optimize_prompt.content.strip()

            if request.negative_prompt and request.negative_prompt.strip():
                translate_neg = llm.invoke([
                    SystemMessage(content="你是一个翻译专家。将用户输入的中文反向提示词翻译成英文，多个词用逗号分隔。不要添加任何解释，直接输出翻译结果。"),
                    HumanMessage(content=f"翻译以下反向提示词为英文: {request.negative_prompt}")
                ])
                final_negative = translate_neg.content.strip()
            else:
                final_negative = request.negative_prompt
        except Exception as e:
            final_prompt = request.prompt
            final_negative = request.negative_prompt
    else:
        final_prompt = request.prompt
        final_negative = request.negative_prompt

    gen_request = ImageGenerationRequest(
        prompt=final_prompt,
        negative_prompt=final_negative,
        width=request.width,
        height=request.height,
        steps=request.steps,
        cfg=request.cfg,
        model=request.model,
        art_movement=request.art_movement,
        material=request.material,
        lighting=request.lighting,
        color=request.color,
        composition=request.composition
    )

    result = image_agent.generate(gen_request)

    if result.status == "error":
        raise HTTPException(status_code=500, detail=result.message)

    return {
        "success": True,
        "prompt_id": result.prompt_id,
        "status": result.status,
        "message": result.message,
        "output_path": result.output_path,
        "optimized_prompt": final_prompt if request.use_ai_optimize and AI_AVAILABLE else None
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    if not AI_AVAILABLE or not llm:
        raise HTTPException(status_code=500, detail="AI 模型未初始化")

    system_prompt = """你是一个专业的AI图像生成助手，名为"画师"。

你的职责：
1. 理解用户的图片生成需求
2. 优化生图提示词
3. 解答关于AI生图的问题

关于通义万相等AI生图工具的知识你可以帮助用户。"""

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=request.message)
        ])
        return {"success": True, "response": response.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
async def get_history(limit: int = 10):
    if not image_agent:
        raise HTTPException(status_code=500, detail="ImageAgent 未初始化")

    history = image_agent.get_history(limit=limit)
    return {"history": history}


@app.get("/queue")
async def get_queue():
    if not image_agent:
        raise HTTPException(status_code=500, detail="ImageAgent 未初始化")

    queue = image_agent.get_queue()
    return queue


@app.get("/output/{filename}")
async def get_image(filename: str):
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    file_path = os.path.join(output_dir, filename)

    if os.path.exists(file_path):
        return FileResponse(file_path)

    raise HTTPException(status_code=404, detail="图片不存在")


class VideoGenerateRequest(BaseModel):
    prompt: str
    aspect_ratio: str = "16:9"
    duration: int = 5


class ImageToVideoRequest(BaseModel):
    image_url: str
    motion_prompt: str = ""
    aspect_ratio: str = "16:9"
    duration: int = 5


@app.post("/video/generate")
async def generate_video(request: VideoGenerateRequest):
    """生成视频 - 多智能体协作"""
    try:
        from video_agent import VideoAgent
        agent = VideoAgent()

        result = await agent.generate(
            user_request=request.prompt,
            aspect_ratio=request.aspect_ratio,
            duration=request.duration
        )

        storyboard_dict = None
        if result.storyboard:
            storyboard_dict = {
                "title": result.storyboard.title,
                "shots": [
                    {
                        "shot_id": shot.shot_id,
                        "description": shot.description,
                        "duration": shot.duration
                    }
                    for shot in result.storyboard.shots
                ]
            }

        return {
            "success": result.status == "completed",
            "request_id": result.request_id,
            "message": result.message,
            "video_url": result.final_video_url,
            "storyboard": storyboard_dict,
            "error": result.error
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/video/i2v")
async def image_to_video(request: ImageToVideoRequest):
    """图生视频 - 基于已有图片生成视频"""
    try:
        from video_agent import VideoAgent
        agent = VideoAgent()

        result = await agent.generate_from_image(
            image_url=request.image_url,
            motion_prompt=request.motion_prompt,
            aspect_ratio=request.aspect_ratio,
            duration=request.duration
        )

        return {
            "success": result.status == "completed",
            "request_id": result.request_id,
            "message": result.message,
            "video_url": result.final_video_url,
            "error": result.error
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8199)
