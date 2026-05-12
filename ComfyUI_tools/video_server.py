"""
视频生成 API 服务
================

提供视频生成相关 HTTP API 接口
支持多智能体协作的视频生成流程
"""

import os
import asyncio
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv

env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(env_path)

app = FastAPI(title="AI Video Generation API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    from video_agent import VideoAgent, VideoGenerationResult, DASHSCOPE_SDK_AVAILABLE
    VIDEO_AGENT_AVAILABLE = True
except ImportError as e:
    VIDEO_AGENT_AVAILABLE = False
    print(f"警告: video_agent 导入失败 - {e}")

try:
    from langchain_deepseek import ChatDeepSeek
    from langchain_core.messages import SystemMessage, HumanMessage
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False


class VideoGenerateRequest(BaseModel):
    prompt: str
    aspect_ratio: str = "16:9"
    duration: int = 5
    use_agentic_flow: bool = True


class VideoGenerateResponse(BaseModel):
    success: bool
    request_id: Optional[str] = None
    message: str
    video_url: Optional[str] = None
    storyboard: Optional[dict] = None
    prompts: Optional[list] = None
    error: Optional[str] = None


@app.get("/video/status")
async def video_status():
    """检查视频服务状态"""
    return {
        "service": "Video Generation",
        "status": "ready" if VIDEO_AGENT_AVAILABLE else "unavailable",
        "video_agent_available": VIDEO_AGENT_AVAILABLE,
        "dashscope_available": VIDEO_AGENT_AVAILABLE,
        "ai_available": AI_AVAILABLE,
        "features": {
            "multi_agent": True,
            "storyboard_generation": True,
            "prompt_optimization": True,
            "quality_check": True
        }
    }


@app.post("/video/generate", response_model=VideoGenerateResponse)
async def generate_video(request: VideoGenerateRequest):
    """生成视频"""

    if not VIDEO_AGENT_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="视频生成服务不可用，请检查 video_agent.py 是否正确安装"
        )

    try:
        agent = VideoAgent()

        result = await agent.generate(
            user_request=request.prompt,
            aspect_ratio=request.aspect_ratio,
            duration=request.duration,
            use_agentic_flow=request.use_agentic_flow
        )

        storyboard_dict = None
        if result.storyboard:
            storyboard_dict = {
                "title": result.storyboard.title,
                "total_duration": result.storyboard.total_duration,
                "style_direction": result.storyboard.style_direction,
                "music_mood": result.storyboard.music_mood,
                "shots": [
                    {
                        "shot_id": shot.shot_id,
                        "description": shot.description,
                        "duration": shot.duration,
                        "camera_movement": shot.camera_movement,
                        "visual_style": shot.visual_style,
                        "audio_note": shot.audio_note
                    }
                    for shot in result.storyboard.shots
                ]
            }

        return VideoGenerateResponse(
            success=result.status == "completed",
            request_id=result.request_id,
            message=result.message,
            video_url=result.final_video_url,
            storyboard=storyboard_dict,
            error=result.error
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/video/models")
async def list_video_models():
    """列出可用的视频生成模型"""
    return {
        "models": [
            {
                "id": "wan2.1-t2v-turbo",
                "name": "Wan2.1 T2V Turbo",
                "type": "text-to-video",
                "max_duration": 10,
                "aspect_ratios": ["16:9", "9:16", "1:1"]
            },
            {
                "id": "wan2.1-i2v-turbo",
                "name": "Wan2.1 I2V Turbo",
                "type": "image-to-video",
                "max_duration": 10,
                "aspect_ratios": ["16:9", "9:16", "1:1"]
            }
        ]
    }


@app.get("/")
async def video_index():
    """视频服务首页"""
    return {
        "service": "AI Video Generation API",
        "version": "1.0.0",
        "endpoints": {
            "status": "GET /video/status",
            "generate": "POST /video/generate",
            "models": "GET /video/models"
        },
        "documentation": "访问 /docs 查看详细 API 文档"
    }


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🎬 视频生成 API 服务")
    print("=" * 60)
    print(f"状态检查: {'可用' if VIDEO_AGENT_AVAILABLE else '不可用'}")
    print(f"AI 优化: {'可用' if AI_AVAILABLE else '不可用'}")
    print()
    print("启动服务: http://localhost:8198")
    print("API 文档: http://localhost:8198/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8198)
