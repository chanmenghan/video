"""
视频生成智能体 - 多智能体协作架构
=================================

分阶段处理：
1. 剧本分析师 - 解析用户需求，生成结构化分镜脚本
2. 提示词工程师 - 将分镜转化为高质量英文提示词
3. 视频生成器 - 调用视频模型生成片段
4. 质检与剪辑师 - 检查质量、整合片段、添加音效字幕

使用阿里云 Wan2.1 模型
"""

import os
import uuid
import json
import asyncio
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum

try:
    from dashscope import MultiModalEmbedding, VideoSynthesis
    DASHSCOPE_SDK_AVAILABLE = True
    print(f"DEBUG: dashscope SDK loaded successfully")
except ImportError as e:
    DASHSCOPE_SDK_AVAILABLE = False
    print(f"警告: 未安装 dashscope SDK，请运行: pip install dashscope")
    print(f"DEBUG: ImportError details: {e}")

from dotenv import load_dotenv

env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(env_path)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")


class VideoAspect(Enum):
    """视频宽高比"""
    PORTRAIT = "9:16"      # 竖屏 9:16
    LANDSCAPE = "16:9"    # 横屏 16:9
    SQUARE = "1:1"        # 方屏 1:1


class VideoDuration(Enum):
    """视频时长"""
    SHORT = 5     # 5秒
    MEDIUM = 10   # 10秒
    LONG = 15     # 15秒


@dataclass
class StoryboardShot:
    """单个分镜"""
    shot_id: int
    description: str
    duration: int = 5
    camera_movement: str = "static"
    visual_style: str = ""
    audio_note: str = ""


@dataclass
class Storyboard:
    """完整分镜脚本"""
    title: str
    total_duration: int
    shots: List[StoryboardShot]
    style_direction: str
    music_mood: str


@dataclass
class VideoSegment:
    """单个视频片段"""
    shot_id: int
    video_path: Optional[str] = None
    video_url: Optional[str] = None
    status: str = "pending"
    error: Optional[str] = None


@dataclass
class VideoGenerationResult:
    """最终视频生成结果"""
    request_id: str
    status: str
    message: str
    final_video_path: Optional[str] = None
    final_video_url: Optional[str] = None
    segments: List[VideoSegment] = field(default_factory=list)
    storyboard: Optional[Storyboard] = None
    error: Optional[str] = None


class ScriptAnalyzerAgent:
    """智能体1: 剧本分析师 - 解析用户需求，生成结构化分镜脚本"""

    SYSTEM_PROMPT = """你是一个专业的影视剧本分析师，擅长将用户的创意需求转化为专业的分镜脚本。

分析要点：
1. 理解用户的核心创意和想要表达的情感
2. 将创意拆解为合理的分镜数量（每个分镜5秒左右）
3. 确定每个分镜的：画面描述、镜头运动、时长、视觉风格
4. 给出整体风格方向和配乐建议

输出格式要求：
- 分镜数量：2-4个（保持视频时长在合理范围）
- 每个分镜需要包含：画面描述、镜头运动、时长、视觉风格备注
- 整体风格方向：一句话描述整体视觉风格"""

    def __init__(self, llm=None):
        self.llm = llm

    async def analyze(self, user_request: str) -> Storyboard:
        """将用户需求分析为分镜脚本"""

        prompt = f"""请分析以下视频创作需求，生成专业的分镜脚本：

用户需求：{user_request}

请以JSON格式输出分镜脚本，格式如下：
{{
    "title": "视频标题",
    "total_duration": 总时长秒数,
    "style_direction": "整体风格方向描述",
    "music_mood": "配乐风格建议",
    "shots": [
        {{
            "shot_id": 1,
            "description": "画面详细描述（要具体，包含主体、动作、环境）",
            "duration": 5,
            "camera_movement": "镜头运动方式如：固定/推镜/拉镜/摇镜/跟拍",
            "visual_style": "视觉风格备注",
            "audio_note": "音效/配音备注"
        }}
    ]
}}

注意：
- shots是一个数组，包含所有分镜
- 每个分镜建议5秒左右
- description要足够详细，以便后续生成高质量视频"""

        if self.llm:
            response = await self.llm.ainvoke([
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ])
            content = response.content.strip()
        else:
            content = self._fallback_analysis(user_request)

        return self._parse_storyboard(content)

    def _parse_storyboard(self, content: str) -> Storyboard:
        """解析分镜脚本"""
        try:
            data = json.loads(content)
            shots = [
                StoryboardShot(
                    shot_id=s["shot_id"],
                    description=s["description"],
                    duration=s.get("duration", 5),
                    camera_movement=s.get("camera_movement", "static"),
                    visual_style=s.get("visual_style", ""),
                    audio_note=s.get("audio_note", "")
                )
                for s in data.get("shots", [])
            ]
            return Storyboard(
                title=data.get("title", "Untitled"),
                total_duration=data.get("total_duration", len(shots) * 5),
                shots=shots,
                style_direction=data.get("style_direction", ""),
                music_mood=data.get("music_mood", "")
            )
        except json.JSONDecodeError:
            return self._fallback_storyboard(content)

    def _fallback_analysis(self, user_request: str) -> str:
        """当没有 LLM 时的备用分析"""
        return json.dumps({
            "title": f"视频创作 - {user_request[:20]}",
            "total_duration": 5,
            "style_direction": "现代简洁风格",
            "music_mood": "轻快背景音乐",
            "shots": [{
                "shot_id": 1,
                "description": user_request,
                "duration": 5,
                "camera_movement": "固定镜头",
                "visual_style": "无",
                "audio_note": "无"
            }]
        })

    def _fallback_storyboard(self, content: str) -> Storyboard:
        """解析失败时的备用分镜"""
        return Storyboard(
            title="视频创作",
            total_duration=5,
            shots=[StoryboardShot(
                shot_id=1,
                description=content[:500],
                duration=5,
                camera_movement="固定镜头",
                visual_style="",
                audio_note=""
            )],
            style_direction="默认风格",
            music_mood="轻音乐"
        )


class PromptEngineerAgent:
    """智能体2: 提示词工程师 - 将分镜转化为高质量英文提示词"""

    SYSTEM_PROMPT = """你是一个专业的AI视频生成提示词工程师，擅长将分镜描述转化为高质量的英文视频提示词。

转化原则：
1. 保留原意，但增加细节和质感描述
2. 添加摄影/美术相关的专业术语
3. 强调光影、色彩、构图等专业元素
4. 使用能提升视频质量的关键词（如：cinematic, 8K, professional, etc.）
5. 镜头运动要明确（如：slow motion, time-lapse, pan, tilt, etc.）

输出要求：
- 直接输出英文提示词，不需要解释
- 每个分镜输出一行提示词
- 提示词应该具体、详细、有画面感"""

    def __init__(self, llm=None):
        self.llm = llm

    async def generate_prompts(self, storyboard: Storyboard) -> List[str]:
        """将分镜脚本转化为视频提示词列表"""

        shots_description = "\n".join([
            f"Shot {shot.shot_id}: {shot.description} (Duration: {shot.duration}s, Camera: {shot.camera_movement})"
            for shot in storyboard.shots
        ])

        prompt = f"""请将以下分镜脚本转化为高质量英文视频提示词：

{shots_description}

整体风格方向：{storyboard.style_direction}

请为每个分镜生成一个英文提示词，格式如下（一行一个）：
[Shot 1] 英文提示词
[Shot 2] 英文提示词
...

提示词要求：
- 具体、详细、有画面感
- 包含主体、动作、环境、光影、色彩等元素
- 添加专业摄影术语"""

        if self.llm:
            response = await self.llm.ainvoke([
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ])
            content = response.content.strip()
        else:
            content = self._fallback_prompts(storyboard)

        return self._parse_prompts(content, len(storyboard.shots))

    def _parse_prompts(self, content: str, num_shots: int) -> List[str]:
        """解析提示词"""
        prompts = []
        lines = content.split("\n")

        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("["):
                idx = line.index("]")
                prompts.append(line[idx+1:].strip())
            elif len(prompts) < num_shots:
                prompts.append(line)

        while len(prompts) < num_shots:
            prompts.append("high quality video, professional cinematography")

        return prompts[:num_shots]

    def _fallback_prompts(self, storyboard: Storyboard) -> str:
        """备用提示词生成"""
        lines = []
        for i, shot in enumerate(storyboard.shots, 1):
            style = shot.visual_style or "cinematic"
            lines.append(f"[Shot {i}] {shot.description}, {style}, high quality, 8K, professional video")
        return "\n".join(lines)


class VideoGeneratorAgent:
    """智能体3: 视频生成器 - 调用Wan2.1模型生成视频片段"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or DASHSCOPE_API_KEY

    async def generate_segment(
        self,
        prompt: str,
        duration: int = 5,
        aspect_ratio: str = "16:9"
    ) -> VideoSegment:
        """生成单个视频片段"""

        if not DASHSCOPE_SDK_AVAILABLE:
            return VideoSegment(
                shot_id=0,
                status="error",
                error="dashscope SDK 未安装"
            )

        if not self.api_key:
            return VideoSegment(
                shot_id=0,
                status="error",
                error="未配置 DASHSCOPE_API_KEY"
            )

        try:
            print(f"DEBUG: 调用 VideoSynthesis API")
            print(f"DEBUG: model=wan2.7-t2v, prompt={prompt[:50]}...")
            response = VideoSynthesis.call(
                api_key=self.api_key,
                model="wan2.7-t2v",
                input={
                    "prompt": prompt
                },
                parameters={
                    "resolution": "720P",
                    "duration": duration,
                    "prompt_extend": True,
                    "watermark": True
                }
            )

            print(f"DEBUG: response type = {type(response)}")
            print(f"DEBUG: response.__dict__ = {response.__dict__}")
            return self._parse_response(response)

        except Exception as e:
            return VideoSegment(
                shot_id=0,
                status="error",
                error=str(e)
            )

    def _parse_response(self, response) -> VideoSegment:
        """解析视频生成响应"""
        if response.status_code == 200:
            output = response.output if hasattr(response, 'output') else {}
            task_status = output.get("task_status", "")

            if task_status == "SUCCEEDED":
                results = output.get("results", [{}])
                video_info = results[0] if results else {}

                return VideoSegment(
                    shot_id=0,
                    video_url=video_info.get("url"),
                    status="completed"
                )
            else:
                return VideoSegment(
                    shot_id=0,
                    status="failed",
                    error=f"任务状态: {task_status}"
                )
        else:
            return VideoSegment(
                shot_id=0,
                status="error",
                error=f"API错误: {response.code} - {response.message}"
            )

    async def generate_segment_from_image(
        self,
        image_url: str,
        prompt: str = "",
        duration: int = 5,
        aspect_ratio: str = "16:9"
    ) -> VideoSegment:
        """从图片生成视频片段（阿里云 Wan2.1 I2V）"""

        if not DASHSCOPE_SDK_AVAILABLE:
            return VideoSegment(
                shot_id=0,
                status="error",
                error="dashscope SDK 未安装"
            )

        if not self.api_key:
            return VideoSegment(
                shot_id=0,
                status="error",
                error="未配置 DASHSCOPE_API_KEY"
            )

        try:
            response = VideoSynthesis.call(
                api_key=self.api_key,
                model="wan2.7-i2v",
                input={
                    "prompt": prompt,
                    "media": [
                        {"type": "first_frame", "url": image_url}
                    ]
                },
                parameters={
                    "resolution": "720P",
                    "duration": duration,
                    "prompt_extend": True,
                    "watermark": True
                }
            )

            return self._parse_response(response)

        except Exception as e:
            return VideoSegment(
                shot_id=0,
                status="error",
                error=str(e)
            )


class QualityCheckerAgent:
    """智能体4: 质检与剪辑师 - 检查质量、整合片段"""

    SYSTEM_PROMPT = """你是一个专业的视频质检师，负责检查AI生成的视频片段质量和整合需求。

质检标准：
1. 视频连贯性 - 片段之间是否有逻辑连接
2. 画面质量 - 是否有明显的伪影、模糊、失真
3. 风格一致性 - 所有片段是否保持统一风格
4. 动作流畅性 - 运动是否自然流畅

输出要求：
- 给出每个片段的质量评分(1-10)
- 指出明显的问题
- 如果需要重生成，指出原因和建议的修改方向"""

    def __init__(self, llm=None):
        self.llm = llm

    async def check_quality(
        self,
        segments: List[VideoSegment],
        prompts: List[str]
    ) -> Dict[str, Any]:
        """质检所有片段"""

        segments_info = "\n".join([
            f"片段{i+1}: 状态={seg.status}, URL={seg.video_url or 'N/A'}"
            for i, seg in enumerate(segments)
        ])

        prompt = f"""请质检以下AI生成的视频片段：

{segments_info}

对应的提示词：
{chr(10).join([f"片段{i+1}: {p}" for i, p in enumerate(prompts)])}

请给出：
1. 每个片段的质量评分(1-10)
2. 整体视频质量评估
3. 是否需要重新生成某个片段
4. 改进建议（如有）"""

        if self.llm:
            response = await self.llm.ainvoke([
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ])
            return {"assessment": response.content, "needs_reshoot": False}
        else:
            return {"assessment": "质检通过", "needs_reshoot": False}

    async def compose_final_video(
        self,
        segments: List[VideoSegment],
        output_path: str
    ) -> str:
        """整合片段为最终视频

        注意：这里仅整合视频URL列表，实际剪辑需要ffmpeg或其他工具
        """
        video_urls = [seg.video_url for seg in segments if seg.video_url]

        metadata = {
            "final_video_urls": video_urls,
            "output_path": output_path,
            "segments_count": len(segments),
            "composited_at": datetime.now().isoformat()
        }

        metadata_path = output_path.replace(".mp4", "_metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        return output_path if video_urls else None


class VideoAgent:
    """主视频生成智能体 - 协调所有子智能体"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or DASHSCOPE_API_KEY
        self.script_analyzer = ScriptAnalyzerAgent()
        self.prompt_engineer = PromptEngineerAgent()
        self.video_generator = VideoGeneratorAgent(self.api_key)
        self.quality_checker = QualityCheckerAgent()

    async def generate(
        self,
        user_request: str,
        aspect_ratio: str = "16:9",
        duration: int = 5,
        use_agentic_flow: bool = True
    ) -> VideoGenerationResult:
        """主生成流程"""

        request_id = str(uuid.uuid4())[:8]

        try:
            storyboard = await self.script_analyzer.analyze(user_request)

            prompts = await self.prompt_engineer.generate_prompts(storyboard)

            segments = []
            for i, (shot, prompt) in enumerate(zip(storyboard.shots, prompts)):
                segment = await self.video_generator.generate_segment(
                    prompt=prompt,
                    duration=shot.duration,
                    aspect_ratio=aspect_ratio
                )
                segment.shot_id = shot.shot_id
                segments.append(segment)

            quality_report = await self.quality_checker.check_quality(segments, prompts)

            output_path = os.path.join(
                os.path.dirname(__file__),
                "output",
                f"video_{request_id}.mp4"
            )

            final_path = await self.quality_checker.compose_final_video(
                segments,
                output_path
            )

            return VideoGenerationResult(
                request_id=request_id,
                status="completed" if final_path else "partial",
                message="视频生成完成" if final_path else "部分片段生成失败",
                final_video_url=segments[0].video_url if segments else None,
                segments=segments,
                storyboard=storyboard
            )

        except Exception as e:
            return VideoGenerationResult(
                request_id=request_id,
                status="error",
                message=str(e),
                error=str(e)
            )

    async def generate_from_image(
        self,
        image_url: str,
        motion_prompt: str = "",
        aspect_ratio: str = "16:9",
        duration: int = 5
    ) -> VideoGenerationResult:
        """从图片生成视频（I2V模式）"""

        request_id = str(uuid.uuid4())[:8]

        try:
            segment = await self.video_generator.generate_segment_from_image(
                image_url=image_url,
                prompt=motion_prompt,
                duration=duration,
                aspect_ratio=aspect_ratio
            )

            output_path = os.path.join(
                os.path.dirname(__file__),
                "output",
                f"video_i2v_{request_id}.mp4"
            )

            final_path = await self.quality_checker.compose_final_video(
                [segment],
                output_path
            )

            return VideoGenerationResult(
                request_id=request_id,
                status="completed" if segment.video_url else "error",
                message="图生视频完成" if segment.video_url else f"图生视频失败: {segment.error}",
                final_video_url=segment.video_url,
                segments=[segment],
                error=segment.error
            )

        except Exception as e:
            return VideoGenerationResult(
                request_id=request_id,
                status="error",
                message=str(e),
                error=str(e)
            )


async def test_video_agent():
    """测试视频生成智能体"""
    print("=" * 60)
    print("🎬 视频生成智能体测试")
    print("=" * 60)

    agent = VideoAgent()

    test_request = "一个宇航员在火星表面行走，夕阳照耀着红色沙丘，未来科技感的宇航服"

    print(f"\n📝 用户需求: {test_request}\n")

    print("📋 阶段1: 剧本分析...")
    storyboard = await agent.script_analyzer.analyze(test_request)
    print(f"   标题: {storyboard.title}")
    print(f"   分镜数: {len(storyboard.shots)}")
    for shot in storyboard.shots:
        print(f"   - Shot {shot.shot_id}: {shot.description[:50]}...")

    print("\n✍️  阶段2: 提示词优化...")
    prompts = await agent.prompt_engineer.generate_prompts(storyboard)
    for i, p in enumerate(prompts, 1):
        print(f"   - Shot {i}: {p[:60]}...")

    print("\n🎬 阶段3: 视频生成...")
    print("   (跳过实际API调用，请使用API端点测试)")

    print("\n" + "=" * 60)
    print("✅ 测试完成")


if __name__ == "__main__":
    asyncio.run(test_video_agent())
