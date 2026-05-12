import os
import time
import uuid
import base64
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
from dataclasses import dataclass
from datetime import datetime

load_dotenv()

env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(env_path)

try:
    from dashscope import ImageSynthesis
    from http import HTTPStatus
    DASHSCOPE_SDK_AVAILABLE = True
except ImportError:
    DASHSCOPE_SDK_AVAILABLE = False
except Exception:
    DASHSCOPE_SDK_AVAILABLE = False


@dataclass
class GenerationResult:
    prompt_id: str
    status: str
    message: str
    output_path: Optional[str] = None
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    error: Optional[str] = None


STYLE_PRESETS = {
    "art_movement": {
        "印象派": "Impressionism style, soft brushwork, light and color interplay, Monet, dreamy atmosphere",
        "浮世绘": "Ukiyo-e style, Japanese woodblock print, flat colors, bold outlines, traditional Japanese art",
        "立体主义": "Cubism style, geometric shapes, fragmented forms, Picasso, Braque, abstract composition",
        "波普艺术": "Pop Art style, bold colors, comic book aesthetic, Warhol, Lichtenstein, popular culture",
        "蒸汽朋克": "Steampunk style, Victorian era, brass and copper, gears, mechanical, retro-futuristic",
        "超现实主义": "Surrealism style, dreamlike, Dali, Magritte, bizarre imagery, floating objects",
        "包豪斯": "Bauhaus style, geometric abstraction, primary colors, minimalist, functional design",
        "赛博朋克": "Cyberpunk style, neon lights, futuristic, dystopian, holographic, technology",
        "吉卜力": "Ghibli style, Studio Ghibli animation, hand-drawn, whimsical, fantasy, Miyazaki",
        "无": ""
    },
    "material": {
        "水彩": "watercolor painting, soft edges, delicate, flowing colors, artistic, paper texture",
        "油画": "oil painting, canvas texture, impasto technique, classical art, rich brushwork",
        "铅笔素描": "pencil sketch, black and white, charcoal drawing, detailed shading, hand-drawn",
        "剪纸": "paper cut art, Chinese traditional, silhouette, delicate cuts, decorative",
        "毛毡": "felt craft, soft texture, wool fiber, handmade, fuzzy, warm colors",
        "乐高积木": "Lego style, brick construction, plastic, colorful blocks, toy-like, playful",
        "数字艺术": "digital art, illustration, modern, clean lines, graphic design",
        "霓虹灯": "neon light art, glowing tubes, vibrant colors, night scene, luminous",
        "水墨": "Chinese ink painting, sumi-e, brush stroke, black and white, zen, minimalist",
        "无": ""
    },
    "lighting": {
        "电影级布光": "cinematic lighting, dramatic, volumetric light, movie scene, professional",
        "霓虹夜景": "neon night lights, urban, city glow, colorful reflections, night photography",
        "柔光日系": "soft natural lighting, Japanese aesthetic, gentle, diffused light, warm tones",
        "暗黑哥特": "dark gothic, moody, dramatic shadows, mysterious, horror atmosphere",
        "黄金时刻": "golden hour lighting, warm sunset, golden glow, magical light, sunrise",
        "冷调光": "cool tone lighting, blue hour, cold colors, serene, tranquil, moonlight",
        "伦勃朗光": "Rembrandt lighting, classical portrait, triangle lighting on face, dramatic",
        "背光剪影": "backlit silhouette, rim lighting, dramatic outline, against light source",
        "无": ""
    },
    "color": {
        "莫兰迪色": "Morandi color palette, muted tones, pastel, soft contrast, elegant, grayscale harmony",
        "高饱和赛博": "high saturation cyber colors, vivid, electric blue, hot pink, neon, vibrant",
        "黑白单色": "black and white monochrome, grayscale, classic, timeless, high contrast",
        "复古胶片": "vintage film look, retro, grain, warm tones, 35mm film, nostalgic",
        "赛博朋克": "cyberpunk colors, neon, teal orange contrast, futuristic, urban night",
        "马卡龙色": "macaron colors, pastel pink blue green, cute, sweet, bakery aesthetic",
        "重金属": "heavy metal palette, dark black, blood red, silver, intense, rebellious",
        "油画暖色": "warm oil painting tones, amber, gold, ochre, rich earth colors",
        "无": ""
    },
    "composition": {
        "鸟瞰视角": "bird's eye view, top-down perspective, overhead shot, birds eye angle",
        "微距特写": "macro close-up, extreme detail, close examination, macro photography",
        "广角风光": "wide angle landscape, expansive view, grand scenery, wide shot",
        "鱼眼视角": "fisheye lens perspective, curved, wide angle distortion, immersive",
        "中心构图": "centered composition, symmetrical, balanced, focal point in middle",
        "黄金分割": "golden ratio composition, Fibonacci spiral, harmonious balance, classic",
        "对角线构图": "diagonal composition, dynamic, movement, energy, diagonal lines",
        "三分法则": "rule of thirds composition, balanced, professional photography standard",
        "景深虚化": "depth of field, bokeh, background blur, shallow focus, professional",
        "无": ""
    },
    None: ""
}


@dataclass
class ImageGenerationRequest:
    prompt: str
    negative_prompt: str = "blurry, low quality, distorted, deformed"
    width: int = 1024
    height: int = 1024
    steps: int = 30
    cfg: float = 7.0
    seed: int = -1
    model: str = "wanx2.1-t2i-turbo"
    art_movement: str = None
    material: str = None
    lighting: str = None
    color: str = None
    composition: str = None


class ImageAgent:
    def __init__(self, host: str = None):
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        self.output_dir = os.path.join(os.path.dirname(__file__), "output")
        os.makedirs(self.output_dir, exist_ok=True)

        if not self.api_key:
            print("警告: 未设置 DASHSCOPE_API_KEY 环境变量")

    def _check_connection(self) -> bool:
        return bool(self.api_key) and DASHSCOPE_SDK_AVAILABLE

    def is_ready(self) -> Dict[str, Any]:
        connected = self._check_connection()
        return {
            "connected": connected,
            "provider": "Alibaba Cloud WanX",
            "api_key_set": bool(self.api_key),
            "sdk_available": DASHSCOPE_SDK_AVAILABLE
        }

    def list_models(self) -> List[str]:
        return ["wanx2.1-t2i-turbo", "wanx2.1-t2i-plus"]

    def generate(self, request: ImageGenerationRequest) -> GenerationResult:
        if not DASHSCOPE_SDK_AVAILABLE:
            return GenerationResult(
                prompt_id=str(uuid.uuid4()),
                status="error",
                message="未安装 dashscope SDK，请运行: pip install dashscope"
            )

        if not self.api_key:
            return GenerationResult(
                prompt_id=str(uuid.uuid4()),
                status="error",
                message="未配置 DASHSCOPE_API_KEY，请检查环境变量"
            )

        size = f"{request.width}*{request.height}"

        style_parts = []
        if request.art_movement and request.art_movement != "无":
            movement_keywords = STYLE_PRESETS["art_movement"].get(request.art_movement, "")
            if movement_keywords:
                style_parts.append(movement_keywords)
        if request.material and request.material != "无":
            material_keywords = STYLE_PRESETS["material"].get(request.material, "")
            if material_keywords:
                style_parts.append(material_keywords)
        if request.lighting and request.lighting != "无":
            lighting_keywords = STYLE_PRESETS["lighting"].get(request.lighting, "")
            if lighting_keywords:
                style_parts.append(lighting_keywords)
        if request.color and request.color != "无":
            color_keywords = STYLE_PRESETS["color"].get(request.color, "")
            if color_keywords:
                style_parts.append(color_keywords)
        if request.composition and request.composition != "无":
            composition_keywords = STYLE_PRESETS["composition"].get(request.composition, "")
            if composition_keywords:
                style_parts.append(composition_keywords)

        final_prompt = request.prompt
        if style_parts:
            final_prompt = f"{request.prompt}, {', '.join(style_parts)}"

        try:
            response = ImageSynthesis.call(
                api_key=self.api_key,
                model="wanx2.1-t2i-turbo",
                prompt=final_prompt,
                size=size,
                n=1,
                response_format="base64"
            )

            if response.status_code == HTTPStatus.OK:
                if response.output and response.output.results:
                    image_url = response.output.results[0].url
                    task_id = response.output.task_id

                    if image_url:
                        import requests as http_requests
                        image_response = http_requests.get(image_url, timeout=30)
                        if image_response.status_code == 200:
                            image_data = base64.b64encode(image_response.content).decode('utf-8')
                            output_filename = f"wanx_{int(time.time())}_{uuid.uuid4().hex[:8]}.png"
                            output_path = os.path.join(self.output_dir, output_filename)

                            with open(output_path, "wb") as f:
                                f.write(image_response.content)

                            return GenerationResult(
                                prompt_id=task_id,
                                status="success",
                                message="图片生成成功",
                                output_path=output_filename,
                                image_base64=image_data
                            )

                return GenerationResult(
                    prompt_id=str(uuid.uuid4()),
                    status="error",
                    message="未获取到图片数据"
                )
            else:
                error_msg = f"code: {response.code}, message: {response.message}"
                return GenerationResult(
                    prompt_id=str(uuid.uuid4()),
                    status="error",
                    message=f"API错误: {error_msg}"
                )

        except Exception as e:
            return GenerationResult(
                prompt_id=str(uuid.uuid4()),
                status="error",
                message=f"生成失败: {str(e)}"
            )

    def get_history(self, limit: int = 10) -> List[Dict]:
        history = []
        if os.path.exists(self.output_dir):
            files = sorted(
                [f for f in os.listdir(self.output_dir) if f.endswith('.png')],
                key=lambda x: os.path.getmtime(os.path.join(self.output_dir, x)),
                reverse=True
            )[:limit]

            for f in files:
                filepath = os.path.join(self.output_dir, f)
                history.append({
                    "filename": f,
                    "path": filepath,
                    "created": datetime.fromtimestamp(os.path.getmtime(filepath)).isoformat()
                })

        return history

    def get_queue(self) -> Dict:
        return {"pending": 0, "running": 0}
