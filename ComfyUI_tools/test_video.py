from dashscope import VideoSynthesis
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

key = os.getenv("DASHSCOPE_API_KEY")
print("API Key:", key[:10] if key else "None", "...")

models_to_try = ["wan2.7-t2v", "wan2.7-i2v"]

for model in models_to_try:
    print(f"\n尝试模型: {model}")
    try:
        resp = VideoSynthesis.call(
            api_key=key,
            model=model,
            prompt="test video",
            duration=5,
            size="16:9"
        )
        print(f"成功! Response: {resp}")
        break
    except Exception as e:
        print(f"失败: {e}")

if hasattr(resp, "__dict__"):
    print("\nResponse.__dict__:", resp.__dict__)