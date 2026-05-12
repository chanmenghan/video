import os
import json
import requests
from typing import Optional
from dotenv import load_dotenv


load_dotenv()


class ComfyUIAPI:
    def __init__(self, host: str = None):
        self.host = host or os.getenv("COMFYUI_HOST", "http://127.0.0.1:8188")
        self.client_id = "comfyui_tools_client"

    def get_system_stats(self) -> dict:
        try:
            response = requests.get(f"{self.host}/system_stats", timeout=10)
            return response.json() if response.status_code == 200 else {}
        except:
            return {}

    def get_queue(self) -> dict:
        try:
            response = requests.get(f"{self.host}/queue", timeout=10)
            return response.json() if response.status_code == 200 else {}
        except:
            return {}

    def get_history(self, prompt_id: str = None) -> dict:
        try:
            if prompt_id:
                response = requests.get(f"{self.host}/history/{prompt_id}", timeout=10)
            else:
                response = requests.get(f"{self.host}/history", timeout=10)
            return response.json() if response.status_code == 200 else {}
        except:
            return {}

    def queue_prompt(self, workflow_json: dict) -> Optional[str]:
        try:
            payload = {
                "prompt": workflow_json,
                "client_id": self.client_id
            }
            response = requests.post(f"{self.host}/prompt", json=payload, timeout=30)

            if response.status_code == 200:
                return response.json().get("prompt_id")
        except Exception as e:
            print(f"提交工作流失败: {e}")

        return None

    def interrupt(self) -> bool:
        try:
            response = requests.post(f"{self.host}/interrupt", timeout=10)
            return response.status_code == 200
        except:
            return False

    def free_memory(self) -> bool:
        try:
            response = requests.post(f"{self.host}/free", timeout=10)
            return response.status_code == 200
        except:
            return False


def main():
    print("=" * 60)
    print("🎨 ComfyUI 工具集")
    print("=" * 60)

    from workflow_builder import TextToImageWorkflow, ImageToImageWorkflow, InpaintingWorkflow
    from model_manager import ModelManager, ModelType, HuggingFaceModelDownloader, CivitAIModelDownloader
    from lora_controlnet import LoRAManager, ControlNetManager

    comfy_api = ComfyUIAPI()
    model_manager = ModelManager()
    lora_manager = LoRAManager()
    controlnet_manager = ControlNetManager()

    print("\n📊 系统状态:")
    stats = comfy_api.get_system_stats()
    print(f"   系统信息: {json.dumps(stats, indent=2)}")

    print("\n📁 模型管理:")
    storage = model_manager.get_storage_stats()
    print(f"   总存储: {storage.get('total_size_mb', 0) / 1024:.2f} GB")
    print(f"   模型总数: {storage.get('total_models', 0)}")

    print("\n🧩 LoRA 模型:")
    loras = lora_manager.list_loras()
    print(f"   LoRA 数量: {len(loras)}")
    for lora in loras[:5]:
        print(f"   - {lora.name}")

    print("\n🎯 ControlNet:")
    cns = controlnet_manager.list_controlnets()
    print(f"   ControlNet 数量: {len(cns)}")
    for cn in cns[:5]:
        print(f"   - {cn.name} ({cn.type})")

    print("\n" + "=" * 60)
    print("示例工作流生成")
    print("=" * 60)

    print("\n📝 1. 文生图工作流")
    t2i_workflow = TextToImageWorkflow(
        model_name="sd_xl_base_1.0.safetensors",
        positive_prompt="a beautiful landscape with mountains and lakes",
        negative_prompt="blurry, low quality",
        width=1024,
        height=1024,
        steps=30,
        cfg=7.0
    )
    t2i_json = t2i_workflow.to_workflow_json()
    print(f"   节点数: {len(t2i_json['nodes'])}")
    print(f"   连接数: {len(t2i_json['links'])}")

    t2i_workflow.save_to_file("workflows/t2i_workflow.json")

    print("\n📝 2. 图生图工作流")
    i2i_workflow = ImageToImageWorkflow(
        model_name="sd_xl_base_1.0.safetensors",
        positive_prompt="a stylized version of the input image",
        negative_prompt="distorted, deformed",
        image_path="input/example.png",
        strength=0.7,
        width=1024,
        height=1024
    )
    i2i_json = i2i_workflow.to_workflow_json()
    print(f"   节点数: {len(i2i_json['nodes'])}")
    print(f"   连接数: {len(i2i_json['links'])}")

    i2i_workflow.save_to_file("workflows/i2i_workflow.json")

    print("\n📝 3. 局部重绘工作流")
    inpaint_workflow = InpaintingWorkflow(
        model_name="sd_xl_base_1.0.safetensors",
        positive_prompt="replace with new content",
        negative_prompt="artifacts",
        image_path="input/image.png",
        mask_path="input/mask.png",
        width=1024,
        height=1024,
        denoise=1.0
    )
    inpaint_json = inpaint_workflow.to_workflow_json()
    print(f"   节点数: {len(inpaint_json['nodes'])}")
    print(f"   连接数: {len(inpaint_json['links'])}")

    inpaint_workflow.save_to_file("workflows/inpaint_workflow.json")

    print("\n" + "=" * 60)
    print("使用说明")
    print("=" * 60)
    print("""
1. 工作流文件已保存到 workflows/ 目录
2. 可以导入到 ComfyUI 中使用

3. API 调用示例:
   ```python
   from comfyui_client import ComfyUIAPI
   
   api = ComfyUIAPI()
   api.queue_prompt(t2i_workflow.to_workflow_json())
   ```

4. 模型下载示例:
   ```python
   from model_manager import ModelManager, ModelType
   
   manager = ModelManager()
   # 添加本地模型
   manager.add_model("path/to/model.safetensors", ModelType.CHECKPOINT)
   # 列出所有模型
   all_models = manager.list_models()
   ```
    """)


if __name__ == "__main__":
    main()