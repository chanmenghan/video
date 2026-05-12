import os
import json
import shutil
import requests
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from enum import Enum
from dotenv import load_dotenv


load_dotenv()


class ModelType(Enum):
    CHECKPOINT = "checkpoints"
    VAE = "vae"
    LORA = "loras"
    CONTROLNET = "controlnet"
    UPSCALER = "upscale_models"
    EMBEDDING = "embeddings"
    CLIP = "clip"


@dataclass
class ModelInfo:
    name: str
    type: ModelType
    path: str
    size_mb: float
    hash: Optional[str] = None
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    @property
    def exists(self) -> bool:
        return os.path.exists(self.path)

    @property
    def size_str(self) -> str:
        if self.size_mb >= 1024:
            return f"{self.size_mb / 1024:.2f} GB"
        return f"{self.size_mb:.2f} MB"


class ModelDownloader:
    def __init__(self, base_path: str = None):
        self.base_path = base_path or os.getenv("MODEL_BASE_PATH", "E:/AI/ComfyUI/models")
        self.download_progress: Dict[str, float] = {}

    def download_file(self, url: str, dest_path: str,
                     progress_callback: Optional[Callable] = None) -> bool:
        try:
            response = requests.get(url, stream=True, timeout=300)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0

            os.makedirs(os.path.dirname(dest_path), exist_ok=True)

            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0 and progress_callback:
                            progress = (downloaded / total_size) * 100
                            self.download_progress[dest_path] = progress
                            progress_callback(progress)

            return True

        except Exception as e:
            print(f"下载失败: {e}")
            if os.path.exists(dest_path):
                os.remove(dest_path)
            return False

    def get_download_progress(self, filepath: str) -> float:
        return self.download_progress.get(filepath, 0.0)


class ModelManager:
    def __init__(self, base_path: str = None):
        self.base_path = base_path or os.getenv("MODEL_BASE_PATH", "E:/AI/ComfyUI/models")
        self.downloader = ModelDownloader(self.base_path)
        self.models_index: Dict[ModelType, Dict[str, ModelInfo]] = {
            model_type: {} for model_type in ModelType
        }
        self._scan_existing_models()

    def _scan_existing_models(self):
        for model_type in ModelType:
            type_folder = os.path.join(self.base_path, model_type.value)
            if not os.path.exists(type_folder):
                continue

            for filename in os.listdir(type_folder):
                if filename.endswith(('.safetensors', '.ckpt', '.pth', '.pt', '.bin', '.onnx')):
                    filepath = os.path.join(type_folder, filename)
                    size_mb = os.path.getsize(filepath) / (1024 * 1024)

                    model_info = ModelInfo(
                        name=filename,
                        type=model_type,
                        path=filepath,
                        size_mb=size_mb
                    )
                    self.models_index[model_type][filename] = model_info

    def get_model_path(self, model_name: str, model_type: ModelType = None) -> Optional[str]:
        if model_type:
            if model_name in self.models_index.get(model_type, {}):
                return self.models_index[model_type][model_name].path
            type_folder = os.path.join(self.base_path, model_type.value)
            filepath = os.path.join(type_folder, model_name)
            if os.path.exists(filepath):
                return filepath
            return None

        for type_models in self.models_index.values():
            if model_name in type_models:
                return type_models[model_name].path

        return None

    def list_models(self, model_type: ModelType = None) -> List[ModelInfo]:
        if model_type:
            return list(self.models_index.get(model_type, {}).values())

        all_models = []
        for type_models in self.models_index.values():
            all_models.extend(type_models.values())
        return sorted(all_models, key=lambda x: x.name)

    def add_model(self, filepath: str, model_type: ModelType) -> ModelInfo:
        filename = os.path.basename(filepath)
        dest_folder = os.path.join(self.base_path, model_type.value)
        dest_path = os.path.join(dest_folder, filename)

        if not os.path.exists(dest_folder):
            os.makedirs(dest_folder, exist_ok=True)

        if filepath != dest_path:
            shutil.copy2(filepath, dest_path)

        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        model_info = ModelInfo(
            name=filename,
            type=model_type,
            path=dest_path,
            size_mb=size_mb
        )

        self.models_index[model_type][filename] = model_info
        return model_info

    def remove_model(self, model_name: str, model_type: ModelType = None) -> bool:
        if model_type:
            if model_name in self.models_index.get(model_type, {}):
                model_info = self.models_index[model_type][model_name]
                if os.path.exists(model_info.path):
                    os.remove(model_info.path)
                del self.models_index[model_type][model_name]
                return True
            return False

        for mt, models in self.models_index.items():
            if model_name in models:
                return self.remove_model(model_name, mt)

        return False

    def download_model(self, url: str, model_type: ModelType,
                      progress_callback: Optional[Callable] = None) -> Optional[ModelInfo]:
        filename = os.path.basename(url.split('?')[0])
        dest_path = os.path.join(self.base_path, model_type.value, filename)

        if os.path.exists(dest_path):
            print(f"模型已存在: {filename}")
            return self.add_model(dest_path, model_type)

        success = self.downloader.download_file(url, dest_path, progress_callback)

        if success:
            return self.add_model(dest_path, model_type)

        return None

    def get_storage_stats(self) -> Dict:
        total_size = 0
        type_stats = {}

        for model_type, models in self.models_index.items():
            type_size = sum(m.size_mb for m in models.values())
            total_size += type_size
            type_stats[model_type.value] = {
                "count": len(models),
                "size_mb": type_size
            }

        return {
            "total_size_mb": total_size,
            "total_models": sum(len(m) for m in self.models_index.values()),
            "by_type": type_stats
        }


class HuggingFaceModelDownloader:
    HUGGINGFACE_BASE = "https://huggingface.co"

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def parse_huggingface_url(self, hf_path: str) -> tuple:
        parts = hf_path.strip('/').split('/')
        if 'huggingface.co' in hf_path:
            url_parts = hf_path.split('huggingface.co/')
            if len(url_parts) > 1:
                path = url_parts[1]
                parts = path.split('/')
        return parts

    def get_download_url(self, repo_id: str, filename: str) -> str:
        return f"{self.HUGGINGFACE_BASE}/{repo_id}/resolve/main/{filename}"

    def download_from_huggingface(self, repo_id: str, filename: str,
                                  model_type: ModelType,
                                  progress_callback: Optional[Callable] = None) -> Optional[ModelInfo]:
        url = self.get_download_url(repo_id, filename)
        print(f"从 HuggingFace 下载: {repo_id}/{filename}")

        return self.model_manager.download_model(url, model_type, progress_callback)

    def list_repo_files(self, repo_id: str) -> List[str]:
        api_url = f"{self.HUGGINGFACE_BASE}/api/{repo_id}"

        try:
            response = requests.get(api_url, timeout=30)
            if response.status_code == 200:
                data = response.json()
                return [f['path'] for f in data.get('siblings', [])]
        except:
            pass

        return []


class CivitAIModelDownloader:
    CIVITAI_BASE = "https://civitai.com/api/v1"

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.api_key = None

    def set_api_key(self, api_key: str):
        self.api_key = api_key

    def search_models(self, query: str, model_type: str = None,
                      limit: int = 10) -> List[Dict]:
        url = f"{self.CIVITAI_BASE}/models"
        params = {"query": query, "limit": limit}

        if model_type:
            params["types"] = model_type

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = requests.get(url, params=params, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                return data.get('items', [])
        except Exception as e:
            print(f"搜索失败: {e}")

        return []

    def get_model_versions(self, model_id: int) -> List[Dict]:
        url = f"{self.CIVITAI_BASE}/models/{model_id}/versions"

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                return data.get('items', [])
        except:
            pass

        return []

    def download_model_version(self, version_id: int,
                               progress_callback: Optional[Callable] = None) -> Optional[ModelInfo]:
        url = f"{self.CIVITAI_BASE}/models/version/{version_id}"

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                download_url = data.get('downloadUrl')
                model_type_str = data.get('model', {}).get('type', '').lower()

                model_type_map = {
                    'checkpoint': ModelType.CHECKPOINT,
                    'lora': ModelType.LORA,
                    'controlnet': ModelType.CONTROLNET,
                    'vae': ModelType.VAE,
                }

                model_type = model_type_map.get(model_type_str, ModelType.CHECKPOINT)

                if download_url:
                    filename = data.get('files', [{}])[0].get('name', f'model_{version_id}.safetensors')
                    return self.model_manager.download_model(download_url, model_type, progress_callback)

        except Exception as e:
            print(f"下载失败: {e}")

        return None