import os
import json
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


@dataclass
class LoRAInfo:
    name: str
    path: str
    alias: Optional[str] = None
    trigger_words: List[str] = None
    recommended_weight: float = 1.0
    min_weight: float = 0.0
    max_weight: float = 2.0
    metadata: Dict = None

    def __post_init__(self):
        if self.trigger_words is None:
            self.trigger_words = []
        if self.metadata is None:
            self.metadata = {}

    @property
    def exists(self) -> bool:
        return os.path.exists(self.path)


@dataclass
class ControlNetInfo:
    name: str
    path: str
    type: str
    preprocessor: str
    recommended_weight: float = 1.0
    recommended_guidance_start: float = 0.0
    recommended_guidance_end: float = 1.0
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class LoRAManager:
    def __init__(self, base_path: str = None):
        self.base_path = base_path or os.getenv("LORA_PATH", "E:/AI/ComfyUI/models/loras")
        self.loras_index: Dict[str, LoRAInfo] = {}
        self._scan_loras()

    def _scan_loras(self):
        if not os.path.exists(self.base_path):
            return

        for filename in os.listdir(self.base_path):
            if filename.endswith(('.safetensors', '.ckpt', '.pth', '.pt')):
                filepath = os.path.join(self.base_path, filename)

                lora_info = LoRAInfo(
                    name=filename,
                    path=filepath,
                    alias=filename.replace('.safetensors', '').replace('.ckpt', '')
                )

                self.loras_index[filename] = lora_info

    def add_lora(self, filepath: str, alias: str = None,
                 trigger_words: List[str] = None) -> LoRAInfo:
        filename = os.path.basename(filepath)
        dest_path = os.path.join(self.base_path, filename)

        if not os.path.exists(self.base_path):
            os.makedirs(self.base_path, exist_ok=True)

        if filepath != dest_path:
            import shutil
            shutil.copy2(filepath, dest_path)

        lora_info = LoRAInfo(
            name=filename,
            path=dest_path,
            alias=alias or filename.replace('.safetensors', ''),
            trigger_words=trigger_words or []
        )

        self.loras_index[filename] = lora_info
        return lora_info

    def remove_lora(self, name: str) -> bool:
        if name in self.loras_index:
            lora_info = self.loras_index[name]
            if os.path.exists(lora_info.path):
                os.remove(lora_info.path)
            del self.loras_index[name]
            return True
        return False

    def get_lora(self, name: str) -> Optional[LoRAInfo]:
        return self.loras_index.get(name)

    def list_loras(self) -> List[LoRAInfo]:
        return list(self.loras_index.values())

    def search_loras(self, keyword: str) -> List[LoRAInfo]:
        keyword_lower = keyword.lower()
        results = []

        for lora in self.loras_index.values():
            if (keyword_lower in lora.name.lower() or
                (lora.alias and keyword_lower in lora.alias.lower()) or
                any(keyword_lower in tw.lower() for tw in lora.trigger_words)):
                results.append(lora)

        return results

    def create_lora_workflow_node(self, lora_name: str,
                                 model_link_id: int,
                                 clip_link_id: int,
                                 weight: float = 1.0) -> Dict:
        return {
            "lora_name": lora_name,
            "model_link_id": model_link_id,
            "clip_link_id": clip_link_id,
            "weight": weight
        }


class ControlNetManager:
    CONTROLNET_TYPES = [
        "canny",
        "depth",
        "hed",
        "mlsd",
        "normal",
        "openpose",
        "scribble",
        "seg",
        "tile",
        "inpaint"
    ]

    PREPROCESSORS = {
        "canny": "CannyEdgePreprocessor",
        "depth": "DepthMapPreprocessor",
        "hed": "HEDPreprocessor",
        "mlsd": "MLSDAggregatePreprocessor",
        "normal": "NormalMapPreprocessor",
        "openpose": "OpenPosePreprocessor",
        "scribble": "ScribblePreprocessor",
        "seg": "SemanticSegmentationPreprocessor",
        "tile": "TilePreprocessor",
        "inpaint": "InpaintPreprocessor"
    }

    def __init__(self, base_path: str = None):
        self.base_path = base_path or os.getenv("CONTROLNET_PATH", "E:/AI/ComfyUI/models/controlnet")
        self.controlnets_index: Dict[str, ControlNetInfo] = {}
        self._scan_controlnets()

    def _scan_controlnets(self):
        if not os.path.exists(self.base_path):
            return

        for filename in os.listdir(self.base_path):
            if filename.endswith(('.safetensors', '.ckpt', '.pth', '.pt')):
                filepath = os.path.join(self.base_path, filename)

                cn_type = self._infer_type_from_name(filename)

                controlnet_info = ControlNetInfo(
                    name=filename,
                    path=filepath,
                    type=cn_type,
                    preprocessor=self.PREPROCESSORS.get(cn_type, "CannyEdgePreprocessor")
                )

                self.controlnets_index[filename] = controlnet_info

    def _infer_type_from_name(self, filename: str) -> str:
        filename_lower = filename.lower()

        type_keywords = {
            "canny": ["canny", "edge"],
            "depth": ["depth", "z"],
            "hed": ["hed", "softedge"],
            "mlsd": ["mlsd", "line"],
            "normal": ["normal", "bump"],
            "openpose": ["openpose", "pose"],
            "scribble": ["scribble", "sketch"],
            "seg": ["seg", "segmentation"],
            "tile": ["tile"],
            "inpaint": ["inpaint", "inpainting"]
        }

        for cn_type, keywords in type_keywords.items():
            if any(kw in filename_lower for kw in keywords):
                return cn_type

        return "canny"

    def add_controlnet(self, filepath: str, cn_type: str = None) -> ControlNetInfo:
        filename = os.path.basename(filepath)
        dest_path = os.path.join(self.base_path, filename)

        if not os.path.exists(self.base_path):
            os.makedirs(self.base_path, exist_ok=True)

        if filepath != dest_path:
            import shutil
            shutil.copy2(filepath, dest_path)

        if cn_type is None:
            cn_type = self._infer_type_from_name(filename)

        controlnet_info = ControlNetInfo(
            name=filename,
            path=dest_path,
            type=cn_type,
            preprocessor=self.PREPROCESSORS.get(cn_type, "CannyEdgePreprocessor")
        )

        self.controlnets_index[filename] = controlnet_info
        return controlnet_info

    def remove_controlnet(self, name: str) -> bool:
        if name in self.controlnets_index:
            cn_info = self.controlnets_index[name]
            if os.path.exists(cn_info.path):
                os.remove(cn_info.path)
            del self.controlnets_index[name]
            return True
        return False

    def get_controlnet(self, name: str) -> Optional[ControlNetInfo]:
        return self.controlnets_index.get(name)

    def list_controlnets(self, cn_type: str = None) -> List[ControlNetInfo]:
        if cn_type:
            return [cn for cn in self.controlnets_index.values() if cn.type == cn_type]
        return list(self.controlnets_index.values())

    def search_controlnets(self, keyword: str) -> List[ControlNetInfo]:
        keyword_lower = keyword.lower()
        results = []

        for cn in self.controlnets_index.values():
            if keyword_lower in cn.name.lower() or keyword_lower in cn.type.lower():
                results.append(cn)

        return results

    def create_controlnet_workflow_node(self, controlnet_name: str,
                                       positive_link_id: int,
                                       negative_link_id: int,
                                       control_weight: float = 1.0,
                                       guidance_start: float = 0.0,
                                       guidance_end: float = 1.0) -> Dict:
        cn_info = self.get_controlnet(controlnet_name)

        return {
            "controlnet_name": controlnet_name,
            "positive_link_id": positive_link_id,
            "negative_link_id": negative_link_id,
            "control_weight": control_weight,
            "guidance_start": guidance_start,
            "guidance_end": guidance_end,
            "preprocessor": cn_info.preprocessor if cn_info else "CannyEdgePreprocessor"
        }


class AdvancedLoRAWorkflow:
    def __init__(self, workflow_builder):
        self.workflow = workflow_builder

    def add_lora_to_workflow(self, lora_name: str,
                            checkpoint_node_id: int,
                            clip_node_id: int,
                            lora_strength: float = 1.0,
                            clip_strength: float = 1.0):
        lora_loader = self.workflow.add_node(
            "LoraLoader",
            pos=(300, 200),
            widgets_values=[lora_name, lora_strength, clip_strength]
        )

        self.workflow.connect(checkpoint_node_id, 0, lora_loader.id, "model")
        self.workflow.connect(checkpoint_node_id, 1, lora_loader.id, "clip")
        self.workflow.connect(clip_node_id, 0, lora_loader.id, "clip")

        return lora_loader


class AdvancedControlNetWorkflow:
    def __init__(self, workflow_builder):
        self.workflow = workflow_builder

    def add_controlnet_to_workflow(self, controlnet_name: str,
                                  image_link_id: int,
                                  positive_link_id: int,
                                  negative_link_id: int,
                                  control_weight: float = 1.0,
                                  guidance_start: float = 0.0,
                                  guidance_end: float = 1.0,
                                  cn_type: str = "canny"):
        preprocessor = ControlNetManager.PREPROCESSORS.get(cn_type, "CannyEdgePreprocessor")

        apply_controlnet = self.workflow.add_node(
            "ControlNetApply",
            pos=(600, 200),
            widgets_values=[control_weight, guidance_start, guidance_end]
        )

        self.workflow.connect(image_link_id, 0, apply_controlnet.id, "control_image")
        self.workflow.connect(positive_link_id, 0, apply_controlnet.id, "positive")
        self.workflow.connect(negative_link_id, 0, apply_controlnet.id, "negative")

        return apply_controlnet

    def add_controlnet_with_preprocessor(self, cn_type: str,
                                        image_link_id: int,
                                        positive_link_id: int,
                                        negative_link_id: int,
                                        control_weight: float = 1.0,
                                        guidance_start: float = 0.0,
                                        guidance_end: float = 1.0):
        preprocessor = ControlNetManager.PREPROCESSORS.get(cn_type, "CannyEdgePreprocessor")

        preprocessor_node = self.workflow.add_node(
            preprocessor,
            pos=(400, 200),
            widgets_values=[1.0, 512, 512]
        )

        apply_controlnet = self.workflow.add_node(
            "ControlNetApply",
            pos=(600, 200),
            widgets_values=[control_weight, guidance_start, guidance_end]
        )

        self.workflow.connect(image_link_id, 0, preprocessor_node.id, "image")
        self.workflow.connect(preprocessor_node.id, 0, apply_controlnet.id, "control_image")
        self.workflow.connect(positive_link_id, 0, apply_controlnet.id, "positive")
        self.workflow.connect(negative_link_id, 0, apply_controlnet.id, "negative")

        return preprocessor_node, apply_controlnet