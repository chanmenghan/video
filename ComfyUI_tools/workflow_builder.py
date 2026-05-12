import os
import json
import uuid
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv


load_dotenv()


@dataclass
class NodeInput:
    name: str
    type: str
    value: Any = None
    link: Optional[int] = None


@dataclass
class NodeOutput:
    name: str
    type: str


@dataclass
class ComfyUINode:
    id: int
    type: str
    pos: tuple = (0, 0)
    size: tuple = (200, 100)
    flags: dict = field(default_factory=dict)
    order: int = 0
    mode: int = 0
    inputs: Dict[str, NodeInput] = field(default_factory=dict)
    outputs: List[NodeOutput] = field(default_factory=list)
    properties: dict = field(default_factory=dict)
    widgets_values: List[Any] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "pos": list(self.pos),
            "size": list(self.size),
            "flags": self.flags,
            "order": self.order,
            "mode": self.mode,
            "inputs": {k: v.__dict__ if isinstance(v, NodeInput) else v
                       for k, v in self.inputs.items()},
            "outputs": [o.__dict__ if isinstance(o, NodeOutput) else o for o in self.outputs],
            "properties": self.properties,
            "widgets_values": self.widgets_values
        }


class WorkflowBuilder:
    def __init__(self):
        self.nodes: Dict[int, ComfyUINode] = {}
        self.links: Dict[int, tuple] = {}
        self.next_node_id = 1
        self.next_link_id = 1

    def add_node(self, node_type: str, pos: tuple = (0, 0), **kwargs) -> ComfyUINode:
        node = ComfyUINode(
            id=self.next_node_id,
            type=node_type,
            pos=pos,
            order=self.next_node_id
        )

        for key, value in kwargs.items():
            setattr(node, key, value)

        self.nodes[self.next_node_id] = node
        self.next_node_id += 1
        return node

    def add_link(self, source_node_id: int, source_output_idx: int,
                 target_node_id: int, target_input_name: str) -> int:
        link_id = self.next_link_id
        self.links[link_id] = (
            source_node_id, source_output_idx,
            target_node_id, target_input_name
        )
        self.next_link_id += 1
        return link_id

    def connect(self, source_node_id: int, source_output: int,
                target_node_id: int, target_input: str):
        if target_node_id not in self.nodes:
            raise ValueError(f"Target node {target_node_id} not found")
        if source_node_id not in self.nodes:
            raise ValueError(f"Source node {source_node_id} not found")

        source_node = self.nodes[source_node_id]
        target_node = self.nodes[target_node_id]

        self.add_link(source_node_id, source_output, target_node_id, target_input)

    def get_node(self, node_id: int) -> Optional[ComfyUINode]:
        return self.nodes.get(node_id)

    def remove_node(self, node_id: int):
        if node_id in self.nodes:
            del self.nodes[node_id]
            links_to_remove = []
            for link_id, (src, _, tgt, _) in self.links.items():
                if src == node_id or tgt == node_id:
                    links_to_remove.append(link_id)
            for link_id in links_to_remove:
                del self.links[link_id]

    def to_workflow_json(self) -> dict:
        nodes_list = []
        for node in self.nodes.values():
            node_dict = node.to_dict()
            nodes_list.append(node_dict)

        return {
            "last_node_id": self.next_node_id - 1,
            "last_link_id": self.next_link_id - 1,
            "nodes": nodes_list,
            "links": [[link_id] + list(link_data) for link_id, link_data in self.links.items()]
        }

    def save_to_file(self, filepath: str):
        workflow = self.to_workflow_json()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(workflow, f, indent=2)

    @classmethod
    def load_from_file(cls, filepath: str) -> 'WorkflowBuilder':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        builder = cls()
        builder.next_node_id = data.get('last_node_id', 1) + 1
        builder.next_link_id = data.get('last_link_id', 1) + 1

        for node_data in data.get('nodes', []):
            node = ComfyUINode(
                id=node_data['id'],
                type=node_data['type'],
                pos=tuple(node_data.get('pos', [0, 0])),
                size=tuple(node_data.get('size', [200, 100])),
                flags=node_data.get('flags', {}),
                order=node_data.get('order', 0),
                mode=node_data.get('mode', 0),
                properties=node_data.get('properties', {}),
                widgets_values=node_data.get('widgets_values', [])
            )
            builder.nodes[node.id] = node

        for link_data in data.get('links', []):
            link_id, src, src_idx, tgt, tgt_name = link_data
            builder.links[link_id] = (src, src_idx, tgt, tgt_name)

        return builder


class TextToImageWorkflow(WorkflowBuilder):
    def __init__(self, model_name: str = "sd_xl_base_1.0.safetensors",
                 positive_prompt: str = "", negative_prompt: str = "",
                 width: int = 1024, height: int = 1024,
                 steps: int = 20, cfg: float = 7.0):
        super().__init__()

        self.model_name = model_name
        self.prompt = positive_prompt
        self.negative_prompt = negative_prompt

        checkpoint_loader = self.add_node(
            "CheckpointLoaderSimple",
            pos=(100, 100),
            widgets_values=[model_name]
        )

        clip = self.add_node(
            "CLIPTextEncode",
            pos=(100, 300),
            widgets_values=[positive_prompt]
        )

        negative_clip = self.add_node(
            "CLIPTextEncode",
            pos=(100, 500),
            widgets_values=[negative_prompt]
        )

        empty_latent = self.add_node(
            "EmptyLatentImage",
            pos=(500, 300),
            widgets_values=[width, height, 1]
        )

        sampler = self.add_node(
            "KSampler",
            pos=(700, 300),
            widgets_values=[0, 0, steps, cfg, "normal", 12345]
        )

        decoder = self.add_node(
            "VAEDecode",
            pos=(900, 300)
        )

        save = self.add_node(
            "SaveImage",
            pos=(1100, 300),
            widgets_values=["output"]
        )

        self.connect(checkpoint_loader.id, 0, clip.id, "clip")
        self.connect(checkpoint_loader.id, 1, negative_clip.id, "clip")
        self.connect(clip.id, 0, sampler.id, "positive")
        self.connect(negative_clip.id, 0, sampler.id, "negative")
        self.connect(empty_latent.id, 0, sampler.id, "latent_image")
        self.connect(sampler.id, 0, decoder.id, "samples")
        self.connect(decoder.id, 0, save.id, "images")

        self.checkpoint_node = checkpoint_loader
        self.clip_node = clip
        self.negative_clip_node = negative_clip
        self.sampler_node = sampler
        self.save_node = save

    def update_prompt(self, positive: str = None, negative: str = None):
        if positive is not None:
            self.prompt = positive
            self.clip_node.widgets_values = [positive]

        if negative is not None:
            self.negative_prompt = negative
            self.negative_clip_node.widgets_values = [negative]

    def update_sampler(self, steps: int = None, cfg: float = None, seed: int = None):
        if steps is not None:
            self.sampler_node.widgets_values[2] = steps
        if cfg is not None:
            self.sampler_node.widgets_values[3] = cfg
        if seed is not None:
            self.sampler_node.widgets_values[5] = seed


class ImageToImageWorkflow(WorkflowBuilder):
    def __init__(self, model_name: str = "sd_xl_base_1.0.safetensors",
                 positive_prompt: str = "", negative_prompt: str = "",
                 image_path: str = "", strength: float = 0.7,
                 width: int = 1024, height: int = 1024,
                 steps: int = 20, cfg: float = 7.0):
        super().__init__()

        load_image = self.add_node(
            "LoadImage",
            pos=(100, 100),
            widgets_values=[image_path, "image"]
        )

        checkpoint_loader = self.add_node(
            "CheckpointLoaderSimple",
            pos=(100, 300),
            widgets_values=[model_name]
        )

        clip = self.add_node(
            "CLIPTextEncode",
            pos=(100, 500),
            widgets_values=[positive_prompt]
        )

        negative_clip = self.add_node(
            "CLIPTextEncode",
            pos=(100, 700),
            widgets_values=[negative_prompt]
        )

        vae_encode = self.add_node(
            "VAEEncode",
            pos=(500, 100)
        )

        empty_latent = self.add_node(
            "EmptyLatentImage",
            pos=(500, 400),
            widgets_values=[width, height, 1]
        )

        latent_mix = self.add_node(
            "LatentMixer",
            pos=(700, 300),
            widgets_values=["multiply", strength, 0]
        )

        sampler = self.add_node(
            "KSampler",
            pos=(900, 300),
            widgets_values=[0, 0, steps, cfg, "normal", 12345]
        )

        decoder = self.add_node(
            "VAEDecode",
            pos=(1100, 300)
        )

        save = self.add_node(
            "SaveImage",
            pos=(1300, 300),
            widgets_values=["output_i2i"]
        )

        self.connect(load_image.id, 0, vae_encode.id, "pixels")
        self.connect(checkpoint_loader.id, 0, clip.id, "clip")
        self.connect(checkpoint_loader.id, 1, negative_clip.id, "clip")
        self.connect(checkpoint_loader.id, 2, vae_encode.id, "vae")
        self.connect(vae_encode.id, 0, latent_mix.id, "latent1")
        self.connect(empty_latent.id, 0, latent_mix.id, "latent2")
        self.connect(latent_mix.id, 0, sampler.id, "latent_image")
        self.connect(clip.id, 0, sampler.id, "positive")
        self.connect(negative_clip.id, 0, sampler.id, "negative")
        self.connect(sampler.id, 0, decoder.id, "samples")
        self.connect(decoder.id, 0, save.id, "images")

        self.load_image_node = load_image
        self.sampler_node = sampler


class InpaintingWorkflow(WorkflowBuilder):
    def __init__(self, model_name: str = "sd_xl_base_1.0.safetensors",
                 positive_prompt: str = "", negative_prompt: str = "",
                 image_path: str = "", mask_path: str = "",
                 width: int = 1024, height: int = 1024,
                 steps: int = 20, cfg: float = 7.0, denoise: float = 1.0):
        super().__init__()

        load_image = self.add_node(
            "LoadImage",
            pos=(100, 100),
            widgets_values=[image_path, "image"]
        )

        load_mask = self.add_node(
            "LoadImage",
            pos=(100, 300),
            widgets_values=[mask_path, "mask"]
        )

        checkpoint_loader = self.add_node(
            "CheckpointLoaderSimple",
            pos=(100, 500),
            widgets_values=[model_name]
        )

        clip = self.add_node(
            "CLIPTextEncode",
            pos=(100, 700),
            widgets_values=[positive_prompt]
        )

        negative_clip = self.add_node(
            "CLIPTextEncode",
            pos=(100, 900),
            widgets_values=[negative_prompt]
        )

        vae_encode_for_inpaint = self.add_node(
            "VAEEncodeForInpainting",
            pos=(500, 200)
        )

        empty_latent = self.add_node(
            "EmptyLatentImage",
            pos=(500, 500),
            widgets_values=[width, height, 1]
        )

        sampler = self.add_node(
            "KSampler",
            pos=(700, 350),
            widgets_values=[0, 0, steps, cfg, "normal", 12345]
        )

        decoder = self.add_node(
            "VAEDecode",
            pos=(900, 350)
        )

        save = self.add_node(
            "SaveImage",
            pos=(1100, 350),
            widgets_values=["output_inpaint"]
        )

        self.connect(load_image.id, 0, vae_encode_for_inpaint.id, "pixels")
        self.connect(load_mask.id, 0, vae_encode_for_inpaint.id, "mask")
        self.connect(checkpoint_loader.id, 0, clip.id, "clip")
        self.connect(checkpoint_loader.id, 1, negative_clip.id, "clip")
        self.connect(checkpoint_loader.id, 2, vae_encode_for_inpaint.id, "vae")
        self.connect(vae_encode_for_inpaint.id, 0, sampler.id, "latent_image")
        self.connect(clip.id, 0, sampler.id, "positive")
        self.connect(negative_clip.id, 0, sampler.id, "negative")
        self.connect(sampler.id, 0, decoder.id, "samples")
        self.connect(decoder.id, 0, save.id, "images")

        self.load_image_node = load_image
        self.load_mask_node = load_mask
        self.sampler_node = sampler