import os
import json
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv


load_dotenv()


@dataclass
class Entity:
    name: str
    entity_type: str
    description: str
    source_chunk: str
    properties: Dict[str, Any] = None

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "entity_type": self.entity_type,
            "description": self.description,
            "source_chunk": self.source_chunk,
            "properties": self.properties or {}
        }


@dataclass
class Relation:
    source: str
    target: str
    relation_type: str
    description: str
    weight: float = 1.0
    source_chunk: str = ""

    def to_dict(self) -> Dict:
        return {
            "source": self.source,
            "target": self.target,
            "relation_type": self.relation_type,
            "description": self.description,
            "weight": self.weight,
            "source_chunk": self.source_chunk
        }


class KnowledgeGraphBuilder:
    def __init__(self):
        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.1,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )
        self.graph = nx.MultiDiGraph()
        self.entity_index: Dict[str, Entity] = {}
        self.relation_index: Dict[Tuple[str, str], List[Relation]] = {}

    def extract_entities_and_relations(self, chunk: str, chunk_id: str) -> Tuple[List[Entity], List[Relation]]:
        prompt = f"""从以下文本中提取实体和关系，以JSON格式返回。

文本内容：
{chunk}

要求：
1. 实体包括：人物、地点、机构、概念、事件等
2. 关系描述实体之间的联系
3. 返回格式：
{{
    "entities": [
        {{"name": "实体名", "entity_type": "类型", "description": "描述"}}
    ],
    "relations": [
        {{"source": "实体1", "target": "实体2", "relation_type": "关系类型", "description": "关系描述"}}
    ]
}}

只返回JSON，不要其他内容："""

        response = self.llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)

        try:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                data = json.loads(content[json_start:json_end])
            else:
                return [], []
        except:
            return [], []

        entities = []
        for e in data.get('entities', []):
            entity = Entity(
                name=e.get('name', ''),
                entity_type=e.get('entity_type', '未知'),
                description=e.get('description', ''),
                source_chunk=chunk_id
            )
            if entity.name:
                entities.append(entity)

        relations = []
        for r in data.get('relations', []):
            relation = Relation(
                source=r.get('source', ''),
                target=r.get('target', ''),
                relation_type=r.get('relation_type', '相关'),
                description=r.get('description', ''),
                source_chunk=chunk_id
            )
            if relation.source and relation.target:
                relations.append(relation)

        return entities, relations

    def deduplicate_entity(self, entity: Entity) -> Optional[Entity]:
        normalized_name = entity.name.lower().strip()

        for idx_name, existing_entity in self.entity_index.items():
            if idx_name.lower() == normalized_name:
                if entity.description and len(entity.description) > len(existing_entity.description):
                    existing_entity.description = entity.description
                    existing_entity.source_chunk = entity.source_chunk
                return existing_entity

        return None

    def add_entity(self, entity: Entity) -> bool:
        if not entity.name:
            return False

        existing = self.deduplicate_entity(entity)
        if existing:
            return False

        self.entity_index[entity.name] = entity
        self.graph.add_node(
            entity.name,
            entity_type=entity.entity_type,
            description=entity.description,
            properties=entity.properties or {}
        )
        return True

    def add_relation(self, relation: Relation) -> bool:
        if not relation.source or not relation.target:
            return False

        key = (relation.source.lower(), relation.target.lower())

        if key not in self.relation_index:
            self.relation_index[key] = []

        for existing in self.relation_index[key]:
            if existing.relation_type == relation.relation_type:
                return False

        self.relation_index[key].append(relation)

        self.graph.add_edge(
            relation.source,
            relation.target,
            relation_type=relation.relation_type,
            description=relation.description,
            weight=relation.weight
        )
        return True

    def build_from_chunk(self, chunk: str, chunk_id: str) -> Dict[str, Any]:
        entities, relations = self.extract_entities_and_relations(chunk, chunk_id)

        stats = {
            "entities_found": 0,
            "entities_added": 0,
            "relations_found": 0,
            "relations_added": 0
        }

        for entity in entities:
            stats["entities_found"] += 1
            if self.add_entity(entity):
                stats["entities_added"] += 1

        for relation in relations:
            stats["relations_found"] += 1
            if self.add_relation(relation):
                stats["relations_added"] += 1

        return stats

    def build_from_documents(self, chunks: List[Tuple[str, str]]) -> Dict[str, Any]:
        total_stats = {
            "entities_found": 0,
            "entities_added": 0,
            "relations_found": 0,
            "relations_added": 0,
            "chunks_processed": 0
        }

        for chunk_content, chunk_id in chunks:
            stats = self.build_from_chunk(chunk_content, chunk_id)
            for key in total_stats:
                total_stats[key] += stats.get(key, 0)
            total_stats["chunks_processed"] += 1

        return total_stats

    def get_entity_neighbors(self, entity_name: str, max_depth: int = 2) -> List[Tuple[str, str, Dict]]:
        if entity_name not in self.entity_index:
            return []

        neighbors = []
        visited = {entity_name}

        current_level = [(entity_name, 0, None)]
        while current_level:
            node, depth, relation = current_level.pop(0)

            if depth >= max_depth:
                continue

            for successor in self.graph.successors(node):
                if successor not in visited:
                    visited.add(successor)
                    edge_data = self.graph.edges[node, successor]
                    neighbors.append((node, successor, dict(edge_data)))
                    current_level.append((successor, depth + 1, dict(edge_data)))

            for predecessor in self.graph.predecessors(node):
                if predecessor not in visited:
                    visited.add(predecessor)
                    edge_data = self.graph.edges[predecessor, node]
                    neighbors.append((predecessor, node, dict(edge_data)))
                    current_level.append((predecessor, depth + 1, dict(edge_data)))

        return neighbors

    def export_to_dict(self) -> Dict:
        return {
            "entities": [e.to_dict() for e in self.entity_index.values()],
            "relations": [r.to_dict() for rels in self.relation_index.values() for r in rels],
            "stats": {
                "total_entities": len(self.entity_index),
                "total_relations": sum(len(rels) for rels in self.relation_index.values())
            }
        }

    def save(self, filepath: str = "knowledge_graph.json"):
        data = self.export_to_dict()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str = "knowledge_graph.json"):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.entity_index.clear()
        self.relation_index.clear()
        self.graph.clear()

        for e_data in data.get('entities', []):
            entity = Entity(**e_data)
            self.entity_index[entity.name] = entity
            self.graph.add_node(entity.name, **entity.to_dict())

        for r_data in data.get('relations', []):
            relation = Relation(**r_data)
            key = (relation.source.lower(), relation.target.lower())
            if key not in self.relation_index:
                self.relation_index[key] = []
            self.relation_index[key].append(relation)
            self.graph.add_edge(relation.source, relation.target, **relation.to_dict())