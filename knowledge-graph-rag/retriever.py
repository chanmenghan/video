import os
import json
from typing import List, Dict, Any, Tuple, Optional
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv


load_dotenv()


class QueryDecomposer:
    def __init__(self):
        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.1,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )

    def decompose_query(self, query: str) -> Dict[str, List[str]]:
        prompt = f"""分析以下查询，将其分解为低层关键词和高层关键词。

查询：{query}

低层关键词：具体的实体、细节名词（如人名、书名、日期、地点等）
高层关键词：抽象的概念、主题、关系类型

返回JSON格式：
{{
    "low_level": ["具体实体1", "具体实体2"],
    "high_level": ["抽象概念1", "抽象概念2"],
    "query_intent": "查询的意图描述"
}}

只返回JSON："""

        response = self.llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)

        try:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                data = json.loads(content[json_start:json_end])
                return {
                    "low_level": data.get('low_level', []),
                    "high_level": data.get('high_level', []),
                    "query_intent": data.get('query_intent', '')
                }
        except:
            pass

        return {
            "low_level": [],
            "high_level": [],
            "query_intent": query
        }


class DualLevelRetriever:
    def __init__(self, knowledge_graph, vector_store=None):
        self.kg = knowledge_graph
        self.vector_store = vector_store
        self.query_decomposer = QueryDecomposer()

    def retrieve_low_level(self, keywords: List[str], max_results: int = 10) -> List[Dict]:
        results = []

        for keyword in keywords:
            keyword_lower = keyword.lower()

            for entity_name, entity in self.kg.entity_index.items():
                if keyword_lower in entity_name.lower():
                    neighbors = self.kg.get_entity_neighbors(entity_name, max_depth=1)
                    results.append({
                        "type": "entity",
                        "entity": entity,
                        "matched_keyword": keyword,
                        "neighbors": neighbors
                    })

            for (src, tgt), relations in self.kg.relation_index.items():
                if keyword_lower in src.lower() or keyword_lower in tgt.lower():
                    for relation in relations:
                        results.append({
                            "type": "relation",
                            "relation": relation,
                            "matched_keyword": keyword
                        })

        unique_results = []
        seen_entities = set()
        for r in results:
            if r["type"] == "entity":
                entity_name = r["entity"].name
                if entity_name not in seen_entities:
                    seen_entities.add(entity_name)
                    unique_results.append(r)
            else:
                unique_results.append(r)

        return unique_results[:max_results]

    def retrieve_high_level(self, concepts: List[str], max_results: int = 10) -> List[Dict]:
        results = []

        for concept in concepts:
            concept_lower = concept.lower()

            matched_entities = []
            for entity_name, entity in self.kg.entity_index.items():
                if (concept_lower in entity.description.lower() or
                    concept_lower in entity.entity_type.lower()):
                    matched_entities.append(entity_name)

            if matched_entities:
                for entity_name in matched_entities[:3]:
                    neighbors = self.kg.get_entity_neighbors(entity_name, max_depth=2)
                    results.append({
                        "type": "concept_entity",
                        "concept": concept,
                        "entity_name": entity_name,
                        "neighbors": neighbors
                    })

            for (src, tgt), relations in self.kg.relation_index.items():
                for relation in relations:
                    if (concept_lower in relation.description.lower() or
                        concept_lower in relation.relation_type.lower()):
                        results.append({
                            "type": "concept_relation",
                            "concept": concept,
                            "relation": relation
                        })

        return results[:max_results]

    def retrieve(self, query: str, max_results: int = 10) -> Dict[str, Any]:
        decomposed = self.query_decomposer.decompose_query(query)

        low_level_keywords = decomposed.get("low_level", [])
        high_level_keywords = decomposed.get("high_level", [])

        low_results = self.retrieve_low_level(low_level_keywords, max_results)
        high_results = self.retrieve_high_level(high_level_keywords, max_results)

        all_entities = []
        all_relations = []
        context_chunks = []

        for r in low_results + high_results:
            if r.get("type") == "entity":
                entity = r["entity"]
                all_entities.append({
                    "name": entity.name,
                    "type": entity.entity_type,
                    "description": entity.description
                })
                if entity.source_chunk:
                    context_chunks.append(entity.source_chunk)
            elif r.get("type") == "relation":
                rel = r["relation"]
                all_relations.append({
                    "source": rel.source,
                    "target": rel.target,
                    "relation": rel.relation_type,
                    "description": rel.description
                })
                if rel.source_chunk:
                    context_chunks.append(rel.source_chunk)

        unique_entities = []
        seen = set()
        for e in all_entities:
            if e["name"] not in seen:
                seen.add(e["name"])
                unique_entities.append(e)

        unique_relations = []
        seen_rels = set()
        for r in all_relations:
            key = (r["source"], r["target"], r["relation"])
            if key not in seen_rels:
                seen_rels.add(key)
                unique_relations.append(r)

        return {
            "query_intent": decomposed.get("query_intent", query),
            "low_level_keywords": low_level_keywords,
            "high_level_keywords": high_level_keywords,
            "entities": unique_entities,
            "relations": unique_relations,
            "context_chunks": list(set(context_chunks)),
            "retrieval_stats": {
                "entities_found": len(unique_entities),
                "relations_found": len(unique_relations)
            }
        }


class HybridRetriever:
    def __init__(self, knowledge_graph, vector_store=None):
        self.kg = knowledge_graph
        self.dual_retriever = DualLevelRetriever(knowledge_graph, vector_store)
        self.vector_store = vector_store

    def hybrid_retrieve(self, query: str, max_results: int = 10) -> Dict[str, Any]:
        graph_results = self.dual_retriever.retrieve(query, max_results)

        vector_results = []
        if self.vector_store:
            vector_results = self.vector_store.search(query, max_results)

        combined_context = self._combine_results(graph_results, vector_results)

        return {
            "graph_results": graph_results,
            "vector_results": vector_results,
            "combined_context": combined_context,
            "query": query
        }

    def _combine_results(self, graph_results: Dict, vector_results: List) -> str:
        context_parts = []

        if graph_results.get("entities"):
            context_parts.append("【知识图谱实体】")
            for entity in graph_results["entities"][:5]:
                context_parts.append(f"- {entity['name']}（{entity['type']}）: {entity['description']}")

        if graph_results.get("relations"):
            context_parts.append("\n【知识图谱关系】")
            for relation in graph_results["relations"][:5]:
                context_parts.append(f"- {relation['source']} --[{relation['relation']}]--> {relation['target']}: {relation['description']}")

        if vector_results:
            context_parts.append("\n【向量检索文档】")
            for doc in vector_results[:3]:
                context_parts.append(f"- {doc.get('content', '')[:200]}...")

        return "\n".join(context_parts) if context_parts else "未找到相关上下文"