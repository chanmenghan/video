import os
from typing import Dict, Any, List, Optional
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv


load_dotenv()


class AnswerGenerator:
    def __init__(self, model_name: str = "deepseek-chat"):
        self.llm = ChatDeepSeek(
            model=model_name,
            temperature=0.7,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )

    def generate_with_context(
        self,
        query: str,
        context: str,
        query_intent: str = "",
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        system_prompt = f"""你是一个知识图谱增强的智能问答助手。

你的任务是：
1. 基于提供的上下文信息（来自知识图谱和文档）
2. 回答用户的问题
3. 如果上下文中没有足够信息，明确告知用户

回答要求：
- 准确、简洁、有条理
- 优先使用图谱中的实体和关系信息
- 适当引用信息来源
- 如果信息不足，诚实地说明"""

        messages = [
            SystemMessage(content=system_prompt)
        ]

        if conversation_history:
            for msg in conversation_history[-3:]:
                if msg.get("role") == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg.get("role") == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

        user_content = f"""查询意图：{query_intent if query_intent else '未知'}

用户问题：{query}

相关上下文（知识图谱+文档）：
{context}

请基于以上上下文回答用户问题："""

        messages.append(HumanMessage(content=user_content))

        response = self.llm.invoke(messages)
        return response.content if hasattr(response, 'content') else str(response)

    def generate_structured_answer(
        self,
        query: str,
        graph_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        entities = graph_results.get("entities", [])
        relations = graph_results.get("relations", [])
        query_intent = graph_results.get("query_intent", "")

        if not entities and not relations:
            return {
                "answer": "在知识图谱中未找到相关信息",
                "entities": [],
                "relations": [],
                "confidence": "low"
            }

        entities_text = "\n".join([
            f"- {e['name']}（{e['type']}）: {e['description']}"
            for e in entities[:10]
        ]) if entities else "无"

        relations_text = "\n".join([
            f"- {r['source']} --[{r['relation']}]--> {r['target']}: {r['description']}"
            for r in relations[:10]
        ]) if relations else "无"

        answer_prompt = f"""基于以下知识图谱信息，回答问题。

问题：{query}
问题意图：{query_intent}

实体信息：
{entities_text}

关系信息：
{relations_text}

请生成一个结构化的回答："""

        response = self.llm.invoke([
            SystemMessage(content="你是一个结构化问答助手。请基于提供的知识图谱信息生成准确、有条理、简洁的回答。"),
            HumanMessage(content=answer_prompt)
        ])

        answer = response.content if hasattr(response, 'content') else str(response)

        confidence = "high" if len(entities) >= 3 or len(relations) >= 3 else "medium"

        return {
            "answer": answer,
            "entities": entities,
            "relations": relations,
            "confidence": confidence,
            "query_intent": query_intent
        }


class GraphRAGPipeline:
    def __init__(self, knowledge_graph, retriever):
        self.kg = knowledge_graph
        self.retriever = retriever
        self.answer_generator = AnswerGenerator()

    def query(self, query: str, return_details: bool = False) -> Dict[str, Any]:
        retrieval_result = self.retriever.hybrid_retrieve(query, max_results=10)

        context = retrieval_result.get("combined_context", "")
        graph_results = retrieval_result.get("graph_results", {})

        answer = self.answer_generator.generate_with_context(
            query=query,
            context=context,
            query_intent=graph_results.get("query_intent", "")
        )

        structured = self.answer_generator.generate_structured_answer(
            query=query,
            graph_results=graph_results
        )

        result = {
            "query": query,
            "answer": answer,
            "structured_answer": structured["answer"],
            "confidence": structured.get("confidence", "unknown"),
            "retrieval_stats": graph_results.get("retrieval_stats", {})
        }

        if return_details:
            result["details"] = {
                "entities": graph_results.get("entities", []),
                "relations": graph_results.get("relations", []),
                "low_level_keywords": graph_results.get("low_level_keywords", []),
                "high_level_keywords": graph_results.get("high_level_keywords", []),
                "query_intent": graph_results.get("query_intent", "")
            }

        return result

    def add_document(self, text: str, doc_id: str = "doc") -> Dict[str, Any]:
        from document_processor import DocumentPreprocessor

        processor = DocumentPreprocessor(chunk_size=300, overlap=30)
        chunks = processor.process_document(text, doc_id)

        chunk_data = [(chunk.content, chunk.chunk_id) for chunk in chunks]

        stats = self.kg.build_from_documents(chunk_data)

        return {
            "doc_id": doc_id,
            "chunks_processed": len(chunks),
            "kg_stats": stats
        }