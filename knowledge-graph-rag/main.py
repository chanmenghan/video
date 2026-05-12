from knowledge_graph import KnowledgeGraphBuilder
from retriever import DualLevelRetriever, HybridRetriever
from answer_generator import AnswerGenerator, GraphRAGPipeline
from document_processor import DocumentPreprocessor


class KnowledgeGraphRAGSystem:
    def __init__(self):
        self.kg = KnowledgeGraphBuilder()
        self.preprocessor = DocumentPreprocessor(chunk_size=300, overlap=30)
        self.dual_retriever = DualLevelRetriever(self.kg)
        self.hybrid_retriever = HybridRetriever(self.kg)
        self.pipeline = GraphRAGPipeline(self.kg, self.hybrid_retriever)

    def load_documents(self, texts: list, doc_prefix: str = "doc") -> dict:
        results = {"documents_processed": 0, "total_chunks": 0, "kg_stats": {}}

        for i, text in enumerate(texts):
            doc_id = f"{doc_prefix}_{i}"
            chunks = self.preprocessor.process_document(text, doc_id)
            chunk_data = [(chunk.content, chunk.chunk_id) for chunk in chunks]

            stats = self.kg.build_from_documents(chunk_data)

            results["documents_processed"] += 1
            results["total_chunks"] += len(chunks)
            results["kg_stats"] = {
                "total_entities": stats.get("entities_added", 0),
                "total_relations": stats.get("relations_added", 0)
            }

        return results

    def query(self, question: str, return_details: bool = False) -> dict:
        return self.pipeline.query(question, return_details)

    def save_knowledge_graph(self, filepath: str = "kg_export.json"):
        self.kg.save(filepath)
        return {"status": "success", "file": filepath}

    def load_knowledge_graph(self, filepath: str = "kg_export.json"):
        self.kg.load(filepath)
        return {"status": "success", "entities": len(self.kg.entity_index), "relations": len(self.kg.relation_index)}

    def get_stats(self) -> dict:
        return {
            "total_entities": len(self.kg.entity_index),
            "total_relations": sum(len(rels) for rels in self.kg.relation_index.values()),
            "graph_nodes": self.kg.graph.number_of_nodes(),
            "graph_edges": self.kg.graph.number_of_edges()
        }


def main():
    print("=" * 60)
    print("📚 知识图谱增强的 RAG 系统")
    print("=" * 60)

    system = KnowledgeGraphRAGSystem()

    sample_docs = [
        """人工智能（AI）是计算机科学的一个分支，旨在创造能够模拟人类智能的机器。
        深度学习是AI的一个重要分支，使用多层神经网络来处理复杂数据。
        自然语言处理（NLP）使计算机能够理解和生成人类语言。
        著名的AI研究者包括Yoshua Bengio、Geoffrey Hinton和Yann LeCun，他们被誉为深度学习之父。""",

        """机器学习是AI的子集，通过数据来训练模型进行预测。
        监督学习使用标注数据进行训练，无监督学习则从未标注数据中发现模式。
        强化学习通过与环境交互来学习最优策略。
        Transformer架构是现代NLP模型的基础，如GPT和BERT。"""
    ]

    print("\n📄 加载示例文档...")
    load_result = system.load_documents(sample_docs)
    print(f"   处理文档数: {load_result['documents_processed']}")
    print(f"   总分块数: {load_result['total_chunks']}")
    print(f"   知识图谱统计: {system.get_stats()}")

    print("\n" + "=" * 60)
    print("💬 开始问答（输入 'quit' 退出）")
    print("=" * 60)

    while True:
        try:
            query = input("\n你: ").strip()
            if query.lower() in ["quit", "exit", "退出"]:
                print("再见！")
                break
            if not query:
                continue

            print("\n🔍 检索中...")
            result = system.query(query, return_details=True)

            print(f"\n🤖 回答: {result['answer']}")

            if return_details:
                print(f"\n📊 检索统计:")
                print(f"   - 低层关键词: {result['details']['low_level_keywords']}")
                print(f"   - 高层关键词: {result['details']['high_level_keywords']}")
                print(f"   - 找到实体: {result['details']['entities'][:3]}")
                print(f"   - 置信度: {result['confidence']}")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}")


if __name__ == "__main__":
    main()