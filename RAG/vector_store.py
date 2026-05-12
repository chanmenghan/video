"""
向量数据库模块
============

使用 ChromaDB 存储金融数据的向量表示
支持全文检索和语义相似度匹配
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Tuple
import json
from datetime import datetime
import hashlib
import sys
sys.path.append('..')
from RAG.config import CHROMA_DB_PATH, TOP_K, SIMILARITY_THRESHOLD, CHUNK_SIZE, CHUNK_OVERLAP


def generate_md5(text: str) -> str:
    """生成文本的 MD5 哈希值，用于去重"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


class VectorStore:
    """向量数据库管理器"""

    def __init__(self, collection_name: str = "financial_data"):
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "金融量化 RAG 知识库"}
        )
        self._hash_index = set()
        self._load_existing_hashes()

    def _load_existing_hashes(self):
        """加载已存在的文档哈希值到内存索引"""
        try:
            all_data = self.collection.get()
            for doc_id, doc_text in zip(all_data['ids'], all_data['documents']):
                doc_hash = generate_md5(doc_text)
                self._hash_index.add(doc_hash)
        except Exception:
            pass

    def _generate_doc_id(self, text: str, metadata: Dict) -> str:
        """生成基于内容哈希的文档 ID"""
        doc_hash = generate_md5(text)
        symbol = metadata.get('symbol', 'unknown')
        date = metadata.get('date', datetime.now().strftime('%Y%m%d'))
        return f"{symbol}_{date}_{doc_hash[:16]}"

    def add_documents(self, documents: List[Dict], embeddings: List[List[float]],
                     ids: Optional[List[str]] = None,
                     skip_duplicates: bool = True) -> Dict:
        """
        添加文档到向量数据库，支持 MD5 去重

        Args:
            documents: 文档列表，每个文档包含 text, metadata
            embeddings: 对应的向量列表
            ids: 文档 ID 列表（可选）
            skip_duplicates: 是否跳过已存在的文档（默认 True）

        Returns:
            操作结果统计
        """
        try:
            new_docs = []
            new_embeddings = []
            new_ids = []
            skipped = 0

            for i, doc in enumerate(documents):
                text = doc["text"]
                metadata = doc.get("metadata", {})
                doc_hash = generate_md5(text)

                if skip_duplicates and doc_hash in self._hash_index:
                    skipped += 1
                    continue

                new_docs.append(doc)
                new_embeddings.append(embeddings[i])

                if ids:
                    new_ids.append(ids[i])
                else:
                    new_ids.append(self._generate_doc_id(text, metadata))

                self._hash_index.add(doc_hash)

            if not new_docs:
                return {
                    "status": "skipped",
                    "added": 0,
                    "skipped": skipped,
                    "message": "所有文档已存在，跳过添加"
                }

            texts = [doc["text"] for doc in new_docs]
            metadatas = [doc.get("metadata", {}) for doc in new_docs]

            self.collection.add(
                embeddings=new_embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=new_ids
            )

            return {
                "status": "success",
                "added": len(new_docs),
                "skipped": skipped,
                "ids": new_ids
            }
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }

    def search(self, query_embedding: List[float], top_k: int = TOP_K,
               filter_dict: Optional[Dict] = None) -> List[Dict]:
        """
        搜索最相似的文档

        Args:
            query_embedding: 查询向量
            top_k: 返回前 k 个结果
            filter_dict: 过滤条件

        Returns:
            相似文档列表
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_dict,
                include=["documents", "metadatas", "distances"]
            )

            documents = []
            if results['documents'] and results['documents'][0]:
                for i, doc_text in enumerate(results['documents'][0]):
                    distance = results['distances'][0][i] if results['distances'] else 0
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}

                    documents.append({
                        "text": doc_text,
                        "metadata": metadata,
                        "distance": distance,
                        "similarity": 1 - distance if distance <= 1 else 0
                    })

            return documents
        except Exception as e:
            print(f"搜索失败: {e}")
            return []

    def search_by_text(self, query_text: str, embedding_model, top_k: int = TOP_K,
                      filter_dict: Optional[Dict] = None) -> List[Dict]:
        """
        通过文本搜索（自动转向量）

        Args:
            query_text: 查询文本
            embedding_model: 嵌入模型
            top_k: 返回前 k 个结果
            filter_dict: 过滤条件

        Returns:
            相似文档列表
        """
        query_embedding = embedding_model.embed([query_text])[0]
        return self.search(query_embedding, top_k, filter_dict)

    def delete_by_ids(self, ids: List[str]) -> bool:
        """删除指定 ID 的文档"""
        try:
            self.collection.delete(ids=ids)
            return True
        except Exception as e:
            print(f"删除文档失败: {e}")
            return False

    def delete_by_filter(self, filter_dict: Dict) -> bool:
        """根据条件删除"""
        try:
            self.collection.delete(where=filter_dict)
            return True
        except Exception as e:
            print(f"删除失败: {e}")
            return False

    def count(self) -> int:
        """返回文档总数"""
        return self.collection.count()

    def get_collection_info(self) -> Dict:
        """获取集合信息"""
        return {
            "name": self.collection.name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata
        }


class EmbeddingModel:
    """嵌入模型管理器"""

    def __init__(self, model_name: str = "embedding"):
        self.embedder = None
        self.model_name = "simple"
        self._init_embedder()

    def _init_embedder(self):
        """初始化嵌入模型，依次尝试多种方案"""
        try:
            from langchain_community.embeddings import OllamaEmbeddings
            self.embedder = OllamaEmbeddings(model="nomic-embed-text")
            self.model_name = "nomic-embed-text"
            print("[嵌入模型] 使用 Ollama nomic-embed-text")
            return
        except ImportError:
            pass
        except Exception as e:
            print(f"[嵌入模型] Ollama 连接失败: {e}")

        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            self.embedder = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            self.model_name = "all-MiniLM-L6-v2"
            print("[嵌入模型] 使用 HuggingFace all-MiniLM-L6-v2")
            return
        except ImportError:
            pass
        except Exception as e:
            print(f"[嵌入模型] HuggingFace 加载失败: {e}")

        print("[嵌入模型] 使用简单哈希嵌入（仅供测试）")
        self.embedder = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        将文本列表转为向量

        Args:
            texts: 文本列表

        Returns:
            向量列表
        """
        if self.embedder is None:
            return [self._simple_embed(text) for text in texts]

        try:
            embeddings = self.embedder.embed_documents(texts)
            return embeddings
        except Exception as e:
            print(f"[嵌入模型] embed_documents 失败: {e}，使用简单嵌入")
            return [self._simple_embed(text) for text in texts]

    def embed_query(self, query: str) -> List[float]:
        """
        将单个查询转为向量

        Args:
            query: 查询文本

        Returns:
            向量
        """
        if self.embedder is None:
            return self._simple_embed(query)

        try:
            return self.embedder.embed_query(query)
        except Exception as e:
            print(f"[嵌入模型] embed_query 失败: {e}，使用简单嵌入")
            return self._simple_embed(query)

    def _simple_embed(self, text: str) -> List[float]:
        """
        简单的确定性嵌入（基于MD5哈希）
        兼容性替代方案，确保存入和查询使用相同的向量
        """
        import numpy as np
        hash_bytes = hashlib.md5(text.encode('utf-8')).digest()
        vector = np.array([b / 255.0 for b in hash_bytes * 24])[:384]
        if len(vector) < 384:
            vector = np.pad(vector, (0, 384 - len(vector)), mode='constant')
        return vector.tolist()


class DocumentChunker:
    """文档分块器"""

    def chunk_financial_data(self, data: Dict, category: str = "general") -> List[Dict]:
        """
        将金融数据分块为可检索的文档

        Args:
            data: 原始数据（股票K线、新闻、宏观等）
            category: 数据类别

        Returns:
            分块后的文档列表
        """
        chunks = []

        if category == "stock" and "records" in data:
            symbol = data.get("symbol", "unknown")
            for record in data["records"]:
                text = f"""股票 {symbol} 日期 {record.get('日期')} 开盘 {record.get('开盘')} 收盘 {record.get('收盘')} 
                最高 {record.get('最高')} 最低 {record.get('最低')} 成交量 {record.get('成交量')} 
                成交额 {record.get('成交额')} 涨跌幅 {record.get('涨跌幅')}% 换手率 {record.get('换手率')}%"""

                chunks.append({
                    "text": text,
                    "metadata": {
                        "category": category,
                        "symbol": symbol,
                        "date": record.get('日期', ''),
                        "type": "kline"
                    }
                })

        elif category == "news" and "news" in data:
            symbol = data.get("symbol", "unknown")
            for news in data["news"]:
                text = f"""股票 {symbol} 新闻标题：{news.get('标题')} 发布时间：{news.get('发布时间')} 
                来源：{news.get('来源')} 内容：{news.get('内容', '')[:500]}"""

                chunks.append({
                    "text": text,
                    "metadata": {
                        "category": category,
                        "symbol": symbol,
                        "date": news.get('发布时间', ''),
                        "type": "news"
                    }
                })

        elif category == "macro":
            for key, value in data.items():
                if isinstance(value, list) and value:
                    for item in value[:12]:
                        text = f"""宏观经济指标 {key} 数据：{item}"""
                        chunks.append({
                            "text": text,
                            "metadata": {
                                "category": category,
                                "indicator": key,
                                "type": "macro"
                            }
                        })

        elif category == "strategy" and "name" in data:
            text = f"""量化策略名称：{data.get('name')} 描述：{data.get('description')} 
            参数：{data.get('params')} 回测结果：{data.get('backtest')}"""

            chunks.append({
                "text": text,
                "metadata": {
                    "category": category,
                    "strategy_name": data.get('name', ''),
                    "type": "strategy"
                }
            })

        return chunks
