import os
import hashlib
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document

class VectorStore:
    def __init__(self, persist_directory: str = None):
        if persist_directory is None:
            persist_directory = os.path.join(
                os.path.dirname(__file__), "data", "chroma_db"
            )

        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        self.collections = {
            "templates": self.client.get_or_create_collection(
                name="ad_templates",
                metadata={"description": "洋酒广告文案模板"}
            ),
            "cases": self.client.get_or_create_collection(
                name="brand_cases",
                metadata={"description": "洋酒品牌案例库"}
            ),
            "capabilities": self.client.get_or_create_collection(
                name="capability_model",
                metadata={"description": "能力评估模型"}
            ),
            "resumes": self.client.get_or_create_collection(
                name="resumes",
                metadata={"description": "简历人才库"}
            ),
            "interviews": self.client.get_or_create_collection(
                name="interviews",
                metadata={"description": "面试记录"}
            )
        }

    def _simple_embed(self, text: str) -> List[float]:
        hash_digest = hashlib.md5(text.encode()).digest()
        vector = [float(b) / 255.0 for b in hash_digest]
        while len(vector) < 128:
            vector.extend(vector[:min(len(vector), 128 - len(vector))])
        return vector[:128]

    def add_documents(
        self,
        texts: List[str],
        collection_name: str = "templates",
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ) -> Dict:
        if collection_name not in self.collections:
            raise ValueError(f"Collection {collection_name} not found")

        collection = self.collections[collection_name]

        if ids is None:
            ids = [f"doc_{i}_{hashlib.md5(t.encode()).hexdigest()[:8]}"
                   for i, t in enumerate(texts)]

        if metadatas is None:
            metadatas = [{"source": "manual"} for _ in texts]

        embeddings = [self._simple_embed(text) for text in texts]

        existing_ids = set(collection.get(ids=ids)["ids"])
        new_ids = [id_ for id_ in ids if id_ not in existing_ids]
        new_texts = [texts[i] for i, id_ in enumerate(ids) if id_ not in existing_ids]
        new_metadatas = [metadatas[i] for i, id_ in enumerate(ids) if id_ not in existing_ids]
        new_embeddings = [embeddings[i] for i, id_ in enumerate(ids) if id_ not in existing_ids]

        if new_ids:
            collection.add(
                ids=new_ids,
                documents=new_texts,
                metadatas=new_metadatas,
                embeddings=new_embeddings
            )

        return {
            "status": "success",
            "added": len(new_ids),
            "skipped": len(ids) - len(new_ids),
            "total": len(ids)
        }

    def search(
        self,
        query: str,
        collection_name: str = "templates",
        n_results: int = 5
    ) -> List[Dict]:
        if collection_name not in self.collections:
            raise ValueError(f"Collection {collection_name} not found")

        collection = self.collections[collection_name]
        query_embedding = self._simple_embed(query)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        docs = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                docs.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0
                })

        return docs

    def get_by_id(self, id_: str, collection_name: str = "templates") -> Optional[Dict]:
        if collection_name not in self.collections:
            raise ValueError(f"Collection {collection_name} not found")

        collection = self.collections[collection_name]
        result = collection.get(ids=[id_])

        if result["documents"]:
            return {
                "id": id_,
                "content": result["documents"][0],
                "metadata": result["metadatas"][0] if result["metadatas"] else {}
            }
        return None

    def count(self, collection_name: str = "templates") -> int:
        if collection_name not in self.collections:
            return 0
        return self.collections[collection_name].count()

    def delete(self, ids: List[str], collection_name: str = "templates") -> bool:
        if collection_name not in self.collections:
            return False
        self.collections[collection_name].delete(ids=ids)
        return True

    def clear_collection(self, collection_name: str) -> bool:
        if collection_name in self.collections:
            self.client.delete_collection(name=collection_name)
            self.collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name
            )
            return True
        return False
