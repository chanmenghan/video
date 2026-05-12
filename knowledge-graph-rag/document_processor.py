import re
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: str
    content: str
    metadata: Dict[str, Any]


class DocumentPreprocessor:
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n+', '\n', text)
        return text.strip()

    def split_by_sentences(self, text: str) -> List[str]:
        sentence_endings = r'[。！？\.!?]+'
        sentences = re.split(sentence_endings, text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk_text(self, text: str, doc_id: str = "doc") -> List[TextChunk]:
        cleaned_text = self.clean_text(text)
        chunks = []
        words = cleaned_text.split()

        if len(words) <= self.chunk_size:
            chunk = TextChunk(
                chunk_id=f"{doc_id}_chunk_0",
                content=cleaned_text,
                metadata={"doc_id": doc_id, "word_count": len(words)}
            )
            chunks.append(chunk)
            return chunks

        current_pos = 0
        chunk_num = 0

        while current_pos < len(words):
            end_pos = min(current_pos + self.chunk_size, len(words))
            chunk_words = words[current_pos:end_pos]
            chunk_content = ' '.join(chunk_words)

            chunk = TextChunk(
                chunk_id=f"{doc_id}_chunk_{chunk_num}",
                content=chunk_content,
                metadata={
                    "doc_id": doc_id,
                    "word_count": len(chunk_words),
                    "position": current_pos
                }
            )
            chunks.append(chunk)

            current_pos = end_pos - self.overlap if end_pos < len(words) else end_pos
            chunk_num += 1

        return chunks

    def process_document(self, text: str, doc_id: str = "doc") -> List[TextChunk]:
        return self.chunk_text(text, doc_id)

    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        stop_words = {'的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '么'}
        words = re.findall(r'\w+', text.lower())
        word_freq = {}
        for word in words:
            if word not in stop_words and len(word) > 1:
                word_freq[word] = word_freq.get(word, 0) + 1

        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:max_keywords]]