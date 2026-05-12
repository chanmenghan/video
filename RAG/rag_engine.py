"""
RAG 检索和问答模块
=================

基于 LangChain DeepSeek 的智能金融分析系统
使用 LCEL 简洁架构
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from vector_store import VectorStore, EmbeddingModel, DocumentChunker
from data_fetcher import AKShareDataFetcher

load_dotenv()


@tool
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """
    搜索金融知识库中的相关文档。

    Args:
        query: 搜索查询文本，例如"茅台走势分析"或"双均线策略"
        top_k: 返回的最相关文档数量，默认5条

    Returns:
        相关文档的文本内容
    """
    try:
        vector_store = VectorStore()
        embedder = EmbeddingModel()
        results = vector_store.search_by_text(query, embedder, top_k=top_k)

        if not results:
            return "知识库中没有找到相关内容。"

        context = []
        for i, doc in enumerate(results, 1):
            context.append(f"【文档{i}】\n{doc['text']}\n")

        return "\n".join(context)
    except Exception as e:
        return f"搜索失败: {str(e)}"


@tool
def get_stock_data(symbol: str) -> str:
    """
    获取股票的实时行情和历史数据。

    Args:
        symbol: 股票代码，例如"600519"表示贵州茅台，"000001"表示平安银行

    Returns:
        股票的实时行情数据
    """
    try:
        fetcher = AKShareDataFetcher()
        realtime = fetcher.get_stock_realtime_quote(symbol)

        if "error" in realtime:
            return f"获取股票数据失败: {realtime['error']}"

        history = fetcher.get_stock_history(symbol, period="daily",
                                            start_date=None, end_date=None)

        result = ["【实时行情】"]
        for k, v in realtime.items():
            if k != "数据时间":
                result.append(f"  {k}: {v}")

        if history and isinstance(history, list) and "error" not in history[0]:
            result.append("\n【最近5日K线】")
            for day in history[-5:]:
                result.append(f"  {day}")

        return "\n".join(result)
    except Exception as e:
        return f"获取股票数据失败: {str(e)}"


@tool
def get_stock_news(symbol: str, days: int = 7) -> str:
    """
    获取股票的最新新闻。

    Args:
        symbol: 股票代码
        days: 获取最近几天的新闻，默认7天

    Returns:
        股票的最新新闻列表
    """
    try:
        fetcher = AKShareDataFetcher()
        news = fetcher.get_stock_news(symbol, days)

        if not news or (isinstance(news, list) and "error" in news[0]):
            return f"暂无{symbol}的新闻数据"

        result = [f"【{symbol} 最近{days}天新闻】"]
        for i, item in enumerate(news[:10], 1):
            result.append(f"\n{i}. {item.get('标题', 'N/A')}")
            result.append(f"   时间: {item.get('发布时间', 'N/A')}")
            result.append(f"   来源: {item.get('来源', 'N/A')}")

        return "\n".join(result)
    except Exception as e:
        return f"获取新闻失败: {str(e)}"


@tool
def get_market_sentiment_tool() -> str:
    """
    获取当前市场情绪指标。

    Returns:
        涨跌停数量、北向资金等市场情绪数据
    """
    try:
        fetcher = AKShareDataFetcher()
        sentiment = fetcher.get_market_sentiment()

        if "error" in sentiment:
            return f"获取市场情绪失败: {sentiment['error']}"

        result = ["【市场情绪指标】"]
        for k, v in sentiment.items():
            result.append(f"  {k}: {v}")

        return "\n".join(result)
    except Exception as e:
        return f"获取市场情绪失败: {str(e)}"


@tool
def get_macro_data() -> str:
    """
    获取宏观经济数据，包括CPI、PPI、M2等。

    Returns:
        最新的宏观经济数据
    """
    try:
        fetcher = AKShareDataFetcher()
        macro = fetcher.get_macro_data()

        if "error" in macro:
            return f"获取宏观数据失败: {macro['error']}"

        result = ["【宏观经济数据】"]
        for indicator, data in macro.items():
            result.append(f"\n{indicator}:")
            if isinstance(data, list) and data:
                for item in data[-3:]:
                    result.append(f"  {item}")

        return "\n".join(result)
    except Exception as e:
        return f"获取宏观数据失败: {str(e)}"


@tool
def search_stock(keyword: str) -> str:
    """
    搜索股票信息。

    Args:
        keyword: 搜索关键词，可以是股票名称或代码

    Returns:
        匹配的股票列表
    """
    try:
        fetcher = AKShareDataFetcher()
        results = fetcher.search_stock_info(keyword)

        if not results or "error" in results[0]:
            return f"未找到与'{keyword}'相关的股票"

        result = [f"【搜索结果: {keyword}】"]
        for stock in results:
            result.append(f"  {stock.get('代码')} - {stock.get('名称')} | 现价: {stock.get('现价')} | 涨跌幅: {stock.get('涨跌幅')}")

        return "\n".join(result)
    except Exception as e:
        return f"搜索失败: {str(e)}"


tools = [
    search_knowledge_base,
    get_stock_data,
    get_stock_news,
    get_market_sentiment_tool,
    get_macro_data,
    search_stock
]


class FinancialAgent:
    """基于 DeepSeek 的金融智能体"""

    def __init__(self):
        self.vector_store = VectorStore()
        self.embedder = EmbeddingModel()
        self.chunker = DocumentChunker()
        self.fetcher = AKShareDataFetcher()

        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.3,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        ).bind_tools(tools)

    def chat(self, question: str) -> str:
        """
        与智能体对话

        Args:
            question: 用户问题

        Returns:
            智能体回答
        """
        system_prompt = """你是一个专业的金融量化分析师，名为"金融大师"。

你的职责：
1. 回答用户关于股票、基金、宏观经济等问题
2. 提供投资策略建议和数据分析
3. 解读市场情绪和趋势

【重要】你必须使用工具来获取实时数据，绝不能编造数据！

可用工具：
- search_knowledge_base: 搜索知识库中的金融文档
- get_stock_data: 获取股票实时行情和历史数据（参数：symbol股票代码如"600519"或"000001"）
- get_stock_news: 获取股票新闻（参数：symbol股票代码，days天数默认7）
- get_market_sentiment_tool: 获取市场情绪（涨跌停、北向资金）
- get_macro_data: 获取宏观经济数据（CPI、PPI、M2）
- search_stock: 搜索股票信息（参数：keyword关键词）

工作流程：
1. 理解用户问题
2. 选择合适的工具获取信息
3. 综合分析后给出专业回答

【严格禁止】
- 禁止编造股票价格、涨跌幅等具体数据
- 禁止编造新闻内容
- 如果工具返回"无数据"或"获取失败"，必须如实告知用户
- 所有具体数据必须来自工具返回结果

回答格式：
- 涉及具体股票时，先用get_stock_data获取行情
- 分析要有数据支撑，标明数据来源
- 末尾加风险提示：以上内容仅供参考，不构成投资建议
"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question)
        ]

        max_iterations = 5
        for i in range(max_iterations):
            response = self.llm.invoke(messages)

            if not response.tool_calls:
                return response.content

            for tool_call in response.tool_calls:
                tool_name = tool_call['name']
                tool_args = tool_call['args']
                tool_id = tool_call['id']

                tool_found = False
                for t in tools:
                    if t.name == tool_name:
                        try:
                            result = t.invoke(tool_args)
                            messages.append(HumanMessage(
                                content=f"Tool {tool_name} result: {result}",
                                tool_call_id=tool_id
                            ))
                            tool_found = True
                        except Exception as e:
                            messages.append(HumanMessage(
                                content=f"Tool {tool_name} 调用失败: {str(e)}",
                                tool_call_id=tool_id
                            ))
                        break

                if not tool_found:
                    messages.append(HumanMessage(
                        content=f"工具 {tool_name} 不存在，请重新选择合适的工具",
                        tool_call_id=tool_id
                    ))

        final_response = self.llm.invoke(messages)
        return final_response.content

    def add_stock_to_knowledge_base(self, symbol: str) -> Dict:
        """添加股票数据到知识库"""
        history = self.fetcher.get_stock_history(symbol)

        if isinstance(history, list) and "error" in history[0]:
            return {"status": "error", "message": history[0]["error"]}

        if not history:
            return {"status": "warning", "message": "暂无历史数据"}

        docs = self.chunker.chunk_financial_data({
            "symbol": symbol,
            "records": history
        }, category="stock")

        embeddings = self.embedder.embed([doc["text"] for doc in docs])

        result = self.vector_store.add_documents(docs, embeddings)

        return {
            "status": result.get("status", "error"),
            "documents_added": result.get("added", 0),
            "documents_skipped": result.get("skipped", 0),
            "symbol": symbol
        }

    def add_news_to_knowledge_base(self, symbol: str, days: int = 7) -> Dict:
        """添加新闻数据到知识库"""
        news = self.fetcher.get_stock_news(symbol, days)

        if isinstance(news, dict) and "error" in news:
            return {"status": "error", "message": news["error"]}

        if not news:
            return {"status": "warning", "message": "暂无新闻数据"}

        docs = self.chunker.chunk_financial_data({
            "symbol": symbol,
            "news": news
        }, category="news")

        embeddings = self.embedder.embed([doc["text"] for doc in docs])

        result = self.vector_store.add_documents(docs, embeddings)

        return {
            "status": result.get("status", "error"),
            "documents_added": result.get("added", 0),
            "documents_skipped": result.get("skipped", 0),
            "symbol": symbol
        }

    def add_macro_to_knowledge_base(self) -> Dict:
        """添加宏观数据到知识库"""
        macro_data = self.fetcher.get_macro_data()

        if "error" in macro_data:
            return {"status": "error", "message": macro_data["error"]}

        docs = self.chunker.chunk_financial_data(macro_data, category="macro")

        embeddings = self.embedder.embed([doc["text"] for doc in docs])

        result = self.vector_store.add_documents(docs, embeddings)

        return {
            "status": result.get("status", "error"),
            "documents_added": result.get("added", 0),
            "documents_skipped": result.get("skipped", 0)
        }


class FinancialRAG:
    """金融量化 RAG 系统"""

    def __init__(self, collection_name: str = "financial_data"):
        self.vector_store = VectorStore(collection_name)
        self.embedder = EmbeddingModel()
        self.chunker = DocumentChunker()
        self.fetcher = AKShareDataFetcher()
        self.agent = FinancialAgent()

        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.7,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )

        self.system_prompt = """你是一个专业的金融量化分析师，擅长股票分析、量化策略开发和投资建议。"""

    def query(self, question: str, top_k: int = 5, category: Optional[str] = None) -> str:
        """使用 Agent 进行问答"""
        return self.agent.chat(question)

    def query_with_realtime_data(self, question: str, symbols: List[str]) -> str:
        """结合实时数据的问答"""
        return self.agent.chat(question)

    def add_stock_data(self, symbol: str) -> Dict:
        """添加股票数据到知识库"""
        return self.agent.add_stock_to_knowledge_base(symbol)

    def add_news_data(self, symbol: str, days: int = 7) -> Dict:
        """添加新闻数据到知识库"""
        return self.agent.add_news_to_knowledge_base(symbol, days)

    def add_macro_data(self) -> Dict:
        """添加宏观数据到知识库"""
        return self.agent.add_macro_to_knowledge_base()

    def add_strategy(self, strategy_data: Dict) -> Dict:
        """添加量化策略到知识库"""
        docs = self.chunker.chunk_financial_data(strategy_data, category="strategy")
        embeddings = self.embedder.embed([doc["text"] for doc in docs])
        result = self.vector_store.add_documents(docs, embeddings)

        return {
            "status": result.get("status", "error"),
            "documents_added": result.get("added", 0),
            "documents_skipped": result.get("skipped", 0),
            "strategy_name": strategy_data.get("name", "unknown")
        }

    def get_stock_analysis(self, symbol: str) -> str:
        """获取股票综合分析"""
        return self.agent.chat(f"请对股票代码 {symbol} 进行全面分析，包括技术面、基本面和市场情绪。")

    def compare_stocks(self, symbols: List[str]) -> str:
        """股票对比分析"""
        symbols_str = ", ".join(symbols)
        return self.agent.chat(f"请对比分析以下股票：{symbols_str}，包括走势、估值、盈利能力等方面。")

    def get_market_sentiment(self) -> str:
        """获取市场情绪"""
        return self.agent.chat("请分析当前市场情绪，包括涨跌停数量、北向资金流向等指标。")
