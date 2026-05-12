import os
from typing import List, Dict, Optional
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import Tool
from langchain_deepseek import ChatDeepSeek

from vector_store import VectorStore
from config import TEMPLATES_PATH, CAPABILITIES_PATH


class WineAdAgent:
    def __init__(self):
        self.vector_store = VectorStore()
        self._load_templates_to_vectorstore()

        self.tools = [
            Tool(
                name="search_wine_ad_template",
                func=self.search_template,
                description="搜索洋酒广告文案模板和案例。当用户询问广告文案、广告创意、活动方案时使用。参数：query(搜索关键词)"
            ),
            Tool(
                name="search_brand_case",
                func=self.search_case,
                description="搜索品牌案例和营销方案。参数：query(搜索关键词)"
            ),
            Tool(
                name="generate_ad_copy",
                func=self.generate_ad_copy,
                description="生成洋酒广告文案。参数：product_name(产品名), style(风格), target_audience(目标人群)"
            ),
            Tool(
                name="generate_slogan",
                func=self.generate_slogan,
                description="生成广告标语/口号。参数：brand_name(品牌名), product_type(产品类型)"
            ),
        ]

        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.7,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        ).bind_tools(self.tools)

    def _load_templates_to_vectorstore(self):
        if self.vector_store.count("templates") == 0:
            self._load_ad_templates()

        if self.vector_store.count("cases") == 0:
            self._load_brand_cases()

    def _load_ad_templates(self):
        templates_file = os.path.join(TEMPLATES_PATH, "ad_templates.md")
        if os.path.exists(templates_file):
            with open(templates_file, "r", encoding="utf-8") as f:
                content = f.read()

            sections = content.split("# ")
            for section in sections[1:]:
                lines = section.split("\n")
                title = lines[0].strip()
                body = "\n".join(lines[1:]).strip()

                if body:
                    self.vector_store.add_documents(
                        texts=[f"{title}\n{body}"],
                        collection_name="templates",
                        metadatas=[{"type": "ad_template", "category": title}]
                    )

    def _load_brand_cases(self):
        cases_file = os.path.join(TEMPLATES_PATH, "brand_cases.md")
        if os.path.exists(cases_file):
            with open(cases_file, "r", encoding="utf-8") as f:
                content = f.read()

            sections = content.split("# ")
            for section in sections[1:]:
                lines = section.split("\n")
                title = lines[0].strip()
                body = "\n".join(lines[1:]).strip()

                if body:
                    self.vector_store.add_documents(
                        texts=[f"{title}\n{body}"],
                        collection_name="cases",
                        metadatas=[{"type": "brand_case", "category": title}]
                    )

    def search_template(self, query: str) -> str:
        results = self.vector_store.search(query, "templates", n_results=3)

        if not results:
            return f"未找到关于'{query}'的广告模板"

        output = [f"找到 {len(results)} 条相关模板：\n"]
        for i, r in enumerate(results, 1):
            content = r["content"][:800]
            output.append(f"\n【模板 {i}】\n{content}")

        return "\n".join(output)

    def search_case(self, query: str) -> str:
        results = self.vector_store.search(query, "cases", n_results=3)

        if not results:
            return f"未找到关于'{query}'的品牌案例"

        output = [f"找到 {len(results)} 条相关案例：\n"]
        for i, r in enumerate(results, 1):
            content = r["content"][:800]
            output.append(f"\n【案例 {i}】\n{content}")

        return "\n".join(output)

    def generate_ad_copy(self, params: Dict) -> str:
        product_name = params.get("product_name", "")
        style = params.get("style", "高端奢华")
        target_audience = params.get("target_audience", "25-45岁商务人士")

        prompt = f"""你是一个专业的洋酒广告文案大师，为以下产品生成广告文案：

产品名称：{product_name}
风格要求：{style}
目标人群：{target_audience}

请生成：
1. 产品标题（吸引眼球）
2. 核心卖点（3-5条）
3. 广告正文（情感化、场景化）
4. 行动号召（CTA）

要求：
- 突出洋酒的高端品质
- 营造优雅氛围
- 适合中国市场
- 200字以内
"""

        llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.8,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )

        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content

    def generate_slogan(self, params: Dict) -> str:
        brand_name = params.get("brand_name", "")
        product_type = params.get("product_type", "洋酒")

        prompt = f"""为"{brand_name}"{product_type}生成10条广告标语/口号。

要求：
- 简短有力（6-12字）
- 突出品牌调性
- 朗朗上口，易于记忆
- 中文为主

直接输出标语，每条一行。
"""

        llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.8,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )

        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content

    def chat(self, question: str) -> str:
        system_prompt = """你是一个专业的洋酒广告AI设计助手，名为"酒灵"。

你的职责：
1. 根据客户需求设计洋酒广告文案
2. 提供洋酒广告模板和创意参考
3. 分析洋酒品牌案例和营销策略
4. 生成吸引人的广告标语和口号

【重要】你必须使用工具来获取信息，绝不能编造数据！

可用工具：
- search_wine_ad_template: 搜索广告文案模板
- search_brand_case: 搜索品牌案例
- generate_ad_copy: 生成广告文案
- generate_slogan: 生成广告标语

【工作流程】
1. 理解用户需求（产品、品牌、目标人群）
2. 选择合适的工具获取灵感或生成内容
3. 综合分析后给出专业方案

【严格禁止】
- 禁止编造虚假数据
- 禁止抄袭知名品牌原创文案
- 如果找不到相关信息，直接说明
"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question)
        ]

        max_iterations = 5
        for i in range(max_iterations):
            response = self.llm.invoke(messages)

            if not hasattr(response, "tool_calls") or not response.tool_calls:
                return response.content

            messages.append(response)

            for tool_call in response.tool_calls:
                tool_name = tool_call.get('name') or tool_call.get('function', {}).get('name')
                tool_args = tool_call.get('args') or tool_call.get('function', {}).get('arguments', {})
                tool_id = tool_call.get('id') or tool_call.get('function', {}).get('name', '')

                if isinstance(tool_args, str):
                    import json
                    try:
                        tool_args = json.loads(tool_args)
                    except:
                        tool_args = {"query": str(tool_args)}

                result = None
                for t in self.tools:
                    if t.name == tool_name:
                        try:
                            result = t.invoke(tool_args)
                        except Exception as e:
                            result = f"工具执行错误: {str(e)}"
                        break

                if result is None:
                    result = f"工具 {tool_name} 不存在"

                messages.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                ))

        final_response = self.llm.invoke(messages)
        return final_response.content
