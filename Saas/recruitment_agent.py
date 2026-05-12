import os
from typing import List, Dict, Optional
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import Tool
from langchain_deepseek import ChatDeepSeek

from vector_store import VectorStore
from resume_parser import ResumeParser
from config import TEMPLATES_PATH, CAPABILITIES_PATH


class RecruitmentAgent:
    def __init__(self):
        self.vector_store = VectorStore()
        self._load_templates_to_vectorstore()

        self.tools = [
            Tool(
                name="search_interview_template",
                func=self.search_template,
                description="搜索面试题库和招聘模板。当用户询问面试题、招聘流程、岗位要求时使用。参数：query(搜索关键词)"
            ),
            Tool(
                name="search_capability_model",
                func=self.search_capability,
                description="搜索能力评估模型和标准。参数：query(搜索关键词)"
            ),
            Tool(
                name="analyze_resume",
                func=self.analyze_resume_text,
                description="分析简历并生成人才画像。参数：resume_text(简历文本)"
            ),
            Tool(
                name="generate_interview_report",
                func=self.generate_report,
                description="生成面试评估报告。参数：params(报告参数)"
            ),
        ]

        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.3,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        ).bind_tools(self.tools)

    def _load_templates_to_vectorstore(self):
        if self.vector_store.count("templates") == 0:
            self._load_interview_templates()

        if self.vector_store.count("capabilities") == 0:
            self._load_capability_model()

    def _load_interview_templates(self):
        templates_file = os.path.join(TEMPLATES_PATH, "interview_templates.md")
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
                        metadatas=[{"type": "interview_template", "category": title}]
                    )

    def _load_capability_model(self):
        capabilities_file = os.path.join(CAPABILITIES_PATH, "capability_model.md")
        if os.path.exists(capabilities_file):
            with open(capabilities_file, "r", encoding="utf-8") as f:
                content = f.read()

            sections = content.split("## ")
            for section in sections[1:]:
                lines = section.split("\n")
                title = lines[0].strip()
                body = "\n".join(lines[1:]).strip()

                if body:
                    self.vector_store.add_documents(
                        texts=[f"{title}\n{body}"],
                        collection_name="capabilities",
                        metadatas=[{"type": "capability_model", "category": title}]
                    )

    def search_template(self, query: str) -> str:
        results = self.vector_store.search(query, "templates", n_results=3)

        if not results:
            return f"未找到关于'{query}'的面试模板"

        output = [f"找到 {len(results)} 条相关模板：\n"]
        for i, r in enumerate(results, 1):
            content = r["content"][:800]
            output.append(f"\n【模板 {i}】\n{content}")

        return "\n".join(output)

    def search_capability(self, query: str) -> str:
        results = self.vector_store.search(query, "capabilities", n_results=3)

        if not results:
            return f"未找到关于'{query}'的能力模型"

        output = [f"找到 {len(results)} 条相关能力标准：\n"]
        for i, r in enumerate(results, 1):
            content = r["content"][:800]
            output.append(f"\n【能力标准 {i}】\n{content}")

        return "\n".join(output)

    def analyze_resume_text(self, resume_text: str) -> str:
        from langchain_deepseek import ChatDeepSeek

        llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0.3,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        )

        prompt = f"""你是一个专业的跨境电商HR，请分析以下简历：

{resume_text}

请提取并评估：
1. 基本信息（姓名、学历、工作年限）
2. 核心技能（特别是跨境电商相关技能）
3. 跨境电商相关经验
4. 能力评估（根据简历内容推断，1-10分）
5. 人才画像总结

格式要求：
- 清晰分区
- 能力项用分数评估（1-10分）
- 给出简要评语"""

        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content

    def generate_report(self, params: Dict) -> str:
        candidate_name = params.get("candidate_name", "未知")
        position = params.get("position", "未知")
        interview_notes = params.get("interview_notes", "")
        scores = params.get("scores", {})

        report = f"""# 面试评估报告

## 候选人信息
- 姓名：{candidate_name}
- 应聘岗位：{position}
- 评估日期：{params.get('date', '未填写')}

## 能力评估结果

| 能力项 | 得分 | 评价 |
|--------|------|------|
| 选品能力 | {scores.get('product_selection', 'N/A')}/10 | {params.get('product_selection_comment', '')} |
| 流量运营 | {scores.get('traffic', 'N/A')}/10 | {params.get('traffic_comment', '')} |
| 数据分析 | {scores.get('data_analysis', 'N/A')}/10 | {params.get('data_analysis_comment', '')} |
| 客户管理 | {scores.get('customer', 'N/A')}/10 | {params.get('customer_comment', '')} |
| 广告投放 | {scores.get('advertising', 'N/A')}/10 | {params.get('advertising_comment', '')} |

## 综合评价

### 优势
{params.get('strengths', '未填写')}

### 不足
{params.get('weaknesses', '未填写')}

### 面试记录
{interview_notes}

## 最终建议
**{params.get('recommendation', '待定')}**

---
评估人：{params.get('interviewer', '未填写')}
"""

        return report

    def chat(self, question: str, resume_context: Dict = None) -> str:
        system_prompt = """你是一个专业的跨境电商招聘顾问，名为"招聘大师"。

你的职责：
1. 回答关于跨境电商岗位招聘的问题
2. 提供面试题库和评估标准
3. 分析候选人简历和能力评估
4. 生成标准化的面试报告

【重要】你必须使用工具来获取信息，绝不能编造数据！

可用工具：
- search_interview_template: 搜索面试题库和招聘模板
- search_capability_model: 搜索能力评估模型
- analyze_resume: 分析简历并生成人才画像
- generate_interview_report: 生成面试评估报告

【简历上下文】
如果用户上传了简历，简历信息会作为上下文提供给你。当用户要求分析简历、生成报告时，直接使用提供的简历信息进行分析。

工作流程：
1. 理解用户问题
2. 如果问题涉及简历分析，使用提供的简历信息
3. 选择合适的工具获取补充信息
4. 综合分析后给出专业回答

【严格禁止】
- 禁止编造面试题或答案
- 禁止编造候选人信息
- 如果找不到相关信息，必须如实告知用户
"""

        user_message = question
        if resume_context and resume_context.get("raw_text"):
            resume_text = resume_context.get("raw_text", "")[:2000]
            parsed_info = resume_context.get("parsed_info", {})
            user_message = f"""{question}

【候选人简历信息】
姓名：{parsed_info.get('name', '未知')}
电话：{parsed_info.get('phone', '未知')}
邮箱：{parsed_info.get('email', '未知')}
技能标签：{', '.join(parsed_info.get('skills', [])[:15])}

简历原文：
{resume_text}
"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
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
