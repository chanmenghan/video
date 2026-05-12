import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from tools import TOOLS


load_dotenv()


class TimeAgent:
    def __init__(self, model_name: str = "deepseek-chat"):
        self.llm = ChatDeepSeek(
            model=model_name,
            temperature=0.7,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        ).bind_tools(TOOLS)

        self.tools = TOOLS
        self.tool_map = {t.name: t for t in self.tools}

        self.system_msg = SystemMessage(
            content="你是一个智能助手，可以查询全球各地的时间和时差信息，以及查询天气。"
        )

    def run(self, query: str) -> str:
        messages = [self.system_msg, HumanMessage(content=query)]

        max_iterations = 10
        for _ in range(max_iterations):
            ai_msg = self.llm.invoke(messages)

            if not hasattr(ai_msg, 'tool_calls') or not ai_msg.tool_calls:
                return ai_msg.content

            messages.append(ai_msg)

            for tool_call in ai_msg.tool_calls:
                tool_name = tool_call.get('name')
                tool_args = tool_call.get('args', {})
                tool_id = tool_call.get('id', '')

                result = self.tool_map[tool_name].invoke(tool_args) if tool_name in self.tool_map else f"未知工具: {tool_name}"

                messages.append({
                    "role": "tool",
                    "content": str(result),
                    "tool_call_id": tool_id
                })

        return "已达到最大迭代次数"

    def chat(self, query: str) -> str:
        return self.run(query)