import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from tools import TOOLS


load_dotenv()


class Agent:
    def __init__(self, model_name: str = "deepseek-chat"):
        self.llm = ChatDeepSeek(
            model=model_name,
            temperature=0.7,
            api_key=os.getenv("DEEPSEEK_API_KEY")
        ).bind_tools(TOOLS)
        self.tools = TOOLS
        self.tool_map = {tool.name: tool for tool in self.tools}

    def run(self, query: str) -> str:
        messages = [
            SystemMessage(content="你是一个智能助手，可以使用工具来回答问题。"),
            HumanMessage(content=query)
        ]

        max_iterations = 10
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            ai_message = self.llm.invoke(messages)

            if not hasattr(ai_message, 'tool_calls') or not ai_message.tool_calls:
                return ai_message.content

            for tool_call in ai_message.tool_calls:
                tool_name = tool_call.get('name')
                tool_args = tool_call.get('args', {})

                if tool_name in self.tool_map:
                    try:
                        tool_result = self.tool_map[tool_name].invoke(tool_args)
                    except Exception as e:
                        tool_result = f"工具执行错误: {str(e)}"

                    messages.append(ai_message)
                    messages.append({
                        "role": "tool",
                        "content": str(tool_result),
                        "tool_call_id": tool_call.get('id', '')
                    })
                else:
                    messages.append(ai_message)
                    messages.append({
                        "role": "tool",
                        "content": f"未知工具: {tool_name}",
                        "tool_call_id": tool_call.get('id', '')
                    })

        return "已达到最大迭代次数"

    def chat(self, query: str) -> str:
        return self.run(query)