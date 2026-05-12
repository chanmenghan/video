from agent import Agent


def main():
    print("🤖 LangChain 智能体已启动！")
    print("输入 'quit' 或 'exit' 退出程序\n")

    agent = Agent(model_name="deepseek-chat")

    while True:
        try:
            query = input("你: ").strip()
            if query.lower() in ["quit", "exit", "退出"]:
                print("再见！")
                break
            if not query:
                continue

            print("\n思考中...\n")
            response = agent.run(query)
            print(f"助手: {response}\n")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}\n")


if __name__ == "__main__":
    main()