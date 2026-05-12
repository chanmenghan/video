from agent import TimeAgent


def main():
    print("=" * 50)
    print("🕐 LangChain 智能助手")
    print("=" * 50)
    print("示例问题:")
    print("  - 现在几点了?")
    print("  - 东京现在时间是多少?")
    print("  - 北京和纽约的时差是多少?")
    print("  - 获取互联网时间")
    print("  - 我这里天气怎么样?")
    print("  - 上海未来一周天气")
    print("\n输入 'quit' 或 'exit' 退出程序\n")

    agent = TimeAgent(model_name="deepseek-chat")

    while True:
        try:
            query = input("你: ").strip()
            if query.lower() in ["quit", "exit", "退出"]:
                print("再见！")
                break
            if not query:
                continue

            print("\n🔍 思考中...\n")
            response = agent.run(query)
            print(f"助手: {response}\n")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}\n")


if __name__ == "__main__":
    main()