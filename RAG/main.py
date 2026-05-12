"""
金融量化 RAG 系统 - 主程序
=========================

功能：
1. 通过 AKShare 爬取金融数据
2. 存入向量数据库
3. DeepSeek Agent 智能分析
"""

from rag_engine import FinancialRAG, FinancialAgent
from data_fetcher import AKShareDataFetcher


def main():
    print("=" * 60)
    print("🏦 金融量化 RAG 系统 (DeepSeek Agent)")
    print("=" * 60)
    print()
    print("模式选择:")
    print("  1. Agent 智能对话模式（推荐）")
    print("  2. 菜单操作模式")
    print("  0. 退出")
    print()

    mode = input("请选择模式 (0-2): ").strip()

    if mode == "1":
        agent_mode()
    elif mode == "2":
        menu_mode()
    else:
        print("再见！")


def agent_mode():
    """Agent 智能对话模式"""
    print("\n" + "=" * 60)
    print("🤖 Agent 智能对话模式")
    print("=" * 60)
    print("\n我可以帮你：")
    print("  - 查询股票行情和走势分析")
    print("  - 搜索知识库中的金融文档")
    print("  - 获取市场情绪和宏观经济数据")
    print("  - 股票对比和投资建议")
    print("\n输入 'quit' 或 'exit' 退出")
    print("-" * 60)

    agent = FinancialAgent()
    fetcher = AKShareDataFetcher()

    while True:
        try:
            question = input("\n🧑 你: ").strip()

            if question.lower() in ['quit', 'exit', '退出']:
                print("\n再见！")
                break

            if not question:
                continue

            print("\n🤖 Agent: ", end="", flush=True)
            answer = agent.chat(question)
            print(answer)

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {e}")


def menu_mode():
    """菜单操作模式"""
    print("\n" + "=" * 60)
    print("📋 菜单操作模式")
    print("=" * 60)
    print()
    print("功能菜单:")
    print("  1. 添加股票数据到知识库")
    print("  2. 添加新闻数据到知识库")
    print("  3. 添加宏观数据到知识库")
    print("  4. 添加量化策略到知识库")
    print("  5. 检索问答")
    print("  6. 股票分析")
    print("  7. 股票对比")
    print("  8. 市场情绪分析")
    print("  9. 搜索股票")
    print("  0. 返回上级菜单")
    print()

    rag = FinancialRAG()
    fetcher = AKShareDataFetcher()

    while True:
        choice = input("请选择功能 (0-9): ").strip()

        if choice == "0":
            main()
            break

        elif choice == "1":
            symbol = input("请输入股票代码（如 600519）: ").strip()
            if symbol:
                print(f"\n正在添加 {symbol} 历史数据到知识库...")
                result = rag.add_stock_data(symbol)
                print(f"结果: {result}")

        elif choice == "2":
            symbol = input("请输入股票代码（如 600519）: ").strip()
            days = input("获取最近几天新闻（默认7天）: ").strip() or "7"
            if symbol:
                print(f"\n正在添加 {symbol} 新闻到知识库...")
                result = rag.add_news_data(symbol, int(days))
                print(f"结果: {result}")

        elif choice == "3":
            print("\n正在添加宏观数据到知识库...")
            result = rag.add_macro_data()
            print(f"结果: {result}")

        elif choice == "4":
            print("\n添加量化策略示例:")
            strategy = {
                "name": "双均线策略",
                "description": "使用短期和长期均线的交叉来判断买卖信号。当短期均线上穿长期均线时买入，下穿时卖出。",
                "params": {
                    "short_window": 5,
                    "long_window": 20,
                    "stock": "沪深300成分股"
                },
                "backtest": {
                    "年化收益率": "15.3%",
                    "最大回撤": "8.2%",
                    "夏普比率": "1.45",
                    "胜率": "62%"
                }
            }
            result = rag.add_strategy(strategy)
            print(f"结果: {result}")

        elif choice == "5":
            query = input("\n请输入问题: ").strip()
            if query:
                print("\n正在检索并生成回答...\n")
                answer = rag.query(query)
                print(f"回答:\n{answer}")

        elif choice == "6":
            symbol = input("请输入股票代码（如 600519）: ").strip()
            if symbol:
                print("\n正在进行股票分析...\n")
                answer = rag.get_stock_analysis(symbol)
                print(f"分析报告:\n{answer}")

        elif choice == "7":
            symbols = input("请输入股票代码，多个用逗号分隔（如 600519,000001）: ").strip()
            if symbols:
                symbol_list = [s.strip() for s in symbols.split(",")]
                print("\n正在进行股票对比...\n")
                answer = rag.compare_stocks(symbol_list)
                print(f"对比分析:\n{answer}")

        elif choice == "8":
            print("\n正在分析市场情绪...\n")
            answer = rag.get_market_sentiment()
            print(f"市场情绪分析:\n{answer}")

        elif choice == "9":
            keyword = input("请输入搜索关键词（股票名称或代码）: ").strip()
            if keyword:
                results = fetcher.search_stock_info(keyword)
                print("\n搜索结果:")
                for r in results:
                    print(f"  {r.get('代码')} - {r.get('名称')} | 现价: {r.get('现价')} | 涨跌幅: {r.get('涨跌幅')}")

        else:
            print("无效选择，请重新输入")

        print()


if __name__ == "__main__":
    main()
