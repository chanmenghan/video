"""
跨境电商 AI 招聘 SaaS 系统 - 主程序
===================================
"""

from recruitment_agent import RecruitmentAgent
from resume_parser import ResumeParser


def main():
    print("=" * 60)
    print("🏢 跨境电商 AI 招聘 SaaS 系统")
    print("=" * 60)
    print()
    print("模式选择:")
    print("  1. AI 智能对话（推荐）")
    print("  2. 简历解析")
    print("  3. 模板搜索")
    print("  0. 退出")
    print()

    mode = input("请选择模式 (0-3): ").strip()

    if mode == "1":
        chat_mode()
    elif mode == "2":
        resume_mode()
    elif mode == "3":
        search_mode()
    else:
        print("再见！")


def chat_mode():
    print("\n" + "=" * 60)
    print("🤖 AI 智能对话模式")
    print("=" * 60)
    print("\n我可以帮你：")
    print("  - 回答跨境电商招聘问题")
    print("  - 提供面试题库和评估标准")
    print("  - 分析候选人简历")
    print("  - 生成面试报告")
    print("\n输入 'quit' 退出")
    print("-" * 60)

    agent = RecruitmentAgent()

    while True:
        try:
            question = input("\n🧑 你: ").strip()

            if question.lower() in ['quit', 'exit', '退出']:
                print("\n再见！")
                break

            if not question:
                continue

            print("\n🤖 AI: ", end="", flush=True)
            answer = agent.chat(question)
            print(answer)

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {e}")


def resume_mode():
    print("\n" + "=" * 60)
    print("📄 简历解析模式")
    print("=" * 60)

    parser = ResumeParser()

    pdf_path = input("\n请输入简历PDF路径（或拖拽文件）: ").strip().strip('"')

    if not pdf_path:
        print("未输入路径")
        return

    try:
        print("\n正在解析简历...")
        result = parser.parse_resume(pdf_path)

        if "error" in result:
            print(f"解析失败: {result['error']}")
            return

        info = result.get("extracted_info", {})

        print("\n" + "=" * 40)
        print("📋 解析结果")
        print("=" * 40)
        print(f"姓名: {info.get('name', '未知')}")
        print(f"电话: {info.get('phone', '未知')}")
        print(f"邮箱: {info.get('email', '未知')}")
        print(f"\n学历:")
        for edu in info.get('education', [])[:2]:
            print(f"  - {edu.get('description', '')}")
        print(f"\n工作经历:")
        for exp in info.get('work_experience', [])[:2]:
            print(f"  - {exp.get('description', '')}")
        print(f"\n技能标签: {', '.join(info.get('skills', [])[:10])}")
        print("=" * 40)

    except Exception as e:
        print(f"解析失败: {e}")


def search_mode():
    print("\n" + "=" * 60)
    print("🔍 模板搜索模式")
    print("=" * 60)

    agent = RecruitmentAgent()

    keywords = {
        "1": "亚马逊运营面试题",
        "2": "TikTok运营面试题",
        "3": "选品专员面试题",
        "4": "能力评估标准",
        "5": "招聘流程"
    }

    print("\n快捷搜索:")
    for k, v in keywords.items():
        print(f"  {k}. {v}")

    choice = input("\n请选择 (1-5) 或直接输入关键词: ").strip()

    if choice in keywords:
        query = keywords[choice]
    else:
        query = choice

    print(f"\n搜索关键词: {query}")
    print("-" * 40)

    results = agent.search_template(query)

    print(f"\n搜索结果:\n{results}")


if __name__ == "__main__":
    main()
