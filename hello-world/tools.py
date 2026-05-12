from langchain_core.tools import tool
from datetime import datetime


@tool
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """获取当前时间，可指定输出格式。"""
    return datetime.now().strftime(format)


@tool
def read_file(file_path: str) -> str:
    """读取文件内容。"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return f"文件未找到: {file_path}"
    except Exception as e:
        return f"读取文件时出错: {str(e)}"


@tool
def write_file(file_path: str, content: str) -> str:
    """写入内容到文件。"""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"成功写入文件: {file_path}"
    except Exception as e:
        return f"写入文件时出错: {str(e)}"


@tool
def list_directory(directory_path: str = ".") -> str:
    """列出目录下的文件和文件夹。"""
    import os
    try:
        items = os.listdir(directory_path)
        result = [f"{'📁' if os.path.isdir(os.path.join(directory_path, item)) else '📄'} {item}" for item in items]
        return "\n".join(result) if result else "目录为空"
    except FileNotFoundError:
        return f"目录未找到: {directory_path}"
    except Exception as e:
        return f"列出目录时出错: {str(e)}"


@tool
def calculate(expression: str) -> str:
    """执行数学计算。"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {str(e)}"


TOOLS = [get_current_time, read_file, write_file, list_directory, calculate]