"""
    清理文本内容中的HTML标识和换行导致的错误空格
"""

import re


def cleanHTMLTag(md_path):
    # 读取文件内容（修正原代码中列表嵌套问题）
    with open(md_path, "r", encoding="UTF-8") as f:
        lines = f.readlines()  # 直接获取行列表，而非嵌套列表

    # 将行列表拼接为完整字符串
    clean_lines = "".join(lines)

    # 删除<br>标签（注意字符串不可变，需重新赋值）
    clean_lines = clean_lines.replace("<br>", "")
    clean_lines = clean_lines.replace("<sup>", "")
    clean_lines = clean_lines.replace("</sup>", "")
    clean_lines = clean_lines.replace("**", "")

    # 删除<span id="xxx"></span>标签（使用正则匹配任意id值）
    # 正则说明：<span id=" 匹配开头，.*? 非贪婪匹配任意字符，"></span> 匹配结尾
    clean_lines = re.sub(r'<span id=".*?"></span>', '', clean_lines)
    # 将清理后的内容写回原文件

    return clean_lines  # 返回处理后的内容


def clean_txt(md_path) -> str:
    text = cleanHTMLTag(md_path)
    """修复PDF转MD时，因换行导致的中文词语内空格（如“测试规 范”→“测试规范”）"""
    if not text:
        return ""
    # 正则匹配：两个中文字符之间的单个空格（前后无数字、英文、符号）
    # 匹配规则：([一-龥])\s+([一-龥]) → 中文1 + 1个及以上空格 + 中文2
    # 替换为：中文1+中文2（去除中间空格）
    fixed_text = re.sub(r"([一-龥])\s([一-龥])", r"\1\2", text)
    # 补充：处理“中文+空格+中文+空格+中文”的多段拆分（如“指导方 向 及要求”→“指导方向及要求”）
    # 循环处理直到无匹配（避免单次匹配不彻底）
    while re.search(r"([一-龥])\s([一-龥])", fixed_text):
        fixed_text = re.sub(r"([一-龥])\s([一-龥])", r"\1\2", fixed_text)
    with open(md_path, "w", encoding="UTF-8") as f:
        f.write(fixed_text)
    return fixed_text


