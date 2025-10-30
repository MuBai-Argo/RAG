"""
    利用LLM，从文档单元/查询文本中提取关键词
"""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from tqdm import tqdm


def extract_keywords_with_llm(
        docs: List[Document],
        llm,  # LLM实例（如ChatOpenAI、Qwen等）
        top_n: int = 5,  # 每个文档提取的关键词数量
        batch_size: int = 10,  # 批量处理大小（减少LLM调用次数）
        retry: int = 2  # 失败重试次数
) -> List[Document]:
    """
    利用LLM提取文档的关键词，并更新至文档元数据的"keywords"字段中

    参数:
        docs: 待提取关键词的Document列表（valid_docs）
        llm: LLM模型实例（需支持生成式调用，如OpenAI、智谱等）
        top_n: 每个文档提取的关键词数量（默认5个）
        batch_size: 批量处理的文档数（减少API调用次数）
        retry: 提取失败时的重试次数

    返回:
        更新后的Document列表（元数据中新增"keywords"字段）
    """
    if not docs:
        print("⚠️ 输入文档列表为空，无需提取关键词")
        return docs

    # 1. 定义提示词模板（明确要求LLM输出格式）
    output_parser = CommaSeparatedListOutputParser()  # 解析逗号分隔的关键词列表
    format_instructions = output_parser.get_format_instructions()

    prompt = PromptTemplate(
        template="""请从以下文本中提取最能代表核心内容的关键词，严格满足：
1. 数量不超过{top_n}个，**优先提取通信、计算机、人工智能、网络领域的专业术语**（包括专有名词、技术术语、核心概念及缩写，如ITU、5G、边缘计算、区块链、神经网络、3GPP）
2. 缩写术语必须提取（如文本含"ITU"，即使无全称也要提取；含"5G"，直接提取"5G"）
3. 排除通用词汇（如"内容"、"方法"、"介绍"等无领域专属含义的词）
4. 用英文逗号分隔，**仅返回关键词**，不添加解释、编号、引号或任何额外文本
5. 若文本无有效领域术语，返回空列表

【提取示例】
- 文本："ITU发布了5G网络架构的技术规范" → 输出：ITU,5G,网络架构,技术规范
- 文本："边缘计算在物联网中的应用依赖神经网络模型" → 输出：边缘计算,物联网,神经网络模型
- 文本："这部分内容主要介绍了基础概念" → 输出：（空列表）

{format_instructions}

文本内容：{text}
""",
        input_variables=["text", "top_n"],
        partial_variables={"format_instructions": format_instructions}
    )

    # 2. 创建LLM调用链（提示词+LLM+输出解析器）
    chain = prompt | llm | output_parser

    # 3. 批量处理文档
    total_docs = len(docs)
    updated_docs = []
    failed_indices = []  # 记录提取失败的文档索引

    for i in tqdm(range(0, total_docs, batch_size), desc="提取关键词"):
        batch = docs[i:i + batch_size]
        batch_texts = [doc.page_content for doc in batch]
        batch_indices = list(range(i, min(i + batch_size, total_docs)))

        # 逐个处理批次内的文档（避免批量输入格式混乱）
        for idx, text, doc in zip(batch_indices, batch_texts, batch):
            for attempt in range(retry + 1):
                try:
                    # 调用LLM提取关键词
                    keywords = chain.invoke({
                        "text": text,
                        "top_n": top_n
                    })

                    # 清洗关键词（去重、过滤空字符串）
                    keywords = list(filter(None, list(set(keywords))))[:top_n]

                    # 更新文档元数据
                    doc.metadata["keywords"] = keywords
                    updated_docs.append(doc)
                    break  # 成功则退出重试循环

                except Exception as e:
                    if attempt < retry:
                        print(f"⚠️ 文档{idx}提取失败（第{attempt + 1}次重试）：{str(e)}")
                    else:
                        print(f"❌ 文档{idx}最终失败：{str(e)}")
                        failed_indices.append(idx)
                        updated_docs.append(doc)  # 保留原文档，关键词字段为空

    # 4. 输出统计结果
    success_count = total_docs - len(failed_indices)
    print(f"✅ 关键词提取完成：共{total_docs}个文档，成功{success_count}个，失败{len(failed_indices)}个")
    if failed_indices:
        print(f"📝 失败文档索引：{failed_indices}（可手动处理或重新运行）")

    return updated_docs


def extract_tech_keywords_with_llm(
        user_query: str,
        llm,  # LLM实例（如ChatOpenAI、Qwen、智谱等）
        max_keywords: int = 5,  # 最大关键词数量
        min_length: int = 2,  # 关键词最小长度（过滤过短词汇）
        retry: int = 2  # 解析失败时的重试次数
) -> List[str]|None:
    """
    利用LLM从用户查询中提取技术关键词（适配通信、AI、IT等专业领域）

    参数:
        user_query: 用户输入的查询文本（如"5G网络如何解决边缘计算的延迟问题？"）
        llm: LLM模型实例（需支持生成式调用，如ChatOpenAI、Qwen等）
        max_keywords: 最多提取的关键词数量（默认5个）
        min_length: 关键词最小长度（默认2，过滤单字或过短词汇）
        retry: 输出格式错误时的重试次数

    返回:
        去重、过滤后的技术关键词列表（按相关性排序）
    """
    if not user_query.strip():
        return []

    # 1. 定义输出解析器（确保LLM返回逗号分隔的列表）
    output_parser = CommaSeparatedListOutputParser()
    format_instructions = output_parser.get_format_instructions()

    # 2. 定义技术关键词提取提示词（强调领域专业性）
    prompt = PromptTemplate(
        template="""请从以下用户查询中提取**通信领域技术关键词**，严格遵循：
1. 必须优先提取通信行业的专有名词、缩写（如ITU、3GPP、5G——其中ITU是国际电信联盟的缩写，属于核心必提关键词）
2. 即使查询仅包含缩写（如"ITU的定义"），也**必须将该缩写作为关键词提取**（示例：输入"ITU的定义"，输出["ITU"]；输入"3GPP是什么"，输出["3GPP"]）
3. 绝对排除"定义"、"的"、"是什么"等通用词，仅保留技术/行业术语
4. 若查询包含通信领域缩写（如ITU），**禁止返回空列表**；无关键词时才返回空列表
5. 数量不超过{max_keywords}个，按相关性排序，{format_instructions}

用户查询：{user_query}

""",
        input_variables=["user_query", "max_keywords"],
        partial_variables={"format_instructions": format_instructions}
    )

    # 3. 创建LLM调用链（提示词→LLM→解析器）
    chain = prompt | llm | output_parser

    # 4. 调用LLM并处理结果（带重试机制）
    for attempt in range(retry + 1):
        try:
            # 调用LLM提取关键词
            keywords = chain.invoke({
                "user_query": user_query,
                "max_keywords": max_keywords
            })

            # 后处理：去重、过滤过短词汇
            unique_keywords = []
            seen = set()
            for kw in keywords:
                cleaned_kw = kw.strip()
                if (cleaned_kw
                        and cleaned_kw not in seen
                        and len(cleaned_kw) >= min_length):
                    seen.add(cleaned_kw)
                    unique_keywords.append(cleaned_kw)

            return unique_keywords

        except OutputParserException as e:
            # 输出格式错误（如LLM未返回逗号分隔列表），重试
            if attempt < retry:
                print(f"⚠️ 关键词提取格式错误（第{attempt + 1}次重试）：{str(e)}")
            else:
                print(f"❌ 关键词提取失败：{str(e)}")
                return []
        except Exception as e:
            # 其他错误（如API超时）
            print(f"❌ 提取关键词时发生错误：{str(e)}")
            return []