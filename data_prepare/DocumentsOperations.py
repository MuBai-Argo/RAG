import datetime
import pickle
import shutil

from MCP.LLMs import llm_operation, LLMOperation
from data_prepare.getMDDocuments import UniversalMDSplitter
from utils import *
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
import os
from tqdm import tqdm
from langchain_core.documents.base import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# def get_documents_pdf(DOCS_DIR = "../knowledges/pdf/运营商白皮书"):
#     """
#     获取单个文件夹下所有doc
#     :param DOCS_DIR:
#     :return:
#     """
#     all_documents = []
#     doc_type = DOCS_DIR.split("/")[-1]
#     # 遍历目录下的所有文件，按照格式选择加载器
#     for filename in tqdm(os.listdir(DOCS_DIR), desc="加载知识库文档"):
#         file_path = os.path.join(DOCS_DIR, filename)
#         # 1. 处理PDF文件
#         if filename.lower().endswith(".pdf"):
#             try:
#                 loader = PyPDFLoader(file_path)
#                 pdf_docs = loader.load()    # 自动提取页码元数据
#                 # 为PDF文档增加格式元数据
#                 for doc in pdf_docs:
#                     doc.metadata["file_format"] = "PDF"
#                     doc.metadata["source"] = filename # 记录源文件名
#                     doc.metadata["doc_type"] = doc_type
#                 all_documents.extend(pdf_docs)
#                 print(f"✅ 加载PDF：{filename}, 共{len(pdf_docs)}页")
#             except Exception as e:
#                 print(f"❌ 加载PDF失败：{filename}，错误：{str(e)}")
#         # 2. 处理DOCX文件
#         elif filename.lower().endswith(".docx"):
#             try:
#                 loader = Docx2txtLoader(file_path)
#                 docx_docs = loader.load() # DOCX默认按“段落”拆分，无页码（需手动处理）
#                 # 为DOCX文档添加元数据（补充“虚拟页码”和格式）
#                 for idx, doc in enumerate(docx_docs, 1):
#                     doc.metadata["file_format"] = "DOCX"
#                     doc.metadata["source"] = filename
#                     doc.metadata["page"] = idx
#                 all_documents.extend(docx_docs)
#                 print(f"✅ 加载DOCX：{filename}，共{len(docx_docs)}个段落")
#             except Exception as e:
#                 print(f"❌ 加载DOCX失败：{filename}，错误：{str(e)}")
#
#     # 查看总加载结果
#     print(f"\n📊 文档加载完成：共加载{len(all_documents)}个文档片段（PDF页+DOCX段落）")
#     return all_documents

def getDocument(md_path = r"D:\Personal_Work\Workspace\RAG\knowledges\md\运营商白皮书\中国电信5G技术白皮书.md"):
    # 1. 初始化切分器
    splitter = UniversalMDSplitter()

    # 2. 加载并解析MD文件（替换为你的MD文件路径）

    yaml_meta, tokens = splitter.load_and_parse_md(md_path)

    # 3. 切分为语义单元（可调整min_content_length过滤过短内容）
    semantic_units = splitter.split_into_semantic_units(
        yaml_meta=yaml_meta,
        tokens=tokens,
        min_content_length=15  # 过滤长度<15的无意义单元
    )

    return semantic_units

def get_documents_md(DOCS_DIR = "../knowledges/md/运营商白皮书"):
    """
    获取单个文件夹下所有doc
    :param DOCS_DIR:
    :return:
    """
    all_documents = []
    # doc_type = DOCS_DIR.split("/")[-1]
    # 遍历目录下的所有文件，按照格式选择加载器
    for filename in tqdm(os.listdir(DOCS_DIR), desc="加载知识库文档"):
        file_path = os.path.join(DOCS_DIR, filename)
        # 1. 处理PDF文件
        if filename.lower().endswith(".md"):
            try:
                docs = getDocument(file_path)
                all_documents.extend(docs)
                print(f"✅ 加载md：{filename}, 共{len(docs)}段")
            except Exception as e:
                print(f"❌ 加载PDF失败：{filename}，错误：{str(e)}")


    # 查看总加载结果
    print(f"\n📊 文档加载完成：共加载{len(all_documents)}个文档片段（PDF页+DOCX段落）")
    return all_documents



def light_cleaning(documents:list[Document]):
    """
    对文档对象进行统一的清洗（轻量级）
    :param documents:
    :return:
    """
    clean_docs = []
    for doc in documents:
        content = doc.page_content
        # 去除空白字符、重复控股
        content = content.replace("\n", " ").replace("\t", " ").strip()
        content = " ".join(content.split())
        # 过滤超短文本
        if len(content) < 50:
            print(content)
            continue

        doc.page_content = content
        clean_docs.append(doc)

    print(f"清洗后保留 {len(clean_docs)} 个有效文档片段")
    return clean_docs


def get_split_docs(documents):
    # 2. 文本切分（统一参数，也可按格式自定义参数）
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            # 句子结束（优先级最高）
            "。", ".", "！", "!", "？", "?",
            # 分句（中等优先级）
            "；", ";", "，", ",",
            # 空格和换行（兜底）
            "\t", "\n", "", ""
        ],
        chunk_size=500,    # 兼顾PDF的长章节和DOCX的短段落
        chunk_overlap=200,
        length_function=len
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"✂️ 文本切分完成，共 {len(split_docs)} 个向量片段")
    return split_docs

def get_spilt_docs_by_llm_siliconflow(llm_operation:LLMOperation, documents):
    """
    使用 硅基流动 LLM 进行语义切分
    1. 粗切分长文本，避免超出 LLM 上下文
    2. 调用 硅基流动 LLM 按通信技术语义单元切分
    3. 保留元数据
    """
    all_semantic_chunks = []
    # 粗切分器
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n", "\n",# 优先按段落进行切分
            # 句子结束（优先级最高）
            "。", ".", "！", "!", "？", "?",
            # 分句（中等优先级）
            "；", ";", "，", ",",
            # 空格和换行（兜底）
            "\t", "", ""
        ],
        chunk_size=4500,    # 兼顾PDF的长章节和DOCX的短段落
        chunk_overlap=300,
        length_function=len
    )

    pbar = tqdm(total=len(documents))
    pbar.set_description("进行语义拆分:")
    for doc in documents:
        # print(f"当前文档为:{doc}")
        rough_chunks = text_splitter.split_text(doc.page_content)
        # print(f"粗切分结果为{rough_chunks}")
        for i, rough_chunk in enumerate(rough_chunks):
            # print(f"当前粗切分块为:{rough_chunk}")
            messages = llm_operation.build_message_for_split(doc.metadata['source'], rough_chunk)
            content = llm_operation.query(messages)
            # print(f"LLM返回切分结果为{content}")
            print(content)
            chunks = llm_operation.parse_result(content)
            if len(chunks) == 0:
                temp_dict = f'[{{"content": "{rough_chunk}"}}]'
                chunks = llm_operation.parse_result(temp_dict)
            # 得到切分结果，重新进行包装
            for j, chunk in enumerate(chunks):
                new_metadata = {
                    **doc.metadata,
                    "chunk_id": f"{doc.metadata.get('source','unknow')}_{doc.metadata.get('unit_id','0')}_llm_{i}_{j}"
                }
                print(chunk)
                all_semantic_chunks.append(
                        Document(page_content=chunk["content"], metadata=new_metadata)
                )
        pbar.update(1)
    print(f"✂️ 文本切分完成，共 {len(all_semantic_chunks)} 个向量片段")
    return all_semantic_chunks

def filter_invalid_chunks(split_docs):
    """
    二次过滤无效片段，短片段合并到上一个，避免向量化空文本
    :param split_docs: list of Document objects
    :return: list of merged and valid Document objects
    """
    valid_docs = []
    merged_count = 0  # 记录合并了多少个短片段

    for i, doc in enumerate(split_docs):
        content = doc.page_content.strip()

        if len(content) < 50:
            # 不是第一个文档，则合并到上一个
            if i > 0 and valid_docs:
                prev_doc = valid_docs[-1]
                merged_content = prev_doc.page_content + "\n" + content
                # 合并元数据（简单处理，这里只保留第一个的元数据）
                merged_metadata = prev_doc.metadata.copy()
                # 如果需要，也可以在 metadata 里记录合并过的 chunk 数量
                merged_metadata["merged_count"] = merged_metadata.get("merged_count", 0) + 1

                valid_docs[-1] = Document(
                    page_content=merged_content,
                    metadata=merged_metadata
                )
                merged_count += 1
            else:
                # 第一个文档即使短也保留
                valid_docs.append(doc)
        else:
            valid_docs.append(doc)

    print(f"✅ 二次过滤完成：有效片段{len(valid_docs)}个（合并短片段{merged_count}个）")
    return valid_docs


if __name__ == '__main__':
    # ----------------------
    # 1. 定义存储路径（规范命名，避免覆盖）
    # ----------------------
    # 存储目录（建议放在项目根目录下的temp文件夹，便于管理）
    TEMP_DIR = "./temp_telecom_data"
    os.makedirs(TEMP_DIR, exist_ok=True)  # 不存在则创建目录
    # 文件名含时间戳（如20241001_1530，避免同一批数据覆盖）
    timestamp = datetime.datetime.now().strftime("%Y%m%d")
    VALID_DOCS_PATH = os.path.join(TEMP_DIR, f"valid_docs_{timestamp}.pkl")
    EMBEDDINGS_PATH = os.path.join(TEMP_DIR, f"chunk_embeddings_{timestamp}.npy")

    if os.path.exists(VALID_DOCS_PATH):
        os.remove(VALID_DOCS_PATH)

    if os.path.exists(EMBEDDINGS_PATH):
        os.remove(EMBEDDINGS_PATH)

    # 此处需要改写为遍历所有文件夹
    documents = get_documents_md()
    cleaned_docs = light_cleaning(documents)


    split_docs = get_spilt_docs_by_llm_siliconflow(llm_operation, cleaned_docs)
    valid_docs = filter_invalid_chunks(split_docs)
    save_valid_docs(valid_docs, VALID_DOCS_PATH)
    print(split_docs)
    print(valid_docs)