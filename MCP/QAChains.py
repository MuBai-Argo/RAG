"""
    定义问答链
"""
import json

from MCP.Embeddings import embeddingModel
from MCP.LLMs import llm_operation
from MCP.searcher import *
from data_prepare.ChromaOperation import chroma_operation


def build_rag_prompt(llm_operation, query, contexts):
    """
     构建通信技术领域专用 Prompt

    :param query:
    :param context:
    :return:
    """
    context_text = "\n\n".join(
        [
            f"【来源：{c['metadata']['source']} 层级：{c['metadata']['parent_h1']} - {c['metadata']['parent_h2']} - {c['metadata']['parent_h4']}】\n{c['content']}"
            for c in contexts]
    )
    message = llm_operation.build_message_for_query(context_text, query)
    return message

def rag_answer(llm_operation, chroma_db, user_query, with_pg=False, top_k=5, **filters):
    # 1. 检索
    if with_pg:
        contexts = search_documents_with_postgre_and_chroma(chroma_db, user_query, top_k, **filters)
    else:
        contexts = search_documents_with_chroma(chroma_db=chroma_db,query=user_query, top_k=top_k)
    if not contexts:
        return {"answer": "未检索到相关文档", "sources": []}
    formatted_json_str = json.dumps(
        contexts,
        indent=2,  # 缩进空格数（2或4常用），控制格式化后的缩进
        ensure_ascii=False  # 保留非ASCII字符（如中文），避免被转义为Unicode编码
    )
    print(f"从Chroma中检索出的内容如下：{formatted_json_str}")
    print(f"从Chroma中检索出的内容如下：")
    lines = [i['content'] for i in contexts]
    for line in lines:
        print(line)
    # 2. 构建消息
    message = build_rag_prompt(llm_operation, user_query, contexts)
    # 3. 调用LLM
    content = llm_operation.query(message)
    # 4. 整理来源信息
    sources = [
        {
            "source": c["metadata"]["source"],
            "hierarchy": f"{c['metadata']['parent_h1']} - {c['metadata']['parent_h2']} - {c['metadata']['parent_h4']}",
            # 保留到parent_h4的层级路径
            "score": c["score"]
        }
        for c in contexts
    ]

    return {"answer":content, "sources":sources}






"""
余弦相似度取值	向量方向关系	RAG 场景语义解读	示例（通信行业）
= 1	方向完全一致	语义完全相同（如相同的技术定义）	“5G NR 帧结构” 与 “5G 新无线帧结构”
(0.7, 1)	方向高度相似	语义高度相关（核心信息一致）	“5G 速率优势” 与 “5G 峰值速率特性”
(0.3, 0.7)	方向部分相似	语义部分相关（有共同关联点）	“5G 网络架构” 与 “5G 核心网功能”
≈ 0	方向垂直（无关联）	语义无相关性（属于不同领域）	“5G 技术” 与 “计算机硬件维修”
(-1, 0)	方向部分相反	语义存在对立（极少出现在文本中）	“5G 网络覆盖优势” 与 “5G 覆盖缺陷”
= -1	方向完全相反	语义完全对立（几乎不会出现）	无典型文本示例
"""
if __name__ == '__main__':
    chroma_operation.loadChromaDB(embeddingModel)
    chroma_db = chroma_operation.getDB()
    query = "ITU为5G定义了什么应用场景？"
    # query = "5G系统需要支持哪些定制化组合？"
    answer = rag_answer(llm_operation=llm_operation, chroma_db= chroma_db, user_query= query, top_k=20)
    print(answer)