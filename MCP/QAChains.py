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

if __name__ == '__main__':
    chroma_operation.loadChromaDB(embeddingModel)
    chroma_db = chroma_operation.getDB()
    answer = rag_answer(llm_operation=llm_operation, chroma_db= chroma_db, user_query= "请检索ITU与5G之间的关系")
    print(answer)