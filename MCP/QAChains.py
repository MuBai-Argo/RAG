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
        [f"【来源：{c['metadata']['source']} 页码：{c['metadata']['page']}】\n{c['content']}" for c in contexts])
    message = llm_operation.build_message_for_query(context_text, query)
    return message

def rag_answer(llm_operation, chroma_db, user_query, with_pg=False, top_k=5, **filters):
    # 1. 检索
    if with_pg:
        contexts = search_documents_with_postgre_and_chroma(chroma_db, user_query, top_k, **filters)
    else:
        contexts = search_documents_with_chroma(user_query, top_k)
    if not contexts:
        return {"answer": "未检索到相关文档", "sources": []}
    print(f"从Chroma中检索出的内容如下：{contexts}")
    # 2. 构建消息
    message = build_rag_prompt(llm_operation, user_query, contexts)
    # 3. 调用LLM
    content = llm_operation.query(message)
    # 4. 整理来源信息
    sources = [
        {
            "source": c["metadata"]["source"],
            "page": c["metadata"]["page"],
            "score": c["score"]
        }
        for c in contexts
    ]
    return {"answer":content, "sources":sources}

