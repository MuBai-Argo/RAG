"""
构建检索模块
    已经有了 Chroma + PostgreSQL，现在需要写一个检索器，支持：
    语义检索（向量相似度）
    元数据过滤（如只查 3GPP 文档、只查某个文件）
    结果优化（去重、排序、打分）
"""


def search_documents_with_chroma(chroma_db, query, top_k=5, doc_type=None, source=None):
    """
    语义检索+元数据过滤
    :param query:
    :param top_k:
    :param doc_type:
    :param source:
    :return:
    """
    print(f"查看库里有多少条记录:{chroma_db._collection.count()}")
    filter_conditions = []
    if doc_type:
        filter_conditions.append({"doc_type": {"$eq": doc_type}})  # 用 $eq 做等值匹配
    if source:
        filter_conditions.append({"source": {"$eq": source}})

    # 3. 确定最终过滤条件（多条件用 $and 组合，无则为 None）
    filter_condition = None
    if filter_conditions:
        if len(filter_conditions) == 1:
            filter_condition = filter_conditions[0]
        else:
            filter_condition = {"$and": filter_conditions}  # 多条件用 $and 组合

    # 4. 执行向量检索
    results = chroma_db.similarity_search_with_score(
        query=query,
        k=top_k,
        filter=filter_condition
    )
    # 格式化输出
    formatted = []
    for doc, score in results:
        formatted.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": round(score, 4)
        })
    return formatted


def get_chunk_ids_from_pg(postgre, filters=None):
    """
    通过 PostgreSQL 做复杂过滤，返回符合条件的 chunk_id 列表
    filters 示例: {"doc_type": "3GPP标准", "source": "TS38211.pdf"}
    :param filters:
    :return:
    """
    connection = postgre.getConnection()
    cur = postgre.getCursor()
    query = "SELECT chunk_id FROM telecom_doc_metadata WHERE 1=1"
    params = []
    if filters:
        for key, value in filters.items():
            if key == "source":
                query += f" AND source_file LIKE %s"
                params.append(f"%{value}%")
            else:
                query += f" AND {key} = %s"
                params.append(value)
    cur.execute(query, params)
    chunk_ids = [row[0] for row in cur.fetchall()]
    cur.close()
    connection.close()
    return chunk_ids


# ====== 双模式检索器 ======
def search_documents_with_postgre_and_chroma(chroma_db, query, top_k=5, filters=None):
    """
    检索文档
    filters: dict, 元数据过滤条件
    """
    # 1. PostgreSQL 复杂过滤
    chunk_ids = get_chunk_ids_from_pg(filters)
    if not chunk_ids:
        return []
    # 2. Chroma 向量检索（限制 chunk_id）
    chroma_filter = {"chunk_id": {"$in": chunk_ids}}
    results = chroma_db.similarity_search_with_score(
        query=query,
        k=top_k,
        filter=chroma_filter
    )
    # 格式化结果
    formatted = []
    for doc, score in results:
        formatted.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": round(score, 4)
        })
    return formatted

