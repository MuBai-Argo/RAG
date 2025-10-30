"""
    定义PostgreSQL 连接和基本操作
"""

import psycopg2
from psycopg2.extras import execute_batch

class Pypostgre:
    def __init__(self):
        self.connection = psycopg2.connect(
            host="localhost",
            port=5432,
            database= "telecom_rag_db",
            user="mubai",
            password="Nicht.vergessen"
        )
        self.cursor = self.connection.cursor()
    def getCursor(self):
        return self.cursor
    def getConnection(self):
        return self.connection

    def getMetaList(self, docs):
        """
        获取文档数据的meta信息
        """
        metadata_list = []
        for doc in docs:
            meta = doc.metadata
            content_summary = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            metadata_list.append((
                meta["chunk_id"],
                meta["source"],  # 文档来源（如38211.pdf）
                meta["doc_type"],  # 文档类型（如3GPP标准）
                meta["unit_id"],
                meta["unit_type"],
                meta["parent_h1"],
                meta["parent_h2"],
                meta["parent_h3"],
                meta["parent_h4"],
                meta["parent_h5"],
                meta["create_time"],
                meta["structured_data"],
                meta["content_length"],
                content_summary
            ))
        return metadata_list

    def insertBatch2Telecom(self, docs):
        """
            批量插入文档数据
        """
        data_list = self.getMetaList(docs)
        # 批量插入（避免逐条插入效率低）
        insert_query = """
                       INSERT INTO telecom_doc_metadata (
                           chunk_id, 
                           source_file, 
                           file_format,
                           doc_type, 
                           unit_id,
                           unit_type,
                           parent_h1,                        
                           parent_h2, 
                           parent_h3, 
                           parent_h4, 
                           parent_h5, 
                           create_time,
                           structured_data,
                           content_length,
                           chunk_content)
                           \
                       VALUES (
                                  %s, 
                                  %s, 
                                  'PDF', 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s, 
                                  %s 
                                  )
                       ON CONFLICT (chunk_id) DO NOTHING; -- 重复ID则跳过 \
                       """
        execute_batch(self.cursor, insert_query, data_list)
        self.connection.commit()

        print(f"✅ 成功插入{len(data_list)}条刑事案例到telecom_rag_db")

    def close(self):
        self.cursor.close()
        self.connection.close()

# 单例模式
postgreDatabase = Pypostgre()
