"""
构建Chroma操作类，单例模式
"""
import datetime
import os
import shutil

from langchain_chroma import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from tqdm import trange

from MCP.Embeddings import embeddingOperation
from MCP.LLMs import llm_operation
from data_prepare.getKeywords import extract_keywords_with_llm, extract_tech_keywords_with_llm
from data_prepare.utils import load_chunk_embeddings, load_valid_docs, save_valid_docs


class ChromaOperation:
    def __init__(self, CHROMA_DB_PATH=r"D:\Personal_Work\Workspace\RAG\chroma_telecom_db"):
        # 向量库本地存储路径（通信行业专属）
        # 初始化Chroma并插入数据
        self.CHROMA_DB_PATH = CHROMA_DB_PATH
        self.clearDB()
        print(f"📁 向量库路径：{CHROMA_DB_PATH}")

    def loadChromaDB(self, embeddings:OpenAIEmbeddings, collection_name="telecom_knowledge_base"):
        self.embeddings = embeddings
        self.chroma_db = Chroma(
            collection_name = collection_name,  # 集合名（通信知识库）
            embedding_function=self.embeddings,  # 关联Embedding模型（后续检索用）
            # embedding_function=None,  # 关联Embedding模型（后续检索用）
            persist_directory=self.CHROMA_DB_PATH  # 持久化路径（程序退出后数据不丢失）
        )

    def getDB(self):
        return self.chroma_db

    def insert2Chroma(self, docs, chunk_embeddings):
        """
        docs和chunk_embeddings一一对应，chunk_embedding元素是doc.page_content的向量化表现
        :param docs:
        :param chunk_embeddings:
        :return:
        """
        chunk_ids = [doc.metadata["chunk_id"] for doc in docs]
        if 'create_time' in docs[0].metadata.keys():
            for doc in docs:
                doc.metadata['create_time'] = str(doc.metadata['create_time'])
        # for doc in docs:
        #     doc.metadata['keywords'] = str(doc.metadata['keywords'])
        # 批量进行插入
        self.chroma_db.add_texts(
            texts=[doc.page_content for doc in docs],  # 文本片段+元数据（含chunk_id）
            metadatas=[doc.metadata for doc in docs],
            ids=chunk_ids,  # 向量唯一ID（与PostgreSQL关联）
            embeddings=chunk_embeddings  # 预生成的向量（避免Chroma重复调用API）
        )
        vector_count = self.chroma_db._collection.count()
        print(f"✅ Chroma存储完成：{vector_count}个向量（与有效片段数{len(docs)}一致）")

    def clearDB(self):
        # 若路径已存在，先删除旧库（避免新旧数据混合）
        if os.path.exists(self.CHROMA_DB_PATH):
            shutil.rmtree(self.CHROMA_DB_PATH)
            print(f"🗑️ 删除旧向量库：{self.CHROMA_DB_PATH}")

    def toEmbeddingVector(self, docs, batch_size=32):
        """
        将doc中的content数据向量化
        :param docs:
        :return:
        """
        all_embeddings = []
        total_batches = (len(docs) + batch_size - 1) // batch_size  # 计算总批数
        for i in trange(total_batches):
            # 切分当前批次的片段
            start = i * batch_size
            end = min((i + 1) * batch_size, len(docs))
            batch_docs = docs[start:end]
            batch_texts = [doc.page_content for doc in batch_docs]

            try:
                # 调用Embedding API生成向量（LangChain自动处理批量请求）
                batch_embeds = self.embeddings.embed_documents(batch_texts)
                all_embeddings.extend(batch_embeds)
                print(f"✅ 批次{i + 1}/{total_batches}完成：生成{len(batch_embeds)}个向量")

            except Exception as e:
                # 捕获API调用异常（如超时、密钥错误），方便排查
                print(f"❌ 批次{i + 1}失败：{str(e)}")
                # 可选：将失败批次的文本写入日志，后续重试
                with open("embed_failed.txt", "a", encoding="utf-8") as f:
                    f.write(f"批次{i + 1}失败文本：{batch_texts}\n")

        # 校验向量数与有效片段数一致（避免漏生成）
        assert len(all_embeddings) == len(docs), \
            f"向量数（{len(all_embeddings)}）与片段数（{len(docs)}）不匹配！"
        print(f"✅ 向量化全部完成：共生成{len(all_embeddings)}个1024维向量")
        return all_embeddings

    def chroma_search(
            self,
            query: str,
            top_k: int = 5,
            filter: dict = None,
            score_threshold: float = None,
            use_mmr: bool = False,
            mmr_lambda: float = 0.5
    ) -> list:
        """
        在Chroma向量库中检索与查询相关的文档片段

        参数:
            query: 检索查询文本（如"5G技术优势"）
            top_k: 返回最相关的前k个结果（默认5）
            filter: 元数据过滤条件（如{"source": "中国电信5G技术白皮书.md"}）
            score_threshold: 相似度分数阈值（仅返回分数≥该值的结果，范围0~1）
            use_mmr: 是否使用最大边际相关性检索（减少结果冗余）
            mmr_lambda: MMR参数（0~1，值越大越优先相关性，越小越优先多样性）

        返回:
            检索结果列表，每个元素为字典：
            {
                "page_content": 文档片段内容,
                "metadata": 元数据（含source、chunk_id等）,
                "score": 相似度分数（值越小越相似，取决于距离度量）
            }
        """
        if not query.strip():
            raise ValueError("查询文本不能为空！")

        # 1. 生成查询向量（使用与存储时一致的嵌入函数）
        query_embedding = self.embeddings.embed_query(query)

        # 2. 执行检索（根据参数选择检索方式）
        try:
            # 常规相似性检索
            results = self.chroma_db.similarity_search_with_score(
                query=query,
                k=top_k,
                filter=filter,
            )

        except Exception as e:
            raise RuntimeError(f"检索失败：{str(e)}") from e

        # 3. 处理结果（格式化+过滤阈值）
        formatted_results = []
        for doc, score in results:
            # 根据阈值过滤（Chroma默认用L2距离，分数越小越相似）
            if score_threshold is not None and score > score_threshold:
                continue

            formatted_results.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                "score": round(score, 6)  # 保留6位小数
            })

        # 4. 按相似度排序（确保结果有序）
        formatted_results.sort(key=lambda x: x["score"])

        print(f"🔍 检索完成：返回{len(formatted_results)}/{top_k}个相关结果（过滤后）")
        return formatted_results

# 单例模式，模块导入->loadChroma导入embedding后完成初始化

chroma_operation = ChromaOperation()
# chroma_operation.clearDB()
if __name__ == '__main__':
    embeddings = embeddingOperation.loadEmbedding()
    chroma_operation.loadChromaDB(embeddings)
    TEMP_DIR = "./temp_telecom_data"
    os.makedirs(TEMP_DIR, exist_ok=True)  # 不存在则创建目录

    # 文件名含时间戳（如20241001_1530，避免同一批数据覆盖）
    timestamp = datetime.datetime.now().strftime("%Y%m%d")
    VALID_DOCS_PATH = os.path.join(TEMP_DIR, f"valid_docs_{timestamp}.pkl")
    UPDATED_DOCS_PATH = os.path.join(TEMP_DIR, f"updated_docs_{timestamp}.pkl")
    EMBEDDINGS_PATH = os.path.join(TEMP_DIR, f"chunk_embeddings_{timestamp}.npy")

    valid_docs = load_valid_docs(VALID_DOCS_PATH)
    chunk_embeddings = load_chunk_embeddings(EMBEDDINGS_PATH)
    llm = llm_operation.loadLLM()
    # updated_docs = extract_keywords_with_llm(valid_docs, llm)
    updated_docs = load_valid_docs(UPDATED_DOCS_PATH)
    # save_valid_docs(updated_docs, UPDATED_DOCS_PATH)
    print(updated_docs)
    chroma_operation.insert2Chroma(updated_docs, chunk_embeddings)

    #test
    for doc in updated_docs:
        print(doc.metadata["keywords"].__class__)



    # 示例1：基础检索
    user_query = "URLLC相关信息"
    user_keywords = extract_tech_keywords_with_llm(user_query, llm)
    print(user_keywords.__class__)
    basic_results = chroma_operation.chroma_search(
        query=user_query,
        top_k=10,
        filter={
            "keywords":{
                "$in": user_keywords
            }
        } if user_keywords else None
    )
    print("基础检索结果：")
    for i, res in enumerate(basic_results, 1):
        print(f"\n第{i}名（分数：{res['score']}）：")
        print(f"内容：{res['page_content'][:]}...")
        print(f"来源：{res['metadata']['source']}")

    # # 示例2：带过滤条件的检索
    # filtered_results = chroma_operation.chroma_search(
    #     query="引言部分的内容",
    #     top_k=5,
    #     filter={"parent_h2": "1 引言"},  # 只检索h2为"1 引言"的片段
    #     score_threshold=1.2  # 过滤分数>1.2的结果
    # )
    # print(filtered_results)