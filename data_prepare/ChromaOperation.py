"""
    构建Chroma操作类，单例模式
"""
import datetime
import os
import shutil

from langchain_chroma import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from tqdm import trange

from MCP.Embeddings import embeddingOperation, embeddingModel
from MCP.LLMs import llm_operation
from data_prepare.getKeywords import extract_keywords_with_llm, extract_tech_keywords_with_llm
from data_prepare.utils import load_chunk_embeddings, load_valid_docs, save_valid_docs


class ChromaOperation:
    def __init__(self, CHROMA_DB_PATH=r"D:\Personal_Work\Workspace\RAG\chroma_telecom_db"):
        # 向量库本地存储路径（通信行业专属）
        # 初始化Chroma并插入数据
        self.CHROMA_DB_PATH = CHROMA_DB_PATH
        # self.clearDB()
        print(f"📁 向量库路径：{CHROMA_DB_PATH}")

    def loadChromaDB(self, embeddings:OpenAIEmbeddings, collection_name="telecom_knowledge_base"):
        self.embeddings = embeddings
        self.chroma_db = Chroma(
            collection_name = collection_name,  # 集合名（通信知识库）
            embedding_function=self.embeddings,  # 关联Embedding模型（后续检索用）
            # embedding_function=None,  # 关联Embedding模型（后续检索用）
            persist_directory=self.CHROMA_DB_PATH,  # 持久化路径（程序退出后数据不丢失）
            collection_metadata={"hnsw:space": "cosine"}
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
    # 在ChromaOperation类中添加验证方法
    def check_distance_metric(self):
        if not hasattr(self, 'chroma_db'):
            raise ValueError("请先调用loadChromaDB初始化向量库！")

        collection = self.chroma_db._collection
        metric = "未知"

        # 方法1：尝试访问metadata（新版本Chroma常用）
        if hasattr(collection, 'metadata') and collection.metadata is not None:
            metric = collection.metadata.get("hnsw:space", "未知")
        # 方法2：若metadata为空，尝试访问config（旧版本Chroma常用）
        elif hasattr(collection, 'configuration') and collection.configuration is not None:
            metric = collection.configuration.get("hnsw", "未知").get("space", "未知")
        # 方法3：直接访问集合的"space"属性（部分版本的底层实现）
        elif hasattr(collection, 'space'):
            metric = collection.space
        else:
            print("无法通过常规属性获取度量方式，尝试原始API...")
            # 方法4：通过Chroma原生客户端获取（最可靠，需直接操作客户端）
            try:
                from chromadb import HttpClient  # 若本地存储，用PersistentClient
                # 初始化Chroma原生客户端（路径与你的CHROMA_DB_PATH一致）
                client = HttpClient(host='localhost', port=8000)  # 本地文件存储用：PersistentClient(path=self.CHROMA_DB_PATH)
                # 获取集合元数据
                coll = client.get_collection(name=self.chroma_db._collection.name)
                metric = coll.metadata.get("hnsw:space", "未知")
            except Exception as e:
                print(f"通过原生客户端获取失败：{e}")

        # 输出结果
        print(f"当前集合（{collection.count()}个向量）使用的距离度量方式：{metric}")
        if metric == "cosine":
            print("✅ 已使用余弦相似度（符合RAG推荐配置）")
        elif metric == "l2":
            print("⚠️ 当前使用欧氏距离（默认值，需注意文本长度对结果的影响）")
        elif metric == "ip":
            print("⚠️ 当前使用内积（若向量未归一化，结果可能不准确）")
        else:
            print("❌ 未识别的度量方式，请检查集合创建时的配置")


chroma_operation = ChromaOperation()
if __name__ == '__main__':
    # 假设已初始化embeddings（如OpenAIEmbeddings）
    # 加载Chroma数据库
    chroma_operation.loadChromaDB(embeddings=embeddingModel)

    # 验证度量方式
    chroma_operation.check_distance_metric()