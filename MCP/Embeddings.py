"""
    定义硅基流动的Embedding模型
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from tqdm import trange


class EmbeddingOperation:
    def __init__(self):
        # 加载环境变量
        load_dotenv()

        # 配置关键参数（请手动核对这3个值！）
        API_KEY = os.getenv("SILICONFLOW_API_KEY")  # 你的硅基流动API Key
        BASE_URL = os.getenv("SILICONFLOW_API_BASE")
        MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

        # 初始化 Embedding 客户端
        self.embeddings = OpenAIEmbeddings(
            model=MODEL_NAME,
            api_key=API_KEY,
            base_url=BASE_URL,
            chunk_size=32
        )
    def loadEmbedding(self):
        return self.embeddings

    def getEmbedding(self, text:str):
        vector = self.embeddings.embed_query(text)
        return vector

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
# 单例模式
embeddingOperation = EmbeddingOperation()
embeddingModel = embeddingOperation.loadEmbedding()