import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

class EmbeddingOperation:
    def loadEmbedding(self):
        # 加载环境变量
        load_dotenv()

        # 配置关键参数（请手动核对这3个值！）
        API_KEY = os.getenv("SILICONFLOW_API_KEY")  # 你的硅基流动API Key
        BASE_URL = os.getenv("SILICONFLOW_API_BASE")
        MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

        # 初始化 Embedding 客户端
        embeddings = OpenAIEmbeddings(
            model=MODEL_NAME,
            api_key=API_KEY,
            base_url=BASE_URL,
            chunk_size=32
        )

        return embeddings

    def getEmbedding(self, embeddings, text:str):
        vector = embeddings.embed_query(text)
        return vector
# 单例模式
embeddingOperation = EmbeddingOperation()
embeddingModel = embeddingOperation.loadEmbedding()