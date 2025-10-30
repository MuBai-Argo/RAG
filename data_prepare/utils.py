import pickle
import numpy as np
import os

from langchain_core.documents import Document

"""load"""
# ----------------------
# 1. 加载 valid_docs（需指定之前存储的.pkl路径）
# ----------------------
def load_valid_docs(load_path):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"❌ valid_docs文件不存在：{load_path}")

    try:
        with open(load_path, "rb") as f:
            valid_docs = pickle.load(f)  # 加载后直接是LangChain Document列表

        # 校验数据有效性（避免加载的是损坏文件）
        assert isinstance(valid_docs, list), "加载的不是列表"
        assert all(isinstance(doc, Document) for doc in valid_docs), "列表中包含非Document对象"

        print(f"✅ valid_docs 加载完成：{load_path}")
        print(f"   包含 {len(valid_docs)} 个Document对象，示例元数据：{valid_docs[0].metadata}")
        return valid_docs
    except Exception as e:
        print(f"❌ valid_docs 加载失败：{str(e)}")
        raise


# ----------------------
# 2. 加载 chunk_embeddings（需指定之前存储的.npy路径）
# ----------------------
def load_chunk_embeddings(load_path):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"❌ 向量文件不存在：{load_path}")

    try:
        # 加载.npy文件，转为Python列表（适配LangChain接口）
        embeddings_np = np.load(load_path)
        chunk_embeddings = embeddings_np.tolist()  # numpy数组→Python列表

        # 校验向量维度（通信场景用BAAI/bge-m3，维度应为1024）
        assert len(chunk_embeddings) > 0, "加载的向量为空"
        # assert len(chunk_embeddings[0]) == 1024, f"向量维度错误（应为1024，实际为{len(chunk_embeddings[0])}）"

        print(f"✅ chunk_embeddings 加载完成：{load_path}")
        print(f"   包含 {len(chunk_embeddings)} 个向量，每个向量{len(chunk_embeddings[0])}维")
        return chunk_embeddings
    except Exception as e:
        print(f"❌ chunk_embeddings 加载失败：{str(e)}")
        raise

"""save"""
# ----------------------
# 2. 存储 valid_docs（LangChain Document列表）
# ----------------------
def save_valid_docs(valid_docs, save_path):
    try:
        with open(save_path, "wb") as f:
            pickle.dump(valid_docs, f)  # 二进制模式存储，保留完整对象结构
        print(f"✅ valid_docs 存储完成：{save_path}")
        print(f"   包含 {len(valid_docs)} 个Document对象")
    except Exception as e:
        print(f"❌ valid_docs 存储失败：{str(e)}")
        raise  # 抛出异常，避免后续流程用错误数据

# ----------------------
# 3. 存储 chunk_embeddings（向量列表）
# ----------------------
def save_chunk_embeddings(chunk_embeddings, save_path):
    try:
        # 转为numpy数组（更高效），再存储为.npy格式
        embeddings_np = np.array(chunk_embeddings, dtype=np.float32)  # float32比float64省一半空间
        np.save(save_path, embeddings_np)
        print(f"✅ chunk_embeddings 存储完成：{save_path}")
        print(f"   向量维度：{embeddings_np.shape}（{embeddings_np.shape[0]}个向量，每个{embeddings_np.shape[1]}维）")
    except Exception as e:
        print(f"❌ chunk_embeddings 存储失败：{str(e)}")
        raise


