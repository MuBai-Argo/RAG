import chromadb

# 关键：用内存模式（persist_directory=None），不依赖任何磁盘目录
client = chromadb.Client()  # 内存模式，无持久化
collection = client.create_collection(name="test_list_in_memory")

try:
    collection.upsert(
        ids=["doc1"],
        metadatas={'metadata':{"keywords": ["5G", "移动通信", "技术特性"]}},  # 列表元数据
        documents=["测试文档内容"],
        embeddings=[[0.1]*1024]  # 模拟嵌入向量
    )
    print("✅ 内存模式插入列表元数据成功！")
    # 验证结果
    res = collection.get(ids=["doc1"])
    print("插入的元数据：", res["metadatas"])
    print("keywords 类型：", type(res["metadatas"][0]["keywords"]))
except Exception as e:
    print("❌ 内存模式失败：", str(e))