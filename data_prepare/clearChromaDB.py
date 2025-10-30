import os
import shutil


def clearDB(CHROMA_DB_PATH=r"D:\Personal_Work\Workspace\RAG\chroma_telecom_db"):
    # 若路径已存在，先删除旧库（避免新旧数据混合）
    if os.path.exists(CHROMA_DB_PATH):
        shutil.rmtree(CHROMA_DB_PATH)
        print(f"🗑️ 删除旧向量库：{CHROMA_DB_PATH}")
if __name__ == '__main__':
    clearDB()