"""
    从本地获取或者重新生成valid_docs和chunk_embeddings
"""
import datetime
import os

from MCP.Embeddings import embeddingOperation
from MCP.LLMs import llm_operation
from data_prepare.DocumentsOperations import get_documents_md, light_cleaning, get_spilt_docs_by_llm_siliconflow, \
    filter_invalid_chunks
from data_prepare.utils import save_valid_docs, save_chunk_embeddings, load_valid_docs, load_chunk_embeddings

timestamp = datetime.datetime.now().strftime("%Y%m%d")
def getData(TEMP_DIR="./temp_telecom_data",timestamp=datetime.datetime.now().strftime("%Y%m%d"), from_local=True):
    VALID_DOCS_PATH = os.path.join(TEMP_DIR, f"valid_docs_{timestamp}.pkl")
    EMBEDDINGS_PATH = os.path.join(TEMP_DIR, f"chunk_embeddings_{timestamp}.npy")
    if not (os.path.exists(VALID_DOCS_PATH) and os.path.exists(EMBEDDINGS_PATH)):
        from_local = False

    if not from_local:
        if os.path.exists(VALID_DOCS_PATH):
            os.remove(VALID_DOCS_PATH)
        if os.path.exists(EMBEDDINGS_PATH):
            os.remove(EMBEDDINGS_PATH)
        # 获取切分好的文档
        # 此处需要改写为遍历所有文件夹
        documents = get_documents_md()
        cleaned_docs = light_cleaning(documents)
        split_docs = get_spilt_docs_by_llm_siliconflow(llm_operation, cleaned_docs)
        valid_docs = filter_invalid_chunks(split_docs)
        save_valid_docs(valid_docs, VALID_DOCS_PATH)
        chunk_embeddings = embeddingOperation.toEmbeddingVector(valid_docs)
        save_chunk_embeddings(chunk_embeddings, EMBEDDINGS_PATH)
    else:
        valid_docs = load_valid_docs(VALID_DOCS_PATH)
        chunk_embeddings = load_chunk_embeddings(EMBEDDINGS_PATH)
    return valid_docs, chunk_embeddings