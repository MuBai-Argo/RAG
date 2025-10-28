from fastapi import FastAPI, Query
from pydantic import BaseModel

from MCP.LLMs import LLMOperation, llm_operation
from MCP.Embeddings import embeddingOperation
from MCP.QAChains import rag_answer
from MCP.searcher import search_documents_with_chroma
from data_prepare.ChromaOperation import chroma_operation

app = FastAPI(title="通信技术标准智能问答系统")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    doc_type: str | None = None
    source: str | None = None

@app.post("/api/rag-qa")
def rag_qa_endpoint(req: QueryRequest):
    embeddings = embeddingOperation.loadEmbedding()
    chroma_db = chroma_operation.loadChromaDB(embeddings=embeddings)

    # 这里将调用 LangChain RAG
    result = rag_answer(
        chroma_db=chroma_db,
        llm_operation=llm_operation,
        user_query=req.query,
        top_k=req.top_k,
        doc_type=req.doc_type,
        source=req.source
    )
    return {"code": 200, "data": result}

@app.post("/api/search")
def search_endpoint(req: QueryRequest):
    embeddings = embeddingOperation.loadEmbedding()
    chroma_db = chroma_operation.loadChromaDB(embeddings=embeddings)

    results = search_documents_with_chroma(
        chroma_db=chroma_db,
        query=req.query,
        top_k=req.top_k,
        doc_type=req.doc_type,
        source=req.source
    )
    return {"code": 200, "data": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)