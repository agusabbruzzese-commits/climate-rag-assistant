from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from rag import run_rag
from document_service import ingest_uploaded_pdf


# ============================================================
# 1. API CONFIGURATION
# ============================================================

app = FastAPI(
    title="Climate Research Assistant",
    description="Local RAG API for climate and energy documents",
    version="1.0.0"
)


# ============================================================
# 2. REQUEST MODELS
# ============================================================

class QuestionRequest(BaseModel):
    question: str


# ============================================================
# 3. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    """
    Check whether the API is running.
    """

    return {
        "status": "ok",
        "message": "Climate Research Assistant API is running"
    }


# ============================================================
# 4. ASK QUESTION
# ============================================================

@app.post("/ask")
def ask_question(request: QuestionRequest):
    """
    Receive a question and execute the RAG pipeline.
    """

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:

        result = run_rag(request.question)

        return {
            "question": result["question"],
            "answer": result["answer"],
            "sources": [
                {
                    "document": doc["source"],
                    "page": doc["page"],
                    "similarity": doc["score"]
                }
                for doc in result["results"]
            ]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# 5. UPLOAD AND PROCESS PDF
# ============================================================

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF and execute the document ingestion pipeline.

    Pipeline:
    PDF -> Text extraction -> Chunking ->
    Embeddings -> PostgreSQL
    """

    # Validate file extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    try:

        # Read uploaded PDF bytes
        pdf_bytes = await file.read()

        if not pdf_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        # Process document
        result = ingest_uploaded_pdf(
            pdf_bytes=pdf_bytes,
            filename=file.filename
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        await file.close()
