from collections.abc import Callable
from pathlib import Path
from typing import Any
import uuid

# Import the FastAPI class and upload/static/response helpers from the fastapi package
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.document_processor import chunk_documents, extract_text_from_pdf
from app.llm import (
    LLMServiceError,
    generate_diagnostic_followup_guidance,
    generate_troubleshooting_guidance,
)
from app.retriever import retrieve_relevant_chunks

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
READ_CHUNK_SIZE = 64 * 1024  # 64 KB
MAX_INCIDENT_ID_LENGTH = 100
MAX_DESCRIPTION_LENGTH = 5000
MAX_DIAGNOSTIC_OUTPUT_LENGTH = 20000
MAX_COMMAND_CONTEXT_LENGTH = 500
MAX_PREVIOUS_GUIDANCE_LENGTH = 4000
MAX_TOP_K = 10
MAX_DIAGNOSTIC_RETRIEVAL_CHARS = 2000
ALLOWED_PDF_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "",
}

# In-memory storage for processed SOP documents and chunks (used by retrieval/resolution)
UPLOADED_DOCUMENTS: dict[str, dict[str, Any]] = {}
SOP_CHUNKS: list[dict[str, int | str]] = []

# Create the FastAPI application instance with a descriptive title and version
app = FastAPI(
    title="AI Incident Resolution Assistant",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# Define a GET endpoint at the root URL ("/") to serve the web workspace
@app.get("/", include_in_schema=False)
def read_root() -> FileResponse:
    """Serve the AI Troubleshooting Workspace frontend."""
    return FileResponse(STATIC_DIR / "index.html")


# Define a GET endpoint at "/health" for basic service health checks
@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status for monitoring and liveness checks."""
    # Return a JSON response confirming the service is healthy
    return {
        "status": "healthy",
        "service": "ai-incident-resolution-assistant",
    }


def _sanitize_display_filename(raw_filename: str | None) -> str:
    """Return a safe single-segment display filename stripped of directory components."""
    if not raw_filename:
        return "uploaded.pdf"
    cleaned = raw_filename.replace("\\", "/").split("/")[-1].strip()
    return cleaned or "uploaded.pdf"


@app.post("/upload-sop", status_code=status.HTTP_201_CREATED)
async def upload_sop(file: UploadFile = File(...)) -> dict[str, int | str]:
    """Upload, validate, extract, chunk, and store an SOP PDF document in memory."""
    display_filename = _sanitize_display_filename(file.filename)
    if not display_filename.lower().endswith(".pdf"):
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_PDF_CONTENT_TYPES:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid content type. Only PDF files are accepted.",
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    document_id = uuid.uuid4().hex
    target_path = UPLOADS_DIR / f"{document_id}.pdf"
    processing_succeeded = False

    try:
        total_bytes = 0
        first_chunk = True

        with target_path.open("wb") as out_file:
            while True:
                chunk = await file.read(READ_CHUNK_SIZE)
                if not chunk:
                    break

                if first_chunk:
                    first_chunk = False
                    if not chunk.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"%PDF-"):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Uploaded file is not a valid PDF document.",
                        )

                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="Uploaded file exceeds the 5 MB size limit.",
                    )

                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        try:
            pages = extract_text_from_pdf(str(target_path))
            chunks = chunk_documents(pages)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a readable PDF document.",
            ) from exc

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF contains no extractable text.",
            )

        next_chunk_id = len(SOP_CHUNKS) + 1
        prepared_chunks: list[dict[str, int | str]] = []
        for offset, chunk_data in enumerate(chunks):
            chunk_text = chunk_data.get("text")
            if not isinstance(chunk_text, str) or not chunk_text.strip():
                raise ValueError("Prepared chunk has empty text.")
            prepared_chunks.append(
                {
                    "chunk_id": next_chunk_id + offset,
                    "document_id": document_id,
                    "filename": display_filename,
                    "page": int(chunk_data["page"]),
                    "text": chunk_text,
                }
            )

        document_metadata: dict[str, Any] = {
            "document_id": document_id,
            "filename": display_filename,
            "stored_filename": target_path.name,
            "pages": len(pages),
            "chunks": len(prepared_chunks),
        }

        SOP_CHUNKS.extend(prepared_chunks)
        UPLOADED_DOCUMENTS[document_id] = document_metadata
        processing_succeeded = True

        return {
            "document_id": document_id,
            "filename": display_filename,
            "pages": len(pages),
            "chunks": len(prepared_chunks),
            "status": "uploaded",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store or process the uploaded PDF.",
        ) from exc
    finally:
        await file.close()
        if not processing_succeeded and target_path.exists():
            target_path.unlink(missing_ok=True)


def _validate_non_blank_text(value: str, field_name: str) -> str:
    """Strip surrounding whitespace and reject blank strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    return cleaned


def _normalize_optional_text(value: str | None) -> str | None:
    """Strip optional string values and collapse whitespace-only inputs to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _validate_strict_top_k(value: Any) -> Any:
    """Ensure top_k is provided as an integer rather than a bool, float, or string."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("top_k must be a positive integer.")
    return value


class ResolveRequest(BaseModel):
    """Request payload for incident resolution against uploaded SOPs."""

    incident_id: str | None = Field(
        default=None,
        max_length=MAX_INCIDENT_ID_LENGTH,
        description="Optional external incident identifier.",
    )
    description: str = Field(
        ...,
        max_length=MAX_DESCRIPTION_LENGTH,
        description="Non-empty incident description used to search SOP chunks.",
    )
    top_k: int = Field(
        default=3,
        gt=0,
        le=MAX_TOP_K,
        description="Maximum number of relevant SOP chunks to retrieve.",
    )

    @field_validator("incident_id")
    @classmethod
    def normalize_incident_id(cls, value: str | None) -> str | None:
        """Normalize optional incident_id by stripping whitespace."""
        return _normalize_optional_text(value)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        """Ensure incident description is not blank whitespace."""
        return _validate_non_blank_text(value, "description")

    @field_validator("top_k", mode="before")
    @classmethod
    def validate_top_k_type(cls, value: Any) -> Any:
        """Ensure top_k is provided as an integer rather than a bool, float, or string."""
        return _validate_strict_top_k(value)


class DiagnosticAnalysisRequest(BaseModel):
    """Request payload for follow-up analysis of manually collected diagnostic output."""

    incident_id: str | None = Field(
        default=None,
        max_length=MAX_INCIDENT_ID_LENGTH,
        description="Optional external incident identifier associated with the investigation.",
    )
    description: str = Field(
        ...,
        max_length=MAX_DESCRIPTION_LENGTH,
        description="Original incident description providing investigation context.",
    )
    diagnostic_output: str = Field(
        ...,
        max_length=MAX_DIAGNOSTIC_OUTPUT_LENGTH,
        description="Manually collected command or log output treated strictly as untrusted data.",
    )
    command_context: str | None = Field(
        default=None,
        max_length=MAX_COMMAND_CONTEXT_LENGTH,
        description="Optional label describing the read-only check run by the engineer.",
    )
    previous_guidance: str | None = Field(
        default=None,
        max_length=MAX_PREVIOUS_GUIDANCE_LENGTH,
        description="Optional prior guidance summary for follow-up continuity.",
    )
    top_k: int = Field(
        default=3,
        gt=0,
        le=MAX_TOP_K,
        description="Maximum number of relevant SOP chunks to retrieve.",
    )

    @field_validator("incident_id", "command_context", "previous_guidance")
    @classmethod
    def normalize_optional_fields(cls, value: str | None) -> str | None:
        """Normalize optional text fields by stripping whitespace."""
        return _normalize_optional_text(value)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        """Ensure original incident description is not blank whitespace."""
        return _validate_non_blank_text(value, "description")

    @field_validator("diagnostic_output")
    @classmethod
    def validate_diagnostic_output(cls, value: str) -> str:
        """Ensure pasted diagnostic output is not blank whitespace."""
        return _validate_non_blank_text(value, "diagnostic_output")

    @field_validator("top_k", mode="before")
    @classmethod
    def validate_top_k_type(cls, value: Any) -> Any:
        """Ensure top_k is provided as an integer rather than a bool, float, or string."""
        return _validate_strict_top_k(value)


class ResolvedSource(BaseModel):
    """Retrieved SOP chunk and metadata supporting an incident resolution query."""

    document_id: str
    filename: str
    page: int
    chunk_id: int
    similarity_score: float
    text: str


class ResolveResponse(BaseModel):
    """Response returned by the incident-resolution endpoint."""

    incident_id: str | None = None
    status: str
    message: str
    guidance: str | None = None
    sources: list[ResolvedSource]


class DiagnosticAnalysisResponse(ResolveResponse):
    """Response returned by the diagnostic follow-up analysis endpoint."""

    description: str


def _build_diagnostic_retrieval_query(payload: DiagnosticAnalysisRequest) -> str:
    """Combine original incident description and bounded diagnostic text for TF-IDF retrieval."""
    parts = [payload.description]
    if payload.command_context:
        parts.append(payload.command_context)
    parts.append(payload.diagnostic_output[:MAX_DIAGNOSTIC_RETRIEVAL_CHARS])
    return "\n".join(parts)


def _retrieve_and_generate_guidance(
    *,
    retrieval_query: str,
    top_k: int,
    empty_sop_message: str,
    no_match_message: str,
    success_message: str,
    llm_caller: Callable[[list[dict[str, Any]]], str],
) -> tuple[str, str, str | None, list[ResolvedSource]]:
    """Run TF-IDF retrieval over SOP_CHUNKS and call Gemini when evidence exists."""
    if not SOP_CHUNKS:
        return "insufficient_evidence", empty_sop_message, None, []

    try:
        matched_chunks = retrieve_relevant_chunks(
            SOP_CHUNKS,
            retrieval_query,
            top_k=top_k,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if not matched_chunks:
        return "insufficient_evidence", no_match_message, None, []

    chunks_by_id = {int(chunk["chunk_id"]): chunk for chunk in SOP_CHUNKS}
    sources: list[ResolvedSource] = []
    for match in matched_chunks:
        chunk_id = int(match["chunk_id"])
        stored_chunk = chunks_by_id.get(chunk_id, {})
        sources.append(
            ResolvedSource(
                document_id=str(stored_chunk.get("document_id", "")),
                filename=str(stored_chunk.get("filename", "")),
                page=int(match["page"]),
                chunk_id=chunk_id,
                similarity_score=float(match["similarity_score"]),
                text=str(match["text"]),
            )
        )

    try:
        guidance = llm_caller([source.model_dump() for source in sources])
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Troubleshooting guidance service is currently unavailable. Please try again later.",
        ) from exc

    return "guidance_generated", success_message, guidance, sources


@app.post("/resolve", response_model=ResolveResponse)
def resolve_incident(payload: ResolveRequest) -> ResolveResponse:
    """Retrieve relevant SOP chunks and generate evidence-grounded guidance via Gemini."""
    status_value, message, guidance, sources = _retrieve_and_generate_guidance(
        retrieval_query=payload.description,
        top_k=payload.top_k,
        empty_sop_message="Insufficient evidence: no SOP documents have been uploaded yet.",
        no_match_message="Insufficient SOP evidence found for the incident description.",
        success_message="Troubleshooting guidance generated from retrieved SOP evidence.",
        llm_caller=lambda source_dicts: generate_troubleshooting_guidance(
            payload.description,
            source_dicts,
        ),
    )
    return ResolveResponse(
        incident_id=payload.incident_id,
        status=status_value,
        message=message,
        guidance=guidance,
        sources=sources,
    )


@app.post("/analyze-diagnostics", response_model=DiagnosticAnalysisResponse)
def analyze_diagnostics(payload: DiagnosticAnalysisRequest) -> DiagnosticAnalysisResponse:
    """Analyze manually collected diagnostic output against SOP evidence and original incident."""
    status_value, message, guidance, sources = _retrieve_and_generate_guidance(
        retrieval_query=_build_diagnostic_retrieval_query(payload),
        top_k=payload.top_k,
        empty_sop_message="Insufficient evidence: no SOP documents have been uploaded yet.",
        no_match_message="Insufficient SOP evidence found for the incident and diagnostic output.",
        success_message="Follow-up troubleshooting guidance generated from diagnostic output and SOP evidence.",
        llm_caller=lambda source_dicts: generate_diagnostic_followup_guidance(
            payload.description,
            payload.diagnostic_output,
            source_dicts,
            command_context=payload.command_context,
            previous_guidance=payload.previous_guidance,
        ),
    )
    return DiagnosticAnalysisResponse(
        incident_id=payload.incident_id,
        description=payload.description,
        status=status_value,
        message=message,
        guidance=guidance,
        sources=sources,
    )
