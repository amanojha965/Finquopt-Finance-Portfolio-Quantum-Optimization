"""Health check endpoint."""

from fastapi import APIRouter
import qiskit

from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service status and installed Qiskit version."""
    return HealthResponse(
        status="ok",
        service="FinQuopt Quantum Engine",
        version="2.0.0",
        qiskit_version=getattr(qiskit, "__version__", None),
    )
