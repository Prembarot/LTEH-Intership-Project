"""FastAPI application for Module 1: AI-Based Job Description Generator."""

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from schemas.jd_schema import (
    ErrorResponse,
    JDApproveRequest,
    JDApproveResponse,
    JDEditRequest,
    JDGenerateRequest,
    JDResponse,
    SkillRecommendRequest,
    SkillRecommendResponse,
)
from services.jd_generator import (
    JDGeneratorError,
    format_jd_document,
    generate_job_description,
)
from services.skill_recommender import recommend_skills

## Creating FastAPI Application
app = FastAPI(
    title="L&T GenAI Recruitment Assistant - Module 1: JD Generator",
    description=(
        "Internal HR-support backend API for recommending skills and generating, "
        "reviewing, editing, and approving structured Job Descriptions using Google Gemini."
    ),
    version="1.0.0",
)


## Formatting Validation Errors
def _format_validation_error(exc: RequestValidationError) -> str:
    """Convert Pydantic/FastAPI validation errors into a readable single string."""
    messages: list[str] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ()) if part != "body"]
        field_path = ".".join(loc_parts) if loc_parts else "request"
        detail = err.get("msg", "Invalid value")
        if detail.startswith("Value error, "):
            detail = detail[len("Value error, "):]
        messages.append(f"{field_path}: {detail}")
    return "; ".join(messages) if messages else "Invalid request payload."


## Validation Exception Handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a consistent JSON error structure on invalid worker input."""
    error_payload = ErrorResponse(
        message="Invalid request data.",
        error=_format_validation_error(exc),
    )
    return JSONResponse(
        status_code=422,
        content=error_payload.model_dump(),
    )


## Unexpected Exception Handler
@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler ensuring internal stack traces are never exposed."""
    error_payload = ErrorResponse(
        message="An unexpected internal server error occurred.",
        error="Unable to process request right now. Please try again.",
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_payload.model_dump(),
    )


## Root Endpoint
@app.get("/", tags=["Status"])
def read_root() -> dict[str, object]:
    """Root endpoint confirming the backend service is running."""
    return {
        "success": True,
        "message": "L&T GenAI Recruitment Assistant - Module 1 (JD Generator) is running.",
        "docs_url": "/docs",
    }


## Health Check Endpoint
@app.get("/health", tags=["Status"])
def health_check() -> dict[str, str]:
    """Health-check endpoint for service monitoring."""
    return {
        "status": "healthy",
        "service": "jd-generator-backend",
    }


## Recommend Skills Endpoint
@app.post(
    "/recommend-skills",
    response_model=SkillRecommendResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Skills"],
)
def recommend_skills_endpoint(
    payload: SkillRecommendRequest,
) -> SkillRecommendResponse | JSONResponse:
    """Recommend role-specific skills based on the entered job title using Gemini."""
    try:
        skills = recommend_skills(payload.job_title)
        return SkillRecommendResponse(
            message="Skills recommended successfully.",
            job_title=payload.job_title,
            recommended_skills=skills,
        )
    except JDGeneratorError as exc:
        error_payload = ErrorResponse(
            message="Unable to recommend skills.",
            error=exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload.model_dump(),
        )


## Generate JD Endpoint
@app.post(
    "/generate-jd",
    response_model=JDResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Job Description"],
)
def generate_jd(payload: JDGenerateRequest) -> JDResponse | JSONResponse:
    """Generate a structured Job Description using the Google Gemini API."""
    try:
        generated_jd = generate_job_description(payload)
        return JDResponse(
            message="Job description generated successfully.",
            data=generated_jd,
        )
    except JDGeneratorError as exc:
        error_payload = ErrorResponse(
            message="Unable to generate job description.",
            error=exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload.model_dump(),
        )


## Edit JD Endpoint
@app.put(
    "/job-description",
    response_model=JDResponse,
    responses={422: {"model": ErrorResponse}},
    tags=["Job Description"],
)
def edit_jd(payload: JDEditRequest) -> JDResponse:
    """Validate and return worker-edited Job Description without calling Gemini."""
    if not payload.formatted_jd:
        payload = payload.model_copy(
            update={"formatted_jd": format_jd_document(payload)}
        )
    return JDResponse(
        message="Job description updated successfully.",
        data=payload,
    )


## Approve JD Endpoint
@app.post(
    "/approve-jd",
    response_model=JDApproveResponse,
    responses={422: {"model": ErrorResponse}},
    tags=["Job Description"],
)
def approve_jd(payload: JDApproveRequest) -> JDApproveResponse:
    """Validate and approve the final Job Description for downstream modules."""
    if not payload.formatted_jd:
        payload = payload.model_copy(
            update={"formatted_jd": format_jd_document(payload)}
        )
    return JDApproveResponse(
        message="Job description approved successfully.",
        status="approved",
        data=payload,
    )
