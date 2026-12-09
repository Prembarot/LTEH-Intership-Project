"""Pydantic schemas for Module 1: AI-Based Job Description Generator."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

JOB_TYPE_OPTIONS = (
    "Full-Time",
    "Part-Time",
    "Contract",
    "Internship",
    "Temporary",
    "Freelance",
)

JobType = Literal[
    "Full-Time",
    "Part-Time",
    "Contract",
    "Internship",
    "Temporary",
    "Freelance",
]

QualificationSource = Literal["user_provided", "ai_suggested", "not_specified"]


def _validate_non_empty_str(value: object, field_name: str, min_length: int = 1) -> str:
    """Ensure a value is a non-empty string after stripping outer whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if len(cleaned) < min_length:
        raise ValueError(
            f"{field_name} must contain at least {min_length} characters."
        )
    return cleaned


def _validate_str_list(
    value: object, field_name: str, allow_empty_list: bool = False
) -> list[str]:
    """Ensure a value is a list of non-empty strings after stripping whitespace."""
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    if not allow_empty_list and len(value) == 0:
        raise ValueError(f"{field_name} must contain at least one item.")

    cleaned_items: list[str] = []
    for item in value:
        cleaned_items.append(_validate_non_empty_str(item, f"{field_name} item"))
    return cleaned_items


def _validate_optional_str(value: object) -> str:
    """Normalize an optional string value (None becomes empty string)."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Field must be a string.")
    return value.strip()


def _validate_non_negative_years(value: object, field_name: str) -> float:
    """Ensure an experience value is a non-negative number (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number in years.")
    years = float(value)
    if years < 0:
        raise ValueError(f"{field_name} cannot be negative.")
    return years


class SkillRecommendRequest(BaseModel):
    """Input payload for recommending skills based on a job title."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={"example": {"job_title": "Machine Learning Engineer"}},
    )

    job_title: str = Field(
        ...,
        description="Job title used to generate relevant technical and role skills.",
    )

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: object) -> str:
        return _validate_non_empty_str(value, "job_title", min_length=2)


class SkillRecommendationList(BaseModel):
    """Internal schema used to structure Gemini skill recommendation output."""

    recommended_skills: list[str] = Field(
        ...,
        description="10 to 20 specific, relevant, non-duplicate skills for the job title.",
    )

    @field_validator("recommended_skills", mode="before")
    @classmethod
    def validate_recommended_skills(cls, value: object) -> list[str]:
        return _validate_str_list(value, "recommended_skills", allow_empty_list=False)


class SkillRecommendResponse(BaseModel):
    """API response returned by POST /recommend-skills."""

    success: Literal[True] = True
    message: str
    job_title: str
    recommended_skills: list[str]


class ExperienceRange(BaseModel):
    """Minimum and maximum years of experience."""

    min_years: float = Field(..., description="Minimum experience in years (>= 0).")
    max_years: float = Field(..., description="Maximum experience in years (>= min_years).")

    @field_validator("min_years", mode="before")
    @classmethod
    def validate_min_years(cls, value: object) -> float:
        return _validate_non_negative_years(value, "min_years")

    @field_validator("max_years", mode="before")
    @classmethod
    def validate_max_years(cls, value: object) -> float:
        return _validate_non_negative_years(value, "max_years")

    @model_validator(mode="after")
    def validate_range(self) -> "ExperienceRange":
        if self.min_years > self.max_years:
            raise ValueError("Minimum experience must not exceed maximum experience.")
        return self


class JDGenerateRequest(BaseModel):
    """Input payload sent by the internal worker to generate a Job Description."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "job_title": "Python Backend Developer",
                "skills": ["Python", "FastAPI", "SQL", "REST API", "Docker"],
                "relevant_experience": {"min_years": 3, "max_years": 5},
                "total_experience": {"min_years": 5, "max_years": 7},
                "job_type": "Full-Time",
                "education_qualifications": [],
            }
        },
    )

    job_title: str = Field(
        ...,
        description="Target job title entered by the internal HR-support worker.",
    )
    skills: list[str] = Field(
        ...,
        description="Selected and manually entered job skills.",
    )
    relevant_experience: ExperienceRange = Field(
        ...,
        description="Role-specific or domain-relevant experience range in years.",
    )
    total_experience: ExperienceRange = Field(
        ...,
        description="Overall professional work experience range in years.",
    )
    job_type: JobType = Field(
        ...,
        description="Employment type (Full-Time, Part-Time, Contract, Internship, Temporary, Freelance).",
    )
    education_qualifications: list[str] = Field(
        default_factory=list,
        description="Optional required or preferred educational qualifications.",
    )

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: object) -> str:
        return _validate_non_empty_str(value, "job_title", min_length=2)

    @field_validator("skills", mode="before")
    @classmethod
    def validate_skills(cls, value: object) -> list[str]:
        return _validate_str_list(value, "skills", allow_empty_list=False)

    @field_validator("job_type", mode="before")
    @classmethod
    def validate_job_type(cls, value: object) -> str:
        cleaned = _validate_non_empty_str(value, "job_type")
        if cleaned not in JOB_TYPE_OPTIONS:
            allowed = ", ".join(JOB_TYPE_OPTIONS)
            raise ValueError(f"job_type must be one of: {allowed}.")
        return cleaned

    @field_validator("education_qualifications", mode="before")
    @classmethod
    def validate_education_qualifications(cls, value: object) -> list[str]:
        if value is None:
            return []
        return _validate_str_list(
            value, "education_qualifications", allow_empty_list=True
        )

    @model_validator(mode="after")
    def validate_experience_consistency(self) -> "JDGenerateRequest":
        if (
            self.total_experience.min_years < self.relevant_experience.min_years
            or self.total_experience.max_years < self.relevant_experience.max_years
        ):
            raise ValueError(
                "Total experience cannot be less than relevant experience."
            )
        return self


class JobDescription(BaseModel):
    """Structured Job Description schema used for generation, editing, and approval."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "job_title": "Python Backend Developer",
                "seniority_level": "Mid-Level",
                "department": "Digital & AI Engineering",
                "job_type": "Full-Time",
                "relevant_experience": "3-5 Years",
                "total_experience": "5-7 Years",
                "job_overview": (
                    "Full-Time Python Backend Developer requiring 3-5 years of relevant backend "
                    "experience within 5-7 years of total professional experience."
                ),
                "job_summary": (
                    "We are seeking a Python Backend Developer to architect, build, and maintain "
                    "reliable server-side services and RESTful APIs supporting enterprise workflows."
                ),
                "responsibilities": [
                    "Design, develop, and maintain scalable RESTful APIs using Python and FastAPI.",
                    "Optimize relational SQL queries, schemas, and data access layers.",
                    "Collaborate with cross-functional engineering teams on code reviews and testing.",
                ],
                "core_skills": [
                    "Python: Build clean, modular, production-grade backend application services.",
                    "REST API: Design and maintain consistent, secure HTTP interfaces.",
                ],
                "domain_skills": [
                    "FastAPI: Implement validated, asynchronous API endpoints and OpenAPI schemas.",
                    "SQL: Write efficient relational queries and design normalized schemas.",
                ],
                "technical_skills": ["Python", "FastAPI", "REST API", "SQL"],
                "technical_skills_details": [
                    "Python: Build clean, modular, production-grade backend application services.",
                    "FastAPI: Implement validated, asynchronous API endpoints and OpenAPI schemas.",
                ],
                "mandatory_skills": ["Python", "REST API", "SQL"],
                "preferred_skills": ["FastAPI", "Docker"],
                "experience": "3-5 Years relevant experience within 5-7 Years total experience",
                "experience_details": (
                    "Candidates should bring 3-5 years of hands-on Python backend delivery with "
                    "independent module ownership, testing discipline, and strong debugging skills."
                ),
                "qualifications": [
                    "B.Tech / B.E. / M.Tech / MCA or equivalent degree in Computer Science, IT, or a related discipline."
                ],
                "preferred_qualifications": [
                    "Relevant cloud or backend framework specialization is advantageous."
                ],
                "qualifications_source": "ai_suggested",
            }
        },
    )

    job_title: str = Field(..., description="Official title for the job role.")
    seniority_level: str = Field(
        default="",
        description="Seniority level determined from relevant experience, total experience, responsibilities, and job role.",
    )
    department: str = Field(
        default="",
        description="Department or functional area if reasonably inferred from the role.",
    )
    job_type: str = Field(default="", description="Employment type for the role.")
    relevant_experience: str = Field(
        default="",
        description="Role-specific relevant experience range (e.g., 3-5 Years).",
    )
    total_experience: str = Field(
        default="",
        description="Total professional experience range (e.g., 5-7 Years).",
    )
    job_overview: str = Field(
        default="",
        description="Detailed multi-paragraph overview of the position, context, purpose, and importance.",
    )
    job_summary: str = Field(
        ...,
        description="Role summary explaining primary purpose, accomplishments, and organizational impact.",
    )
    responsibilities: list[str] = Field(
        ..., description="Detailed, experience-appropriate key responsibilities."
    )
    core_skills: list[str] = Field(
        default_factory=list,
        description="Core & professional technical skills formatted as 'Skill: Explanation'.",
    )
    domain_skills: list[str] = Field(
        default_factory=list,
        description="Domain-specific skills formatted as 'Skill: Explanation'.",
    )
    technical_skills: list[str] = Field(
        ..., description="Concise technical skills list used for resume screening and matching."
    )
    technical_skills_details: list[str] = Field(
        default_factory=list,
        description="Detailed expectations explaining how each key technical skill is applied.",
    )
    mandatory_skills: list[str] = Field(
        ..., description="Must-have core skills essential for candidate screening."
    )
    preferred_skills: list[str] = Field(
        ..., description="Nice-to-have skills that add value without being mandatory."
    )
    experience: str = Field(
        ..., description="Summary of relevant and total experience requirements."
    )
    experience_details: str = Field(
        default="",
        description="Detailed explanation of expected experience type, independence, and ownership.",
    )
    qualifications: list[str] = Field(
        default_factory=list,
        description="Mandatory or primary educational qualifications.",
    )
    preferred_qualifications: list[str] = Field(
        default_factory=list,
        description="Preferred or advantageous educational qualifications.",
    )
    qualifications_source: QualificationSource = Field(
        default="user_provided",
        description="Origin of qualifications: user_provided, ai_suggested, or not_specified.",
    )
    formatted_jd: str = Field(
        default="",
        description="Complete corporate document-style Job Description in Markdown format.",
    )

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: object) -> str:
        return _validate_non_empty_str(value, "job_title", min_length=2)

    @field_validator(
        "seniority_level",
        "department",
        "job_type",
        "relevant_experience",
        "total_experience",
        "job_overview",
        "experience_details",
        "formatted_jd",
        mode="before",
    )
    @classmethod
    def validate_optional_strings(cls, value: object) -> str:
        return _validate_optional_str(value)

    @field_validator("job_summary", mode="before")
    @classmethod
    def validate_job_summary(cls, value: object) -> str:
        return _validate_non_empty_str(value, "job_summary")

    @field_validator("experience", mode="before")
    @classmethod
    def validate_experience(cls, value: object) -> str:
        return _validate_non_empty_str(value, "experience")

    @field_validator("responsibilities", mode="before")
    @classmethod
    def validate_responsibilities(cls, value: object) -> list[str]:
        return _validate_str_list(value, "responsibilities")

    @field_validator("core_skills", "domain_skills", mode="before")
    @classmethod
    def validate_skill_groups(cls, value: object) -> list[str]:
        if value is None:
            return []
        return _validate_str_list(value, "skill_group", allow_empty_list=True)

    @field_validator("technical_skills", mode="before")
    @classmethod
    def validate_technical_skills(cls, value: object) -> list[str]:
        return _validate_str_list(value, "technical_skills")

    @field_validator("technical_skills_details", mode="before")
    @classmethod
    def validate_technical_skills_details(cls, value: object) -> list[str]:
        if value is None:
            return []
        return _validate_str_list(
            value, "technical_skills_details", allow_empty_list=True
        )

    @field_validator("mandatory_skills", mode="before")
    @classmethod
    def validate_mandatory_skills(cls, value: object) -> list[str]:
        return _validate_str_list(value, "mandatory_skills")

    @field_validator("preferred_skills", mode="before")
    @classmethod
    def validate_preferred_skills(cls, value: object) -> list[str]:
        if value is None:
            return []
        return _validate_str_list(value, "preferred_skills", allow_empty_list=True)

    @field_validator("qualifications", "preferred_qualifications", mode="before")
    @classmethod
    def validate_qualifications(cls, value: object) -> list[str]:
        if value is None:
            return []
        return _validate_str_list(value, "qualifications", allow_empty_list=True)


# Dedicated aliases for editing and approval requests keep endpoints explicit
# while preserving the exact same structured JD contract for downstream modules.
JDEditRequest = JobDescription
JDApproveRequest = JobDescription


class JDResponse(BaseModel):
    """Standard success response for JD generation and editing endpoints."""

    success: Literal[True] = True
    message: str
    data: JobDescription


class JDApproveResponse(BaseModel):
    """Standard success response for the JD approval endpoint."""

    success: Literal[True] = True
    message: str
    status: Literal["approved"] = "approved"
    data: JobDescription


class ErrorResponse(BaseModel):
    """Standard error response returned for all API failures."""

    success: Literal[False] = False
    message: str
    error: str
