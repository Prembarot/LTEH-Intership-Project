"""Service layer for generating and formatting Job Descriptions via Google Gemini."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from schemas.jd_schema import ExperienceRange, JDGenerateRequest, JobDescription

# Load environment variables from backend/.env without overriding OS env vars.
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_API_KEY = "your_gemini_api_key_here"


class JDGeneratorError(Exception):
    """Domain exception carrying a safe user-facing error message and HTTP status."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def get_gemini_config() -> tuple[str, str]:
    """Read Gemini API key and model name from environment variables."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model_name = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()

    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise JDGeneratorError(
            "Gemini API key is missing or not configured. Please set GEMINI_API_KEY in .env.",
            status_code=500,
        )

    if not model_name:
        model_name = DEFAULT_GEMINI_MODEL

    return api_key, model_name


def _format_years(value: float) -> str:
    """Format numeric years cleanly without trailing .0 for whole numbers."""
    return str(int(value)) if value.is_integer() else str(value)


def _format_experience_range(exp_range: ExperienceRange) -> str:
    """Format an ExperienceRange object as a readable year range string."""
    min_str = _format_years(exp_range.min_years)
    max_str = _format_years(exp_range.max_years)
    if min_str == max_str:
        unit = "year" if exp_range.max_years == 1 else "years"
        return f"{min_str} {unit}"
    return f"{min_str}-{max_str} Years"


def _get_experience_bracket_guidance(
    relevant_exp: ExperienceRange, total_exp: ExperienceRange
) -> str:
    """Select experience-level calibration notes using relevant and total experience."""
    # Weight relevant experience heavily so total experience alone does not inflate seniority.
    relevant_mid = (relevant_exp.min_years + relevant_exp.max_years) / 2.0
    total_mid = (total_exp.min_years + total_exp.max_years) / 2.0
    weighted_years = (0.7 * relevant_mid) + (0.3 * total_mid)

    if weighted_years <= 1.5:
        bracket = "Entry-Level / Junior-Level (0-2 Years)"
        focus = (
            "Focus on foundational proficiency, implementation, testing, debugging, "
            "and executing assigned tasks under guidance."
        )
    elif weighted_years <= 3.0:
        bracket = "Junior-Level (1-3 Years)"
        focus = (
            "Focus on core implementation, quality execution, testing, debugging, "
            "and growing autonomy in day-to-day deliverables."
        )
    elif weighted_years <= 6.0:
        bracket = "Mid-Level (3-6 Years)"
        focus = (
            "Focus on independent task execution, feature/module ownership, "
            "structured problem-solving, and collaboration across teams."
        )
    elif weighted_years <= 10.0:
        bracket = "Senior-Level (6-10 Years)"
        focus = (
            "Focus on advanced technical/functional ownership, system design, "
            "technical decision-making, code/quality reviews, and mentoring peers where relevant."
        )
    elif weighted_years <= 14.0:
        bracket = "Lead-Level (10-14 Years)"
        focus = (
            "Focus on complex project/program ownership, architecture, cross-functional "
            "technical leadership, and scalability/performance governance."
        )
    else:
        bracket = "Senior-Level / Lead-Level / Executive-Level (15+ Years)"
        focus = (
            "Focus on enterprise-scale technical/functional strategy, architecture governance, "
            "high-impact initiative ownership, and senior stakeholder alignment."
        )

    return (
        f"Active Experience Calibration: {bracket}\n"
        f"- Guidance: {focus}\n"
        "- Seniority Rule: Determine `seniority_level` (Entry-Level, Junior-Level, Mid-Level, "
        "Senior-Level, Lead-Level, or Executive-Level) by evaluating relevant experience, total "
        "experience, responsibilities, and job role together. Do NOT assume total experience alone "
        "determines seniority, and do NOT automatically assign people-management duties to senior ICs."
    )


def format_jd_document(jd: JobDescription | dict[str, Any]) -> str:
    """Render a structured JobDescription into a single corporate Markdown document."""
    data = jd.model_dump() if isinstance(jd, JobDescription) else dict(jd)

    job_title = str(data.get("job_title", "")).strip()
    seniority = str(data.get("seniority_level", "")).strip() or "Mid-Level"
    overview = str(data.get("job_overview", "")).strip() or str(data.get("job_summary", "")).strip()
    responsibilities = [str(x).strip() for x in (data.get("responsibilities") or []) if str(x).strip()]

    core_skills = [str(x).strip() for x in (data.get("core_skills") or []) if str(x).strip()]
    domain_skills = [str(x).strip() for x in (data.get("domain_skills") or []) if str(x).strip()]
    if not core_skills and not domain_skills:
        tech_details = [str(x).strip() for x in (data.get("technical_skills_details") or []) if str(x).strip()]
        core_skills = tech_details or [str(x).strip() for x in (data.get("technical_skills") or []) if str(x).strip()]

    rel_exp = str(data.get("relevant_experience", "")).strip()
    tot_exp = str(data.get("total_experience", "")).strip()
    exp_summary = str(data.get("experience", "")).strip()
    exp_details = str(data.get("experience_details", "")).strip()

    qualifications = [str(x).strip() for x in (data.get("qualifications") or []) if str(x).strip()]
    add_reqs = data.get("additional_requirements") or []
    soft_skills = [str(x).strip() for x in (data.get("soft_skills") or []) if str(x).strip()]
    location = str(data.get("location", "")).strip()
    job_type = str(data.get("job_type", "")).strip()

    # Begin directly with Job Title followed immediately by Seniority Level.
    sections: list[str] = [
        f"**Job Title:** {job_title}",
        f"**Seniority Level:** {seniority}",
        f"### Job Overview\n\n{overview}",
    ]

    if responsibilities:
        resp_bullets = "\n".join(f"- {item}" for item in responsibilities)
        sections.append(f"### Key Responsibilities\n\n{resp_bullets}")

    skill_blocks: list[str] = ["### Required Technical Skills"]
    if core_skills:
        core_bullets = "\n".join(f"- {item}" for item in core_skills)
        skill_blocks.append(f"**Core & Professional Skills**\n\n{core_bullets}")
    if domain_skills:
        domain_bullets = "\n".join(f"- {item}" for item in domain_skills)
        skill_blocks.append(f"**Domain-Specific Skills**\n\n{domain_bullets}")
    sections.append("\n\n".join(skill_blocks))

    exp_lines: list[str] = ["### Experience Requirements"]
    exp_bullets: list[str] = []
    if rel_exp:
        exp_bullets.append(f"- Relevant Experience: {rel_exp}")
    if tot_exp:
        exp_bullets.append(f"- Total Professional Experience: {tot_exp}")
    if not exp_bullets and exp_summary:
        exp_bullets.append(f"- Experience: {exp_summary}")
    if exp_bullets:
        exp_lines.append("\n".join(exp_bullets))
    if exp_details:
        exp_lines.append(exp_details)
    elif exp_summary and (rel_exp or tot_exp):
        exp_lines.append(exp_summary)
    sections.append("\n\n".join(exp_lines))

    if qualifications:
        qual_bullets = "\n".join(f"- {item}" for item in qualifications)
        sections.append(f"### Educational Qualifications\n\n{qual_bullets}")

    if add_reqs:
        req_lines: list[str] = []
        for entry in add_reqs:
            if isinstance(entry, dict):
                t = str(entry.get("title", "")).strip()
                d = str(entry.get("description", "")).strip()
                if t and d:
                    req_lines.append(f"- **{t}:** {d}")
        if req_lines:
            sections.append("### Additional Requirements\n\n" + "\n".join(req_lines))

    if soft_skills:
        soft_bullets = "\n".join(f"- {item}" for item in soft_skills)
        sections.append(f"### Soft Skills\n\n{soft_bullets}")

    work_lines: list[str] = []
    if location:
        work_lines.append(f"- Location: {location}")
    if job_type:
        work_lines.append(f"- Employment Type: {job_type}")
    if work_lines:
        sections.append("### Work Location & Employment Type\n\n" + "\n".join(work_lines))

    return "\n\n".join(sections).strip()


def _extract_bullets(block: str) -> list[str]:
    """Extract cleaned bullet lines from a Markdown section block."""
    items: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if line.startswith(("- ", "* ")):
            cleaned = line[2:].strip()
            if cleaned:
                items.append(cleaned)
    return items


def _extract_skill_name(skill_line: str) -> str:
    """Extract concise skill name from 'Skill: Explanation' bullet lines."""
    clean = re.sub(r"^\*\*(.+?)\*\*", r"\1", skill_line).strip()
    if ":" in clean:
        return clean.split(":", 1)[0].strip(" *")
    return clean.strip(" *")


def sync_jd_from_document(jd_data: dict[str, Any], document_text: str) -> dict[str, Any]:
    """Synchronize structured JD fields from a worker-edited Markdown document without calling Gemini."""
    updated = dict(jd_data)
    text = document_text.strip()
    updated["formatted_jd"] = text
    if not text:
        return updated

    # Extract Job Title & Seniority Level from header lines (supporting bold, heading, or plain labels)
    title_match = re.search(
        r"^(?:###\s*)?(?:\*\*)?Job Title:(?:\*\*)?\s*(.+)$",
        text,
        flags=re.MULTILINE,
    )
    if title_match and title_match.group(1).strip():
        updated["job_title"] = title_match.group(1).strip()

    seniority_match = re.search(
        r"^(?:\*\*)?Seniority Level:(?:\*\*)?\s*(.+)$",
        text,
        flags=re.MULTILINE,
    )
    if seniority_match and seniority_match.group(1).strip():
        updated["seniority_level"] = seniority_match.group(1).strip()

    # Parse ### Section blocks
    section_pattern = re.compile(r"^###\s+([^\n]+)\n", flags=re.MULTILINE)
    matches = list(section_pattern.finditer(text))
    sections_map: dict[str, str] = {}
    for idx, m in enumerate(matches):
        heading = m.group(1).strip()
        if heading.lower().startswith("job title:"):
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections_map[heading.lower()] = text[start:end].strip()

    if "job overview" in sections_map and sections_map["job overview"]:
        overview_text = sections_map["job overview"]
        updated["job_overview"] = overview_text
        first_para = overview_text.split("\n\n")[0].strip()
        if first_para:
            updated["job_summary"] = first_para

    if "key responsibilities" in sections_map:
        bullets = _extract_bullets(sections_map["key responsibilities"])
        if bullets:
            updated["responsibilities"] = bullets

    if "required technical skills" in sections_map:
        tech_block = sections_map["required technical skills"]
        core_match = re.search(
            r"\*\*Core & Professional Skills\*\*(.*?)(?=\*\*Domain-Specific Skills\*\*|$)",
            tech_block,
            flags=re.DOTALL,
        )
        domain_match = re.search(
            r"\*\*Domain-Specific Skills\*\*(.*)$",
            tech_block,
            flags=re.DOTALL,
        )
        core_list = _extract_bullets(core_match.group(1)) if core_match else []
        domain_list = _extract_bullets(domain_match.group(1)) if domain_match else []
        if not core_list and not domain_list:
            core_list = _extract_bullets(tech_block)

        if core_list or domain_list:
            updated["core_skills"] = core_list
            updated["domain_skills"] = domain_list
            combined = core_list + domain_list
            updated["technical_skills_details"] = combined
            extracted_names = []
            seen = set()
            for line in combined:
                name = _extract_skill_name(line)
                if name and name.lower() not in seen:
                    extracted_names.append(name)
                    seen.add(name.lower())
            if extracted_names:
                updated["technical_skills"] = extracted_names

    if "experience requirements" in sections_map:
        exp_block = sections_map["experience requirements"]
        non_bullet_lines: list[str] = []
        for raw in exp_block.splitlines():
            s = raw.strip()
            if s.lower().startswith("- relevant experience:"):
                updated["relevant_experience"] = s.split(":", 1)[1].strip()
            elif s.lower().startswith("- total professional experience:"):
                updated["total_experience"] = s.split(":", 1)[1].strip()
            elif not s.startswith(("- ", "* ")):
                non_bullet_lines.append(raw)
        details_text = "\n".join(non_bullet_lines).strip()
        if details_text:
            updated["experience_details"] = details_text
        rel = updated.get("relevant_experience", "")
        tot = updated.get("total_experience", "")
        if rel or tot:
            updated["experience"] = (
                f"{rel} relevant experience; {tot} total professional experience".strip("; ")
            )
        elif details_text:
            updated["experience"] = details_text.splitlines()[0].strip()

    if "educational qualifications" in sections_map:
        updated["qualifications"] = _extract_bullets(sections_map["educational qualifications"])

    if "additional requirements" in sections_map:
        existing_sources = {
            str(item.get("title", "")).strip().lower(): str(item.get("source", "user_provided"))
            for item in (updated.get("additional_requirements") or [])
            if isinstance(item, dict)
        }
        parsed_reqs: list[dict[str, str]] = []
        for bullet in _extract_bullets(sections_map["additional requirements"]):
            clean_b = re.sub(r"^\*\*(.+?)\*\*\s*:?\s*", r"\1: ", bullet).strip()
            if ":" in clean_b:
                t, d = clean_b.split(":", 1)
                t_clean, d_clean = t.strip(" *"), d.strip()
                if t_clean and d_clean:
                    src = existing_sources.get(t_clean.lower(), "user_provided")
                    parsed_reqs.append(
                        {"title": t_clean, "description": d_clean, "source": src}
                    )
        updated["additional_requirements"] = parsed_reqs

    if "soft skills" in sections_map:
        soft_list = _extract_bullets(sections_map["soft skills"])
        if soft_list:
            updated["soft_skills"] = soft_list

    if "work location & employment type" in sections_map:
        for raw in sections_map["work location & employment type"].splitlines():
            s = raw.strip()
            if s.lower().startswith("- location:"):
                loc_val = s.split(":", 1)[1].strip()
                if loc_val:
                    updated["location"] = loc_val
            elif s.lower().startswith("- employment type:"):
                jt_val = s.split(":", 1)[1].strip()
                if jt_val:
                    updated["job_type"] = jt_val

    return updated


def build_jd_prompt(request: JDGenerateRequest) -> str:
    """Build a comprehensive corporate document-style HR prompt for Google Gemini."""
    formatted_skills = ", ".join(request.skills)
    relevant_exp_str = _format_experience_range(request.relevant_experience)
    total_exp_str = _format_experience_range(request.total_experience)
    experience_guidance = _get_experience_bracket_guidance(
        request.relevant_experience, request.total_experience
    )

    if request.education_qualifications:
        education_block = (
            "Worker-Provided Educational Qualifications (PRESERVE AND PRIORITIZE THESE):\n"
            + ", ".join(request.education_qualifications)
            + "\n- Set `qualifications_source` to \"user_provided\" and retain these qualifications."
        )
    else:
        education_block = (
            "Worker-Provided Educational Qualifications: NONE PROVIDED (EMPTY OPTIONAL FIELD)\n"
            "- Automatically suggest realistic, industry-standard qualifications suited to the job role "
            "(with reasonable alternatives such as 'or equivalent' / related disciplines).\n"
            "- Do NOT unnecessarily restrict candidates to a single narrow degree without justification.\n"
            "- Set `qualifications_source` to \"ai_suggested\"."
        )

    if request.additional_requirements:
        supplied_lines = "\n".join(
            f"  - Raw Title: {entry.title} | Raw Description: {entry.description}"
            for entry in request.additional_requirements
        )
        additional_block = (
            "Worker-Provided Additional Requirements (REFINE PROFESSIONALLY — NEVER COPY RAW INPUT VERBATIM):\n"
            f"{supplied_lines}\n"
            "Refinement Rules for `additional_requirements`:\n"
            "- Understand the underlying meaning and intent of each raw title and description.\n"
            "- Rewrite BOTH `title` and `description` into polished, formal corporate HR language using complete, meaningful sentences.\n"
            "- Never copy the worker's raw title or raw short/informal description verbatim.\n"
            "- Preserve the exact original meaning, benefit, or commitment without altering what is actually offered or required.\n"
            "- Do NOT invent extra benefits, facilities, policies, allowances, eligibility criteria, or company commitments that were not provided.\n"
            "- If a requirement is brief or ambiguous, use clear, neutral corporate wording without unsupported assumptions.\n"
            "- Group closely related items logically where appropriate, or refine each distinct requirement separately when multiple are provided.\n"
            "- Set `source` to \"user_provided\" for each refined entry."
        )
    else:
        additional_block = (
            "Worker-Provided Additional Requirements: NONE PROVIDED\n"
            "- Return `additional_requirements` as an empty list `[]`.\n"
            "- Do NOT generate, invent, or include any Additional Requirements section or items."
        )

    return f"""You are an experienced enterprise HR recruitment specialist preparing a formal, corporate-grade Job Description for an enterprise organization such as Larsen & Toubro (L&T).
Every section must be dynamically tailored to the exact role, skills, location, experience levels, job type, and optional inputs below.

Supplied Inputs:
- Job Title: {request.job_title}
- Skills: {formatted_skills}
- Location: {request.location}
- Relevant Experience Range: {relevant_exp_str}
- Total Professional Experience Range: {total_exp_str}
- Job Type: {request.job_type}

{experience_guidance}

{education_block}

{additional_block}

Required Structure & Field Mapping:
1. Header (`job_title`, `seniority_level`, `department`, `location`, `job_type`):
   - Echo `job_title` ("{request.job_title}"), `location` ("{request.location}"), and `job_type` ("{request.job_type}").
   - Determine `seniority_level` accurately using one of: "Entry-Level", "Junior-Level", "Mid-Level", "Senior-Level", "Lead-Level", or "Executive-Level", based on relevant experience, total experience, responsibilities, and job role together.
2. Job Overview (`job_overview` and `job_summary`):
   - Write `job_overview` as 3 to 4 rich, cohesive corporate paragraphs describing the position in {request.location}, primary operational/technical focus, leadership or individual-contribution scope, and business value.
   - Write `job_summary` as a crisp 2-3 sentence summary aligned with `job_overview` for downstream screening compatibility.
3. Key Responsibilities (`responsibilities`):
   - Provide 6 to 8 detailed, role-specific bullet statements written as clear action sentences tailored to the exact role and experience level.
4. Required Technical Skills (`core_skills`, `domain_skills`, `technical_skills`, `mandatory_skills`, `preferred_skills`, `technical_skills_details`):
   - Separate skills cleanly into:
     - `core_skills`: 3 to 5 items formatted as `"Skill Name: Clear explanation of how it is applied in this role."`
     - `domain_skills`: 3 to 5 items formatted as `"Domain Skill: Clear explanation of domain usage in this role."`
   - Populate `technical_skills` with concise skill names (for resume matching), `technical_skills_details` with combined skill explanations, and separate `mandatory_skills` (must-haves) from `preferred_skills` (nice-to-haves).
5. Experience Requirements (`relevant_experience`, `total_experience`, `experience`, `experience_details`):
   - Set `relevant_experience` to "{relevant_exp_str}" and `total_experience` to "{total_exp_str}".
   - Set `experience` to a clear one-line summary combining both ranges.
   - Write `experience_details` as 2 substantive paragraphs explaining the expected type of experience, independence, ownership, and collaboration.
6. Educational Qualifications (`qualifications`, `qualifications_source`):
   - Follow the Educational Qualifications rule above.
7. Additional Requirements (`additional_requirements`):
   - Follow the Additional Requirements rule above strictly.
8. Soft Skills (`soft_skills`):
   - Select 5 to 7 competencies genuinely relevant to this specific role and level.

Critical Exclusions & Writing Standards:
- Do NOT include an "Expected Outcomes" section or any equivalent outcomes/deliverables summary section anywhere.
- Do NOT include any hardcoded sample text or unrelated boilerplate.
- Use professional corporate HR language, avoid repetitive statements, and keep tone and formatting consistent across every section.
- Return ONLY valid JSON matching the requested schema.
"""


def _classify_gemini_api_error(exc: genai_errors.APIError) -> JDGeneratorError:
    """Convert a Google GenAI APIError into a safe, informative JDGeneratorError."""
    status_code = getattr(exc, "code", None)
    raw_detail = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')}".lower()

    if (
        status_code in (401, 403)
        or "api_key_invalid" in raw_detail
        or "api key not valid" in raw_detail
        or "permission_denied" in raw_detail
        or "unauthenticated" in raw_detail
    ):
        return JDGeneratorError(
            "Invalid or unauthorized Gemini API key. Please verify GEMINI_API_KEY.",
            status_code=401,
        )

    if (
        status_code == 429
        or "resource_exhausted" in raw_detail
        or "quota" in raw_detail
        or "rate limit" in raw_detail
    ):
        return JDGeneratorError(
            "Gemini API quota or rate limit exceeded. Please try again later.",
            status_code=429,
        )

    if status_code in (500, 502, 503, 504) or "unavailable" in raw_detail:
        return JDGeneratorError(
            "Gemini API service is temporarily unavailable. Please try again later.",
            status_code=503,
        )

    if status_code == 404 or "not_found" in raw_detail:
        return JDGeneratorError(
            "Configured Gemini model was not found or is no longer available. "
            "Please check GEMINI_MODEL in .env (for example, gemini-3.5-flash-lite).",
            status_code=502,
        )

    return JDGeneratorError(
        "Gemini API returned an error while generating the job description.",
        status_code=502,
    )


def _fallback_refine_requirement(title: str, description: str) -> dict[str, str]:
    """Minimal safe polish only if Gemini returns empty despite worker-provided inputs."""
    clean_title = title.strip().rstrip(".")
    clean_desc = description.strip()
    if clean_desc and not clean_desc.endswith((".", "!", "?")):
        clean_desc += "."
    return {
        "title": f"{clean_title} Provisions" if len(clean_title.split()) == 1 else clean_title,
        "description": f"The role includes provisions related to {clean_title.lower()}: {clean_desc}",
        "source": "user_provided",
    }


def _reconcile_generated_jd(
    parsed_json: dict[str, Any], request: JDGenerateRequest
) -> dict[str, Any]:
    """Ensure worker constraints are respected, refined inputs retained, and document formatted."""
    relevant_exp_str = _format_experience_range(request.relevant_experience)
    total_exp_str = _format_experience_range(request.total_experience)

    parsed_json.pop("expected_outcomes", None)
    parsed_json["job_title"] = parsed_json.get("job_title") or request.job_title
    parsed_json["location"] = request.location
    parsed_json["job_type"] = request.job_type
    parsed_json["relevant_experience"] = (
        parsed_json.get("relevant_experience") or relevant_exp_str
    )
    parsed_json["total_experience"] = (
        parsed_json.get("total_experience") or total_exp_str
    )

    if not parsed_json.get("technical_skills_details"):
        combined = list(parsed_json.get("core_skills") or []) + list(
            parsed_json.get("domain_skills") or []
        )
        parsed_json["technical_skills_details"] = combined

    if request.education_qualifications:
        parsed_json["qualifications"] = list(request.education_qualifications)
        parsed_json["qualifications_source"] = "user_provided"
    else:
        ai_quals = parsed_json.get("qualifications") or []
        parsed_json["qualifications"] = ai_quals
        parsed_json["qualifications_source"] = (
            "ai_suggested" if ai_quals else "not_specified"
        )

    # Only include Additional Requirements when provided by the worker; keep Gemini's refined text.
    if not request.additional_requirements:
        parsed_json["additional_requirements"] = []
    else:
        raw_ai_reqs = parsed_json.get("additional_requirements")
        ai_req_list = raw_ai_reqs if isinstance(raw_ai_reqs, list) else []
        refined_reqs: list[dict[str, str]] = []
        for item in ai_req_list:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            desc = str(item.get("description", "")).strip()
            if title and desc:
                refined_reqs.append(
                    {"title": title, "description": desc, "source": "user_provided"}
                )

        if not refined_reqs:
            refined_reqs = [
                _fallback_refine_requirement(entry.title, entry.description)
                for entry in request.additional_requirements
            ]
        parsed_json["additional_requirements"] = refined_reqs

    parsed_json["formatted_jd"] = format_jd_document(parsed_json)
    return parsed_json


def generate_job_description(request: JDGenerateRequest) -> JobDescription:
    """Call Google Gemini to generate and validate a structured JobDescription."""
    api_key, model_name = get_gemini_config()
    prompt = build_jd_prompt(request)
    client = genai.Client(api_key=api_key)

    response = None
    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=JobDescription,
                    temperature=0.35,
                ),
            )
            break
        except genai_errors.APIError as exc:
            classified = _classify_gemini_api_error(exc)
            if classified.status_code == 503 and attempt < max_attempts:
                time.sleep(1.5)
                continue
            raise classified from exc
        except (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.NetworkError,
            ConnectionError,
            TimeoutError,
            OSError,
        ) as exc:
            raise JDGeneratorError(
                "Unable to connect to the Gemini API. Please check your network connection.",
                status_code=503,
            ) from exc
        except Exception as exc:
            raise JDGeneratorError(
                "Unexpected error while communicating with the Gemini API.",
                status_code=502,
            ) from exc

    raw_text = getattr(response, "text", None) if response is not None else None
    if not raw_text or not raw_text.strip():
        raise JDGeneratorError(
            "Gemini returned an empty response. Please try again.",
            status_code=502,
        )

    try:
        parsed_json = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise JDGeneratorError(
            "Gemini returned invalid JSON output that could not be parsed.",
            status_code=502,
        ) from exc

    if isinstance(parsed_json, dict):
        parsed_json = _reconcile_generated_jd(parsed_json, request)

    try:
        return JobDescription.model_validate(parsed_json)
    except ValidationError as exc:
        raise JDGeneratorError(
            "Generated job description did not match the required output schema.",
            status_code=502,
        ) from exc
