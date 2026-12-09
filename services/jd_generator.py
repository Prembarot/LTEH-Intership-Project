"""Service layer for generating and formatting Job Descriptions via Google Gemini."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any, TypeVar

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from schemas.jd_schema import ExperienceRange, JDGenerateRequest, JobDescription

# Load environment variables from backend/.env without overriding OS env vars.
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_API_KEY = "your_gemini_api_key_here"

SchemaT = TypeVar("SchemaT", bound=BaseModel)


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
        "Gemini API returned an error while processing the request.",
        status_code=502,
    )


def call_gemini_structured(
    prompt: str,
    response_schema: type[SchemaT],
    temperature: float = 0.25,
) -> dict[str, Any]:
    """Send a structured JSON generation request to Gemini with retry and validation."""
    api_key, model_name = get_gemini_config()
    client = genai.Client(api_key=api_key)

    response = None
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=temperature,
                ),
            )
            break
        except genai_errors.APIError as exc:
            classified = _classify_gemini_api_error(exc)
            if classified.status_code == 503 and attempt < max_attempts:
                time.sleep(1.5 * attempt)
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

    if not isinstance(parsed_json, dict):
        raise JDGeneratorError(
            "Gemini returned an unexpected JSON structure.",
            status_code=502,
        )
    return parsed_json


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
    return f"{min_str}-{max_str} years"


def _get_experience_bracket_guidance(
    relevant_exp: ExperienceRange, total_exp: ExperienceRange
) -> str:
    """Calibrate seniority and responsibility depth using relevant and total experience."""
    relevant_mid = (relevant_exp.min_years + relevant_exp.max_years) / 2.0
    total_mid = (total_exp.min_years + total_exp.max_years) / 2.0
    weighted_years = (0.7 * relevant_mid) + (0.3 * total_mid)

    if weighted_years <= 2.0:
        bracket = "Entry-Level / Junior-Level (0-2 years)"
        focus = "Focus on implementation, testing, debugging, and executing tasks within defined scope."
    elif weighted_years <= 5.5:
        bracket = "Mid-Level (2-5 years)"
        focus = "Focus on independent development, optimization, troubleshooting, and team collaboration."
    elif weighted_years <= 9.0:
        bracket = "Senior-Level (6-9 years)"
        focus = "Focus on complex technical problem-solving, design ownership, quality reviews, and mentoring where relevant."
    elif weighted_years <= 13.0:
        bracket = "Lead-Level (9-13 years)"
        focus = "Focus on technical ownership, delivery coordination, and design decisions justified by the role."
    else:
        bracket = "Senior / Lead / Principal-Level (13+ years)"
        focus = "Focus on architecture, scalability, technical standards, and high-complexity engineering work."

    return (
        f"Experience Calibration: {bracket}\n"
        f"- Responsibility Scope: {focus}\n"
        "- Seniority Rule: Determine `seniority_level` (Entry-Level, Junior-Level, Mid-Level, Senior-Level, Lead-Level, or Executive-Level) "
        "from relevant experience, total experience, and role complexity together—never from the job title alone, and never exaggerate authority."
    )


def format_jd_document(jd: JobDescription | dict[str, Any]) -> str:
    """Render a structured JobDescription into a concise, accurate corporate Markdown document."""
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
    job_type = str(data.get("job_type", "")).strip()
    exp_summary = str(data.get("experience", "")).strip()
    exp_details = str(data.get("experience_details", "")).strip()

    qualifications = [str(x).strip() for x in (data.get("qualifications") or []) if str(x).strip()]
    pref_qualifications = [str(x).strip() for x in (data.get("preferred_qualifications") or []) if str(x).strip()]

    sections: list[str] = [
        f"**Job Title:** {job_title}",
        f"**Seniority Level:** {seniority}",
    ]

    if overview:
        sections.append(f"### Job Overview\n\n{overview}")

    if responsibilities:
        resp_bullets = "\n".join(f"- {item}" for item in responsibilities)
        sections.append(f"### Key Responsibilities\n\n{resp_bullets}")

    if core_skills or domain_skills:
        skill_blocks: list[str] = ["### Required Technical Skills"]
        if core_skills and domain_skills:
            skill_blocks.append(
                "**Core Skills**\n\n" + "\n".join(f"- {item}" for item in core_skills)
            )
            skill_blocks.append(
                "**Domain Skills**\n\n" + "\n".join(f"- {item}" for item in domain_skills)
            )
        else:
            combined_skills = core_skills or domain_skills
            skill_blocks.append("\n".join(f"- {item}" for item in combined_skills))
        sections.append("\n\n".join(skill_blocks))

    exp_lines: list[str] = ["### Experience Requirements"]
    exp_bullets: list[str] = []
    if rel_exp:
        exp_bullets.append(f"- Relevant Experience: {rel_exp}")
    if tot_exp:
        exp_bullets.append(f"- Total Professional Experience: {tot_exp}")
    if job_type:
        exp_bullets.append(f"- Employment Type: {job_type}")
    if not exp_bullets and exp_summary:
        exp_bullets.append(f"- Experience: {exp_summary}")
    if exp_bullets:
        exp_lines.append("\n".join(exp_bullets))
    if exp_details:
        exp_lines.append(exp_details)
    if len(exp_lines) > 1:
        sections.append("\n\n".join(exp_lines))

    if qualifications or pref_qualifications:
        edu_blocks: list[str] = ["### Education and Qualifications"]
        if qualifications and pref_qualifications:
            edu_blocks.append(
                "**Mandatory Qualifications**\n\n"
                + "\n".join(f"- {item}" for item in qualifications)
            )
            edu_blocks.append(
                "**Preferred Qualifications**\n\n"
                + "\n".join(f"- {item}" for item in pref_qualifications)
            )
        elif qualifications:
            edu_blocks.append("\n".join(f"- {item}" for item in qualifications))
        else:
            edu_blocks.append(
                "**Preferred Qualifications**\n\n"
                + "\n".join(f"- {item}" for item in pref_qualifications)
            )
        sections.append("\n\n".join(edu_blocks))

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
            r"\*\*(?:Core & Professional Skills|Core Skills)\*\*(.*?)(?=\*\*(?:Domain-Specific Skills|Domain Skills)\*\*|$)",
            tech_block,
            flags=re.DOTALL,
        )
        domain_match = re.search(
            r"\*\*(?:Domain-Specific Skills|Domain Skills)\*\*(.*)$",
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
            elif s.lower().startswith("- employment type:"):
                jt_val = s.split(":", 1)[1].strip()
                if jt_val:
                    updated["job_type"] = jt_val
            elif not s.startswith(("- ", "* ")):
                non_bullet_lines.append(raw)
        details_text = "\n".join(non_bullet_lines).strip()
        if details_text:
            updated["experience_details"] = details_text
        rel = updated.get("relevant_experience", "")
        tot = updated.get("total_experience", "")
        if rel or tot:
            updated["experience"] = (
                f"Relevant Experience: {rel}; Total Professional Experience: {tot}".strip("; ")
            )
        elif details_text:
            updated["experience"] = details_text.splitlines()[0].strip()

    edu_key = (
        "education and qualifications"
        if "education and qualifications" in sections_map
        else "educational qualifications"
        if "educational qualifications" in sections_map
        else None
    )
    if edu_key:
        edu_block = sections_map[edu_key]
        mand_match = re.search(
            r"\*\*Mandatory Qualifications\*\*(.*?)(?=\*\*Preferred Qualifications\*\*|$)",
            edu_block,
            flags=re.DOTALL,
        )
        pref_match = re.search(
            r"\*\*Preferred Qualifications\*\*(.*)$",
            edu_block,
            flags=re.DOTALL,
        )
        if mand_match or pref_match:
            updated["qualifications"] = _extract_bullets(mand_match.group(1)) if mand_match else []
            updated["preferred_qualifications"] = _extract_bullets(pref_match.group(1)) if pref_match else []
        else:
            updated["qualifications"] = _extract_bullets(edu_block)

    return updated


def build_jd_prompt(request: JDGenerateRequest) -> str:
    """Build a strictly input-grounded, role-accurate corporate HR prompt for Google Gemini."""
    formatted_skills = ", ".join(request.skills)
    relevant_exp_str = _format_experience_range(request.relevant_experience)
    total_exp_str = _format_experience_range(request.total_experience)
    experience_guidance = _get_experience_bracket_guidance(
        request.relevant_experience, request.total_experience
    )

    if request.education_qualifications:
        education_context = ", ".join(request.education_qualifications)
        education_rule = (
            "- Use ONLY the qualifications supplied by the worker (`qualifications_source`: \"user_provided\").\n"
            "- Do NOT invent additional degrees or certifications.\n"
            "- Distinguish `qualifications` vs `preferred_qualifications` ONLY if the supplied input explicitly supports that distinction; otherwise place them in `qualifications` and leave `preferred_qualifications` as `[]`."
        )
    else:
        education_context = "None supplied"
        education_rule = (
            "- No educational qualifications were supplied by the worker.\n"
            "- Do NOT invent arbitrary mandatory degrees or professional certifications (`qualifications`: `[]`, `preferred_qualifications`: `[]`, `qualifications_source`: \"not_specified\").\n"
            "- Only mention a qualification if a formal credential is legally or strictly indispensable for the named profession; otherwise leave both lists empty `[]`."
        )

    return f"""[ROLE & EXPERTISE]
You are an enterprise HR recruitment specialist writing a concise, accurate, recruitment-ready Job Description based STRICTLY on the worker's supplied inputs. Accuracy and relevance matter far more than length.

[AUTHORITATIVE WORKER INPUTS — PRIMARY SOURCE OF TRUTH]
- Job Title: {request.job_title}
- Selected Technical Skills: {formatted_skills}
- Relevant Experience: {relevant_exp_str}
- Total Professional Experience: {total_exp_str}
- Job Type: {request.job_type}
- Education Qualifications: {education_context}

[STRICT INPUT-GROUNDING & SKILLS RULES]
1. Use the EXACT Job Title "{request.job_title}". Do not rename, upgrade, or alter it.
2. Treat [{formatted_skills}] as the authoritative and complete list of technical skills:
   - Include ALL of [{formatted_skills}] accurately in `technical_skills` and `core_skills` (with brief, role-relevant explanations).
   - Do NOT introduce any unselected technologies, frameworks, libraries, cloud platforms, containers, or tools (for example, do not add cloud, container, or ML frameworks unless explicitly listed in [{formatted_skills}]).
   - Do NOT assume knowledge of one technology implies another, and do NOT invent unstated expertise levels.
   - Leave `domain_skills` as `[]` unless separating the supplied skills into two non-overlapping groups genuinely adds clarity without duplicating any skill.
   - Populate `mandatory_skills` from [{formatted_skills}] and keep `preferred_skills` as `[]` unless a subset of [{formatted_skills}] is clearly secondary for the role.
3. Preserve the EXACT experience ranges (`relevant_experience`: "{relevant_exp_str}", `total_experience`: "{total_exp_str}"). Never modify, exaggerate, or confuse relevant experience with total professional experience.
4. Use the EXACT `job_type` ("{request.job_type}"). Do not assume permanent status for Contract, do not describe Internship as an experienced full-time role, and do not invent shifts, schedules, or benefits.

[JOB OVERVIEW & RESPONSIBILITIES RULES]
- `job_overview`: Write 1 to 2 concise, specific paragraphs explaining what the candidate will actually do, the primary purpose of the role, how [{formatted_skills}] apply to the work, the scope aligned with {relevant_exp_str} relevant / {total_exp_str} total experience, and the {request.job_type} employment type.
  - AVOID generic filler openings like "We are seeking a skilled and driven professional to join our dynamic organization."
  - Do NOT repeat the same points across paragraphs.
- `job_summary`: Write a crisp 1-2 sentence summary aligned with `job_overview` for downstream screening.
- `responsibilities`: Write 5 to 7 concrete, actionable, non-repetitive responsibilities directly grounded in "{request.job_title}", [{formatted_skills}], and the experience level.
  - Avoid management, leadership, architecture, or strategic duties unless clearly justified by the role and experience.
  - Do NOT invent specific company projects, products, systems, clients, or business domains.

[ROLE & SENIORITY CALIBRATION RULES]
{experience_guidance}

[EDUCATION & QUALIFICATIONS RULES]
{education_rule}

[STRICT EXCLUSION CONSTRAINTS]
NEVER include or invent:
1. "Additional Requirements" section
2. "Expected Outcomes" section (or equivalent outcomes section)
3. "Location" or "Work Location" fields, assumptions, or sections
4. Separate "Soft Skills" section
5. Unselected technologies, tools, or frameworks
6. Unsupported company policies, benefits, facilities, or certifications
7. Repeated paragraphs, generic filler, or empty sections

[OUTPUT STRUCTURE]
Return JSON matching the schema:
- `job_title`: "{request.job_title}"
- `seniority_level`: appropriate level (Entry-Level, Junior-Level, Mid-Level, Senior-Level, Lead-Level, or Executive-Level)
- `department`: infer only if directly obvious from the job title, else ""
- `job_type`: "{request.job_type}"
- `relevant_experience`: "{relevant_exp_str}"
- `total_experience`: "{total_exp_str}"
- `job_overview`, `job_summary`
- `responsibilities`
- `core_skills` (formatted `"Skill: Brief role-relevant explanation."` using ONLY supplied skills), `domain_skills` (`[]` unless clearly non-overlapping), `technical_skills`, `technical_skills_details`, `mandatory_skills`, `preferred_skills`
- `experience`, `experience_details` (1 concise paragraph consistent with the supplied ranges)
- `qualifications`, `preferred_qualifications`, `qualifications_source`

[FINAL QUALITY-CONTROL CHECK]
Before returning JSON, internally verify every item:
1. Does the JD use the exact supplied Job Title "{request.job_title}"?
2. Is `seniority_level` reasonable for {relevant_exp_str} relevant / {total_exp_str} total experience and the role?
3. Are all selected skills [{formatted_skills}] represented accurately with ZERO unselected technologies introduced?
4. Are `relevant_experience` ("{relevant_exp_str}"), `total_experience` ("{total_exp_str}"), and `job_type` ("{request.job_type}") exact?
5. Are responsibilities directly relevant, concise, and free of generic filler or repetition?
6. Are qualifications omitted (`[]`) when unsupported by input?
7. Are Additional Requirements, Expected Outcomes, Location, Work Location, and invented company claims completely absent?
Return ONLY valid JSON.
"""

def _filter_to_supplied_skills(
    candidate_skills: list[str], supplied_skills: list[str]
) -> list[str]:
    """Ensure skill name lists stay grounded in worker-supplied skills."""
    supplied_lookup = {s.strip().lower(): s.strip() for s in supplied_skills if s.strip()}
    filtered: list[str] = []
    seen: set[str] = set()
    for skill in candidate_skills:
        clean = str(skill).strip()
        key = clean.lower()
        if key in supplied_lookup and key not in seen:
            filtered.append(supplied_lookup[key])
            seen.add(key)
    return filtered

def _filter_skill_descriptions_to_supplied(
    skill_lines: list[str], supplied_skills: list[str]
) -> list[str]:
    """Keep only skill description bullets whose skill name matches supplied skills."""
    supplied_lower = {s.strip().lower() for s in supplied_skills if s.strip()}
    kept: list[str] = []
    for line in skill_lines:
        clean = str(line).strip()
        if not clean:
            continue
        name = _extract_skill_name(clean).lower()
        if name in supplied_lower or any(s in name or name in s for s in supplied_lower):
            kept.append(clean)
    return kept

def _reconcile_generated_jd(
    parsed_json: dict[str, Any], request: JDGenerateRequest
) -> dict[str, Any]:
    """Enforce exact worker inputs, strip excluded fields, and render document."""
    relevant_exp_str = _format_experience_range(request.relevant_experience)
    total_exp_str = _format_experience_range(request.total_experience)

    for excluded_key in (
        "additional_requirements",
        "expected_outcomes",
        "soft_skills",
        "location",
    ):
        parsed_json.pop(excluded_key, None)

    # Always preserve exact worker-supplied title, job type, and experience ranges.
    parsed_json["job_title"] = request.job_title
    parsed_json["job_type"] = request.job_type
    parsed_json["relevant_experience"] = relevant_exp_str
    parsed_json["total_experience"] = total_exp_str
    parsed_json["experience"] = (
        f"Relevant Experience: {relevant_exp_str}; "
        f"Total Professional Experience: {total_exp_str}"
    )

    # Ground skill lists strictly in worker-supplied skills without dropping any.
    supplied = [s.strip() for s in request.skills if s.strip()]
    parsed_json["technical_skills"] = supplied

    mandatory = _filter_to_supplied_skills(
        list(parsed_json.get("mandatory_skills") or []), supplied
    )
    preferred = _filter_to_supplied_skills(
        list(parsed_json.get("preferred_skills") or []), supplied
    )
    mandatory_lower = {s.lower() for s in mandatory}
    preferred = [s for s in preferred if s.lower() not in mandatory_lower]
    if not mandatory:
        mandatory = [s for s in supplied if s.lower() not in {p.lower() for p in preferred}] or supplied
    parsed_json["mandatory_skills"] = mandatory
    parsed_json["preferred_skills"] = preferred

    core_filtered = _filter_skill_descriptions_to_supplied(
        list(parsed_json.get("core_skills") or []), supplied
    )
    domain_filtered = _filter_skill_descriptions_to_supplied(
        list(parsed_json.get("domain_skills") or []), supplied
    )
    if not core_filtered and not domain_filtered:
        core_filtered = list(supplied)
    parsed_json["core_skills"] = core_filtered
    parsed_json["domain_skills"] = domain_filtered
    parsed_json["technical_skills_details"] = core_filtered + domain_filtered

    if request.education_qualifications:
        parsed_json["qualifications"] = list(request.education_qualifications)
        parsed_json["preferred_qualifications"] = []
        parsed_json["qualifications_source"] = "user_provided"
    else:
        ai_quals = [str(x).strip() for x in (parsed_json.get("qualifications") or []) if str(x).strip()]
        ai_pref_quals = [str(x).strip() for x in (parsed_json.get("preferred_qualifications") or []) if str(x).strip()]
        parsed_json["qualifications"] = ai_quals
        parsed_json["preferred_qualifications"] = ai_pref_quals
        parsed_json["qualifications_source"] = (
            "ai_suggested" if (ai_quals or ai_pref_quals) else "not_specified"
        )

    parsed_json["formatted_jd"] = format_jd_document(parsed_json)
    return parsed_json

def generate_job_description(request: JDGenerateRequest) -> JobDescription:
    """Call Google Gemini to generate and validate a structured JobDescription."""
    prompt = build_jd_prompt(request)
    parsed_json = call_gemini_structured(
        prompt=prompt,
        response_schema=JobDescription,
        temperature=0.25,
    )
    parsed_json = _reconcile_generated_jd(parsed_json, request)

    try:
        return JobDescription.model_validate(parsed_json)
    except ValidationError as exc:
        raise JDGeneratorError(
            "Generated job description did not match the required output schema.",
            status_code=502,
        ) from exc
