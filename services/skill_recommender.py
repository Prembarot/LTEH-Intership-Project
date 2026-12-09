"""Dedicated service for recommending role-specific skills via Google Gemini."""

from pydantic import ValidationError

from schemas.jd_schema import SkillRecommendationList
from services.jd_generator import JDGeneratorError, call_gemini_structured


def build_skill_recommendation_prompt(job_title: str) -> str:
    """Build a focused Gemini prompt to recommend 10-20 specific skills for a job title."""
    return f"""[ROLE & EXPERTISE]
You are a senior technical and enterprise HR recruiter specializing in competency mapping.

[INPUT]
Target Job Title: {job_title}

[TASK]
Recommend between 12 and 18 specific, industry-standard, highly relevant skills required for the target job title "{job_title}".

[CONSTRAINTS]
1. Recommend concrete tools, programming languages, frameworks, libraries, methodologies, platforms, or core domain competencies directly relevant to "{job_title}".
2. Do NOT include unrelated technologies from other professions.
3. Do NOT include vague personality traits (e.g., "Hardworking", "Team Player", "Fast Learner") or overly generic office tools unless truly essential to the role.
4. Do NOT include duplicate skills or near-identical phrasing variants.
5. Keep each skill concise (1 to 4 words).
6. Return ONLY valid JSON matching the requested schema.
"""


def recommend_skills(job_title: str) -> list[str]:
    """Call Gemini to recommend deduplicated, role-specific skills for a job title."""
    prompt = build_skill_recommendation_prompt(job_title)
    parsed_json = call_gemini_structured(
        prompt=prompt,
        response_schema=SkillRecommendationList,
        temperature=0.25,
    )

    try:
        validated = SkillRecommendationList.model_validate(parsed_json)
    except ValidationError as exc:
        raise JDGeneratorError(
            "Skill recommendation response did not match the required schema.",
            status_code=502,
        ) from exc

    # Deduplicate case-insensitively while preserving order and capping at 20 skills.
    unique_skills: list[str] = []
    seen_lower: set[str] = set()
    for skill in validated.recommended_skills:
        cleaned = skill.strip()
        if cleaned and cleaned.lower() not in seen_lower:
            unique_skills.append(cleaned)
            seen_lower.add(cleaned.lower())
        if len(unique_skills) >= 20:
            break

    if not unique_skills:
        raise JDGeneratorError(
            "No valid skills were returned for the provided job title.",
            status_code=502,
        )

    return unique_skills
