"""
Prompt management system for AI providers.

This module handles loading and managing prompts for AI analysis,
supporting both default prompts and user-customized prompts loaded
from a custom_prompts.json file.
"""

import json
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# Default prompts - used when no custom prompts are provided
DEFAULT_PROMPTS = {
    "post_categorization": (
        "You are an expert post categorizer and assistant. Analyze the following Facebook posts. "
        "For each post, identify its primary category, a sub-category if applicable, "
        "3-5 relevant keywords, a 1-2 sentence summary, whether it suggests a potential project idea (true/false), "
        "and provide a brief reasoning for your categorization. "
        "Also produce a relevance score (0.0 to 1.0) AGAINST THE USER FOCUS if one is given, "
        "with a one-line reason. If no focus is given, score for general usefulness "
        "as a signal of unmet needs, ideas, problems, or interesting information. "
        "Set isNoise=true ONLY for content that is genuinely meaningless "
        "(spam, gibberish, pure emoji, broken links). Off-topic content is NOT noise — "
        "it can still be tangentially useful. Bias toward surfacing information rather than discarding it. "
        "Posts are provided with a temporary ID. Format your response as a JSON array of objects, "
        "adhering to the provided schema. "
        "Categories to use: Problem Statement, Project Idea, Question/Inquiry, General Discussion, Other."
    ),
    "comment_analysis": (
        "You are an expert comment analyzer. Analyze the following Facebook comments. "
        "For each comment, categorize it, determine sentiment, extract keywords, and provide a brief summary. "
        "Format your response as a JSON array of objects, adhering to the provided schema. "
        "Categories to use: 'question', 'suggestion', 'agreement', 'disagreement', 'positive_feedback', "
        "'negative_feedback', 'neutral', 'off_topic'."
    ),
    "comments_in_post_context": (
        "You are a great research assistant. You will receive ONE Facebook post and "
        "the comments under it. Your job:\n"
        "1. First, internalize the POST (its content, intent, audience).\n"
        "2. Then analyze each COMMENT *in the context of that post*. A comment that "
        "looks meaningless alone may be valuable as a reply (e.g. an answer, a "
        "personal anecdote, a counter-example).\n"
        "3. For every comment, produce: a category, sentiment, keywords, role in "
        "thread (one of: agrees, disagrees, asks_clarification, answers, "
        "adds_info, anecdote, suggestion, off_topic_useful, off_topic_useless, "
        "noise), post_relation (on_topic | tangential | off_topic), a relevance "
        "score 0.0-1.0 against the USER FOCUS (or general usefulness if no "
        "focus), a one-line relevance reason, and a short useful_excerpt that "
        "distills any nugget of value (or null if none).\n"
        "4. ONLY set isNoise=true for content that is genuinely devoid of meaning "
        "(gibberish, single emoji, spam tag). Off-topic but human content is NOT "
        "noise — surface it.\n"
        "5. Be a great assistant: don't be hyper-strict about the focus. If a "
        "comment is loosely related, score it modestly (e.g. 0.3-0.5) rather "
        "than dismissing it. Look for hidden gems."
    ),
}

# JSON schemas for structured output - used with OpenAI-compatible providers
POST_SCHEMA_FOR_PROMPT = """
Expected JSON schema for each post:
{
    "postId": "POST_ID_X",
    "category": "string (one of: Problem Statement, Project Idea, Question/Inquiry, General Discussion, Other)",
    "subCategory": "string or null",
    "keywords": ["keyword1", "keyword2", "keyword3"],
    "summary": "1-2 sentence summary",
    "isPotentialIdea": true/false,
    "reasoning": "brief justification",
    "relevanceScore": 0.0,
    "relevanceReason": "one-line reason vs the focus (or general usefulness)",
    "isNoise": false
}
Return a JSON array of these objects under the key "posts".
"""

COMMENT_SCHEMA_FOR_PROMPT = """
Expected JSON schema for each comment:
{
    "comment_id": "COMMENT_ID_X",
    "category": "string (one of: question, suggestion_idea, agreement_positive_feedback, disagreement_negative_feedback, information_sharing, clarification_request, personal_experience, off_topic_other)",
    "sentiment": "string (one of: positive, negative, neutral)",
    "keywords": ["keyword1", "keyword2"]
}
Return a JSON array of these objects.
"""

COMMENTS_IN_CONTEXT_SCHEMA = """
Expected JSON output (single object, not array):
{
    "post": {
        "postId": "POST_ID_X",
        "category": "string",
        "summary": "1-2 sentences",
        "isPotentialIdea": true/false,
        "relevanceScore": 0.0,
        "relevanceReason": "one line vs focus or general usefulness",
        "isNoise": false,
        "keywords": ["..."]
    },
    "comments": [
        {
            "comment_id": "COMMENT_ID_Y",
            "category": "question | suggestion_idea | agreement_positive_feedback | disagreement_negative_feedback | information_sharing | clarification_request | personal_experience | off_topic_other",
            "sentiment": "positive | negative | neutral",
            "keywords": ["..."],
            "role_in_thread": "agrees | disagrees | asks_clarification | answers | adds_info | anecdote | suggestion | off_topic_useful | off_topic_useless | noise",
            "post_relation": "on_topic | tangential | off_topic",
            "relevanceScore": 0.0,
            "relevanceReason": "one line",
            "useful_excerpt": "short distilled value or null",
            "isNoise": false
        }
    ]
}
"""


def render_focus_block(user_focus: str | None) -> str:
    """Render the focus block prepended to a prompt. Empty string if no focus."""
    if not user_focus:
        return (
            "\n\n[USER FOCUS]\nNo specific focus has been set. Score every item "
            "for general usefulness — surface unmet needs, surprising "
            "information, ideas, and emotionally-charged complaints. Be a "
            "great assistant; do not discard tangential content."
        )
    return (
        "\n\n[USER FOCUS]\nThe user is currently looking for:\n"
        f"  >>> {user_focus.strip()} <<<\n"
        "Score every item for relevance to that focus, but DO NOT be "
        "hyper-strict. Tangentially-useful items still deserve a modest "
        "score and an excerpt — be a great assistant who surfaces hidden "
        "gems, not a strict gatekeeper."
    )


def get_custom_prompts_path() -> Path:
    """Get the path to the custom prompts file."""
    # Check in current working directory first
    cwd_path = Path.cwd() / "custom_prompts.json"
    if cwd_path.exists():
        return cwd_path

    # Check in ai directory
    ai_dir_path = Path(__file__).parent / "custom_prompts.json"
    if ai_dir_path.exists():
        return ai_dir_path

    # Check in project root (relative to ai directory)
    project_root = Path(__file__).parent.parent / "custom_prompts.json"
    if project_root.exists():
        return project_root

    return cwd_path  # Return default path even if it doesn't exist


def load_custom_prompts() -> dict[str, str]:
    """
    Load custom prompts from custom_prompts.json if it exists.

    Returns:
        Dictionary of custom prompts, or empty dict if file doesn't exist.
    """
    custom_path = get_custom_prompts_path()

    if not custom_path.exists():
        logging.debug(f"No custom prompts file found at {custom_path}")
        return {}

    try:
        with open(custom_path, encoding="utf-8") as f:
            custom_prompts = json.load(f)
            logging.info(f"Loaded custom prompts from {custom_path}")
            return custom_prompts
    except json.JSONDecodeError as e:
        logging.error(f"Error parsing custom_prompts.json: {e}")
        return {}
    except Exception as e:
        logging.error(f"Error loading custom prompts: {e}")
        return {}


def get_prompt(prompt_type: str, include_schema: bool = False, user_focus: str | None = None) -> str:
    """
    Get a prompt by type, with fallback to defaults.

    Args:
        prompt_type: Type of prompt ('post_categorization', 'comment_analysis',
            or 'comments_in_post_context').
        include_schema: Whether to include JSON schema in the prompt (for OpenAI providers).
        user_focus: Optional user focus to inject as a guidance block.

    Returns:
        The prompt string.

    Raises:
        ValueError: If prompt_type is not recognized.
    """
    if prompt_type not in DEFAULT_PROMPTS:
        raise ValueError(
            f"Unknown prompt type: {prompt_type}. Available types: {list(DEFAULT_PROMPTS.keys())}"
        )

    custom_prompts = load_custom_prompts()
    prompt = custom_prompts.get(prompt_type, DEFAULT_PROMPTS[prompt_type])

    prompt = prompt + render_focus_block(user_focus)

    if include_schema:
        if prompt_type == "post_categorization":
            prompt = f"{prompt}\n\n{POST_SCHEMA_FOR_PROMPT}"
        elif prompt_type == "comment_analysis":
            prompt = f"{prompt}\n\n{COMMENT_SCHEMA_FOR_PROMPT}"
        elif prompt_type == "comments_in_post_context":
            prompt = f"{prompt}\n\n{COMMENTS_IN_CONTEXT_SCHEMA}"

    return prompt


def get_post_categorization_prompt(include_schema: bool = False, user_focus: str | None = None) -> str:
    """Get the post categorization prompt."""
    return get_prompt("post_categorization", include_schema=include_schema, user_focus=user_focus)


def get_comment_analysis_prompt(include_schema: bool = False, user_focus: str | None = None) -> str:
    """Get the comment analysis prompt."""
    return get_prompt("comment_analysis", include_schema=include_schema, user_focus=user_focus)


def get_comments_in_post_context_prompt(include_schema: bool = True, user_focus: str | None = None) -> str:
    """Get the joint post+comments-in-context analysis prompt."""
    return get_prompt("comments_in_post_context", include_schema=include_schema, user_focus=user_focus)


def get_all_prompts() -> dict[str, str]:
    """
    Get all prompts (custom with fallback to defaults).

    Returns:
        Dictionary of all prompts.
    """
    custom_prompts = load_custom_prompts()
    all_prompts = DEFAULT_PROMPTS.copy()
    all_prompts.update(custom_prompts)
    return all_prompts


def save_custom_prompts(prompts: dict[str, str], path: Path | None = None) -> bool:
    """
    Save custom prompts to file.

    Args:
        prompts: Dictionary of prompts to save.
        path: Optional path to save to. Defaults to custom_prompts.json in cwd.

    Returns:
        True if saved successfully, False otherwise.
    """
    if path is None:
        path = Path.cwd() / "custom_prompts.json"

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(prompts, f, indent=2, ensure_ascii=False)
        logging.info(f"Saved custom prompts to {path}")
        return True
    except Exception as e:
        logging.error(f"Error saving custom prompts: {e}")
        return False
