"""
OpenAI-Compatible AI Provider implementation.

This module implements the AIProvider interface for OpenAI-compatible APIs,
supporting custom base URLs for providers like Ollama, LM Studio, OpenRouter, etc.
"""

import json
import logging
import re
import time

from openai import APIConnectionError, APIError, BadRequestError, OpenAI, RateLimitError

from ai.base_provider import AIProvider
from ai.json_utils import extract_json_object
from ai.prompts import (
    get_comment_analysis_prompt,
    get_comments_in_post_context_prompt,
    get_post_categorization_prompt,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# Default OpenAI settings
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def list_openai_models(base_url: str, api_key: str) -> list[str]:
    """
    List available models from an OpenAI-compatible endpoint.

    Args:
        base_url: The base URL of the API.
        api_key: API key for authentication.

    Returns:
        List of model IDs.
    """
    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        models = client.models.list()
        return [model.id for model in models.data]
    except Exception as e:
        logging.error(f"Error listing models from {base_url}: {e}")
        return []


def _first_list_value(parsed: dict, preferred_keys: tuple[str, ...]) -> list[dict] | None:
    """Return the first list from a provider JSON object."""
    if not isinstance(parsed, dict):
        return None
    for key in preferred_keys:
        value = parsed.get(key)
        if isinstance(value, list):
            return value
    for value in parsed.values():
        if isinstance(value, list):
            return value
    return None


class OpenAIProvider(AIProvider):
    """
    AI Provider implementation for OpenAI-compatible APIs.

    Supports custom base URLs for different providers:
    - OpenAI: https://api.openai.com/v1
    - Ollama: http://localhost:11434/v1
    - LM Studio: http://localhost:1234/v1
    - OpenRouter: https://openrouter.ai/api/v1
    - etc.
    """

    def __init__(self, api_key: str, base_url: str | None = None, model: str | None = None):
        """
        Initialize the OpenAI-compatible provider.

        Args:
            api_key: API key for authentication.
            base_url: Base URL for the API (default: OpenAI).
            model: Model identifier (default: gpt-4o-mini).
        """
        super().__init__(model)
        self.api_key = api_key
        self.base_url = base_url or DEFAULT_OPENAI_BASE_URL
        self._model_name = model or DEFAULT_OPENAI_MODEL

        self.client = OpenAI(base_url=self.base_url, api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "openai"

    def get_model_name(self) -> str:
        return self._model_name

    # ---------- complete_json ----------
    # Tracks whether response_format={"type":"json_object"} is supported by
    # the configured endpoint. Disabled for the rest of the run on the first
    # 400 that mentions "response_format".
    _NATIVE_JSON_DISABLED_MARKER = "_native_json_disabled"

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None = None,
        temperature: float = 0.2,
    ) -> dict:
        """
        Run a one-shot completion that returns a JSON object.

        Strategy: try native ``response_format={"type":"json_object"}`` first.
        If the endpoint rejects it (some OpenAI-compatible servers like
        copilot-api do), retry once without it and rely on multi-strategy
        text extraction.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        use_native = not getattr(self, self._NATIVE_JSON_DISABLED_MARKER, False)

        kwargs = {
            "model": self._model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if use_native:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            # Some endpoints (e.g. copilot-api) reject response_format. Disable
            # for the rest of this provider instance and retry without it.
            msg = str(e).lower()
            if use_native and "response_format" in msg:
                logging.warning(
                    "Provider rejected response_format=json_object; "
                    "disabling native JSON mode for this run."
                )
                setattr(self, self._NATIVE_JSON_DISABLED_MARKER, True)
                kwargs.pop("response_format", None)
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise

        if not response.choices:
            raise ValueError("Provider returned no choices")

        content = response.choices[0].message.content or ""
        return extract_json_object(content)

    def list_available_models(self) -> list[str]:
        """List all available models from the endpoint."""
        return list_openai_models(self.base_url, self.api_key)

    def _extract_json_from_response(self, content: str) -> list[dict] | None:
        """
        Extract JSON array from response content.

        Handles cases where the model might return markdown code blocks
        or extra text around the JSON.
        """
        if not content:
            return None

        # Try direct JSON parse first
        try:
            result = json.loads(content)
            if isinstance(result, list):
                return result
            return None
        except json.JSONDecodeError:
            pass

        # Try to extract from markdown code block
        code_block_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
        if code_block_match:
            try:
                result = json.loads(code_block_match.group(1).strip())
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        # Try to find JSON array in the content
        array_match = re.search(r"\[[\s\S]*\]", content)
        if array_match:
            try:
                result = json.loads(array_match.group(0))
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        logging.error(f"Could not extract JSON from response: {content[:500]}...")
        return None

    async def analyze_posts_batch(
        self,
        posts: list[dict],
        custom_prompt: str | None = None,
        user_focus: str | None = None,
    ) -> list[dict]:
        """
        Analyze a batch of posts using OpenAI-compatible API.

        Note: This method is synchronous despite being async, as the openai
        library handles async internally.

        Args:
            posts: List of post dictionaries.
            custom_prompt: Optional custom prompt to use.

        Returns:
            List of posts with AI categorization results.
        """
        if not posts:
            return []

        # Build system prompt with schema and focus
        system_prompt = custom_prompt or get_post_categorization_prompt(
            include_schema=True, user_focus=user_focus
        )

        # Build user prompt with posts
        user_prompt_parts = ["Posts:\n"]
        post_id_map = {post["internal_post_id"]: post for post in posts}

        for post in posts:
            user_prompt_parts.append(
                f"[POST_ID_{post['internal_post_id']}: {post['post_content_raw']}]\n"
            )

        user_prompt = "".join(user_prompt_parts)

        try:
            logging.info(
                f"Categorizing {len(posts)} posts with OpenAI-compatible API ({self._model_name})..."
            )

            parsed = self.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
            )

            # Handle response that might be wrapped in an object
            categorized_results_list = _first_list_value(
                parsed,
                preferred_keys=("posts", "results", "data", "items"),
            )
            if not categorized_results_list:
                logging.error("OpenAI post response contained no result list")
                return []

            return self._map_post_results(
                categorized_results_list, post_id_map, posts, user_focus=user_focus
            )

        except RateLimitError as e:
            logging.error(f"Rate limit exceeded: {e}")
            return []
        except APIConnectionError as e:
            logging.error(f"API connection error: {e}")
            return []
        except APIError as e:
            logging.error(f"API error: {e}")
            return []
        except Exception as e:
            logging.error(f"Unexpected error: {type(e).__name__}: {e}")
            return []

    def _map_post_results(
        self,
        ai_results: list[dict],
        post_id_map: dict,
        posts: list[dict],
        user_focus: str | None = None,
    ) -> list[dict]:
        """Map AI results back to original posts."""
        mapped_results = []

        for ai_result in ai_results:
            original_post = None
            post_id_from_ai = ai_result.get("postId")

            if post_id_from_ai and str(post_id_from_ai).startswith("POST_ID_"):
                try:
                    id_str_part = str(post_id_from_ai).replace("POST_ID_", "")
                    match = re.match(r"(\d+)", id_str_part)
                    if match:
                        original_id = int(match.group(1))
                        if original_id in post_id_map:
                            original_post = post_id_map[original_id]
                except (ValueError, IndexError) as e:
                    logging.warning(f"Invalid postId format: {post_id_from_ai}. Error: {e}")

            # Fallback: match by summary content
            if not original_post:
                ai_summary = ai_result.get("summary", "")
                for original in posts:
                    if original.get("post_content_raw") and ai_summary:
                        if ai_summary in original["post_content_raw"]:
                            original_post = original
                            break

            if original_post:
                combined_data = original_post.copy()
                rel_score = ai_result.get("relevanceScore")
                try:
                    rel_score = float(rel_score) if rel_score is not None else None
                except (TypeError, ValueError):
                    rel_score = None
                combined_data.update(
                    {
                        "ai_category": ai_result.get("category"),
                        "ai_sub_category": ai_result.get("subCategory"),
                        "ai_keywords": json.dumps(ai_result.get("keywords", [])),
                        "ai_summary": ai_result.get("summary"),
                        "ai_is_potential_idea": int(ai_result.get("isPotentialIdea", False)),
                        "ai_reasoning": ai_result.get("reasoning"),
                        "ai_raw_response": json.dumps(ai_result),
                        "ai_relevance_score": rel_score,
                        "ai_relevance_reason": ai_result.get("relevanceReason"),
                        "ai_focus_snapshot": user_focus,
                        "ai_is_noise": int(bool(ai_result.get("isNoise", False))),
                        "is_processed_by_ai": 1,
                        "last_ai_processing_at": int(time.time()),
                    }
                )
                mapped_results.append(combined_data)
            else:
                logging.warning(f"Could not map AI result to original post: {ai_result}")

        logging.info(f"Successfully mapped {len(mapped_results)} posts.")
        return mapped_results

    def analyze_comments_batch(
        self, comments: list[dict], custom_prompt: str | None = None
    ) -> list[dict]:
        """
        Analyze a batch of comments using OpenAI-compatible API.

        Args:
            comments: List of comment dictionaries.
            custom_prompt: Optional custom prompt to use.

        Returns:
            List of comments with AI analysis results.
        """
        if not comments:
            return []

        # Build system prompt with schema
        system_prompt = custom_prompt or get_comment_analysis_prompt(include_schema=True)

        # Build user prompt with comments
        user_prompt_parts = ["Comments:\n"]
        comment_id_map = {comment["comment_id"]: comment for comment in comments}

        for comment in comments:
            user_prompt_parts.append(
                f"[COMMENT_ID_{comment['comment_id']}: {comment['comment_text']}]\n"
            )

        user_prompt = "".join(user_prompt_parts)

        try:
            logging.info(
                f"Analyzing {len(comments)} comments with OpenAI-compatible API ({self._model_name})..."
            )

            parsed = self.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
            )

            # Handle response that might be wrapped in an object
            analysis_results_list = _first_list_value(
                parsed,
                preferred_keys=("comments", "results", "data", "items"),
            )
            if not analysis_results_list:
                logging.error("OpenAI comment response contained no result list")
                return []

            return self._map_comment_results(analysis_results_list, comment_id_map)

        except RateLimitError as e:
            logging.error(f"Rate limit exceeded: {e}")
            return []
        except APIConnectionError as e:
            logging.error(f"API connection error: {e}")
            return []
        except APIError as e:
            logging.error(f"API error during comment analysis: {e}")
            return []
        except Exception as e:
            logging.error(f"Unexpected error during comment analysis: {type(e).__name__}: {e}")
            return []

    def _map_comment_results(self, ai_results: list[dict], comment_id_map: dict) -> list[dict]:
        """Map AI results back to original comments."""
        mapped_results = []

        for ai_result in ai_results:
            original_comment = None
            comment_id_from_ai = ai_result.get("comment_id")

            if comment_id_from_ai and str(comment_id_from_ai).startswith("COMMENT_ID_"):
                try:
                    original_id = int(str(comment_id_from_ai).replace("COMMENT_ID_", ""))
                    if original_id in comment_id_map:
                        original_comment = comment_id_map[original_id]
                except (ValueError, IndexError) as e:
                    logging.warning(f"Invalid commentId format: {comment_id_from_ai}. Error: {e}")

            if original_comment:
                combined_data = original_comment.copy()
                combined_data.update(
                    {
                        "ai_comment_category": ai_result.get("category"),
                        "ai_comment_sentiment": ai_result.get("sentiment"),
                        "ai_comment_keywords": json.dumps(ai_result.get("keywords", [])),
                        "ai_comment_raw_response": json.dumps(ai_result),
                    }
                )
                mapped_results.append(combined_data)
            else:
                logging.warning(f"Could not map AI result to comment: {ai_result}")

        logging.info(f"Successfully analyzed and mapped {len(mapped_results)} comments.")
        return mapped_results

    # ------------------------------------------------------------------
    # Context-aware joint analysis (post + its comments).
    # ------------------------------------------------------------------

    def analyze_post_with_comments(
        self,
        post: dict,
        comments: list[dict],
        user_focus: str | None = None,
    ) -> dict:
        """Analyze ONE post and its comments together so comments are scored
        in the post's context.

        Args:
            post: dict with at least 'internal_post_id' and 'post_content_raw'.
            comments: list of dicts with 'comment_id' and 'comment_text'.
            user_focus: optional free-text focus to bias relevance scoring.

        Returns:
            dict with two keys:
              - 'post': mapped post dict with AI fields (or None on failure)
              - 'comments': list of mapped comment dicts (possibly empty)
            On total failure, both are empty/None and the caller should treat
            that as a batch failure for retry-tracking purposes.
        """
        if not post:
            return {"post": None, "comments": []}

        comments = comments or []
        system_prompt = get_comments_in_post_context_prompt(
            include_schema=True, user_focus=user_focus
        )

        post_id = post.get("internal_post_id")
        post_content = (post.get("post_content_raw") or "").strip()

        user_parts = [
            f"[POST_ID_{post_id}]\n{post_content}\n\n",
            "[COMMENTS UNDER THIS POST]\n",
        ]
        comment_id_map: dict = {}
        if comments:
            for c in comments:
                cid = c.get("comment_id")
                comment_id_map[cid] = c
                user_parts.append(f"[COMMENT_ID_{cid}]: {(c.get('comment_text') or '').strip()}\n")
        else:
            user_parts.append("(no comments yet)\n")
        user_prompt = "".join(user_parts)

        try:
            logging.info(
                f"Joint analysis: post {post_id} + {len(comments)} comments ({self._model_name})..."
            )
            response = self.client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
            )
            if not response.choices:
                logging.error("Joint analysis: API returned no choices")
                return {"post": None, "comments": []}

            content = response.choices[0].message.content or ""
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as e:
                logging.error(f"Joint analysis JSON parse error: {e}")
                try:
                    parsed = extract_json_object(content)
                except ValueError:
                    return {"post": None, "comments": []}

            return self._map_joint_result(parsed, post, comment_id_map, user_focus)

        except RateLimitError as e:
            logging.error(f"Joint analysis rate limit: {e}")
            return {"post": None, "comments": []}
        except APIConnectionError as e:
            logging.error(f"Joint analysis connection error: {e}")
            return {"post": None, "comments": []}
        except APIError as e:
            logging.error(f"Joint analysis API error: {e}")
            return {"post": None, "comments": []}
        except Exception as e:
            logging.error(f"Joint analysis unexpected error: {type(e).__name__}: {e}")
            return {"post": None, "comments": []}

    def _map_joint_result(
        self,
        parsed: dict,
        post: dict,
        comment_id_map: dict,
        user_focus: str | None,
    ) -> dict:
        """Translate the joint-analysis JSON into DB-ready dicts."""
        out_post = None
        out_comments: list[dict] = []
        now = int(time.time())

        post_block = parsed.get("post") if isinstance(parsed, dict) else None
        if isinstance(post_block, dict):
            try:
                rel = post_block.get("relevanceScore")
                rel = float(rel) if rel is not None else None
            except (TypeError, ValueError):
                rel = None
            mapped = post.copy()
            mapped.update(
                {
                    "ai_category": post_block.get("category"),
                    "ai_sub_category": post_block.get("subCategory"),
                    "ai_keywords": json.dumps(post_block.get("keywords", [])),
                    "ai_summary": post_block.get("summary"),
                    "ai_is_potential_idea": int(bool(post_block.get("isPotentialIdea", False))),
                    "ai_reasoning": post_block.get("relevanceReason")
                    or post_block.get("reasoning"),
                    "ai_raw_response": json.dumps(post_block),
                    "ai_relevance_score": rel,
                    "ai_relevance_reason": post_block.get("relevanceReason"),
                    "ai_focus_snapshot": user_focus,
                    "ai_is_noise": int(bool(post_block.get("isNoise", False))),
                    "is_processed_by_ai": 1,
                    "last_ai_processing_at": now,
                }
            )
            out_post = mapped

        comments_block = parsed.get("comments") if isinstance(parsed, dict) else None
        if isinstance(comments_block, list):
            for ai_c in comments_block:
                if not isinstance(ai_c, dict):
                    continue
                cid_raw = ai_c.get("comment_id") or ai_c.get("commentId")
                cid = None
                if isinstance(cid_raw, str) and cid_raw.startswith("COMMENT_ID_"):
                    try:
                        cid = int(cid_raw.replace("COMMENT_ID_", ""))
                    except ValueError:
                        cid = None
                elif isinstance(cid_raw, int):
                    cid = cid_raw
                original = comment_id_map.get(cid) if cid is not None else None
                if not original:
                    logging.debug(f"Joint analysis: cannot map comment {cid_raw}")
                    continue
                try:
                    rel = ai_c.get("relevanceScore")
                    rel = float(rel) if rel is not None else None
                except (TypeError, ValueError):
                    rel = None
                mapped_c = original.copy()
                mapped_c.update(
                    {
                        "ai_comment_category": ai_c.get("category"),
                        "ai_comment_sentiment": ai_c.get("sentiment"),
                        "ai_comment_keywords": json.dumps(ai_c.get("keywords", [])),
                        "ai_comment_raw_response": json.dumps(ai_c),
                        "ai_relevance_score": rel,
                        "ai_relevance_reason": ai_c.get("relevanceReason"),
                        "ai_focus_snapshot": user_focus,
                        "ai_is_noise": int(bool(ai_c.get("isNoise", False))),
                        "ai_role_in_thread": ai_c.get("role_in_thread"),
                        "ai_post_relation": ai_c.get("post_relation"),
                        "ai_useful_excerpt": ai_c.get("useful_excerpt"),
                    }
                )
                out_comments.append(mapped_c)

        logging.info(
            f"Joint analysis mapped: post={'yes' if out_post else 'no'}, "
            f"comments={len(out_comments)}/{len(comment_id_map)}"
        )
        return {"post": out_post, "comments": out_comments}
