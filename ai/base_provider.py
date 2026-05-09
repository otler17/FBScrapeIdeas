"""
Base provider abstraction layer for AI services.

This module defines the abstract interface that all AI providers must implement,
enabling seamless switching between different AI backends (Gemini, OpenAI, etc.)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class PostCategorizationResult:
    """Result of post categorization by AI."""

    post_id: str
    category: str
    sub_category: str | None
    keywords: list[str]
    summary: str
    is_potential_idea: bool
    reasoning: str
    raw_response: dict[str, Any]


@dataclass
class CommentAnalysisResult:
    """Result of comment analysis by AI."""

    comment_id: str
    category: str
    sentiment: str
    keywords: list[str]
    raw_response: dict[str, Any]


class AIProvider(ABC):
    """
    Abstract base class for AI providers.

    All AI providers (Gemini, OpenAI, etc.) must implement this interface
    to ensure consistent behavior across different backends.
    """

    def __init__(self, model: str | None = None):
        """
        Initialize the AI provider.

        Args:
            model: The model identifier to use. If None, use provider default.
        """
        self.model = model

    @abstractmethod
    async def analyze_posts_batch(
        self,
        posts: list[dict],
        custom_prompt: str | None = None,
        user_focus: str | None = None,
    ) -> list[dict]:
        """
        Analyze a batch of posts and return categorization results.

        Args:
            posts: List of dictionaries containing 'internal_post_id' and 'post_content_raw'.
            custom_prompt: Optional custom prompt to override default.
            user_focus: Optional focus text used for relevance scoring.

        Returns:
            List of dictionaries with original post data plus AI categorization results.
        """
        pass

    @abstractmethod
    def analyze_comments_batch(
        self, comments: list[dict], custom_prompt: str | None = None
    ) -> list[dict]:
        """
        Analyze a batch of comments and return analysis results.

        Args:
            comments: List of dictionaries containing 'comment_id' and 'comment_text'.
            custom_prompt: Optional custom prompt to override default.

        Returns:
            List of dictionaries with original comment data plus AI analysis results.
        """
        pass

    @abstractmethod
    def list_available_models(self) -> list[str]:
        """
        List all available models for this provider.

        Returns:
            List of model identifiers.
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """
        Get the current model name/identifier being used.

        Returns:
            Current model identifier string.
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """
        Get the provider name (e.g., 'gemini', 'openai').

        Returns:
            Provider name string.
        """
        pass

    def analyze_post_with_comments(
        self,
        post: dict,
        comments: list[dict],
        user_focus: str | None = None,
    ) -> dict:
        """Joint analysis: post and its comments together so comments are
        scored *in the post's context*.

        Default raises NotImplementedError; concrete providers should override
        for context-aware results. Callers MUST gracefully fall back to the
        per-batch path if this raises.

        Returns:
            {"post": mapped_post_dict | None, "comments": [mapped_comment, ...]}
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement analyze_post_with_comments"
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None = None,
        temperature: float = 0.2,
    ) -> dict:
        """
        Run a one-shot completion that returns a JSON object.

        Subclasses MUST implement this. The default raises NotImplementedError
        to keep the abstract surface narrow while still allowing legacy
        providers to function for the existing batch flows.

        Implementations should:
          - try the provider's native JSON mode first
          - on parse failure, fall back to multi-strategy text extraction
            (raw json.loads, fenced ```json``` block, first {...} substring)
          - raise specific exceptions for transient failures (rate-limit,
            network) so callers can retry; raise ValueError on unrecoverable
            parse errors.

        Args:
            system_prompt: Instructions / role for the model.
            user_prompt: The user-side message, possibly containing untrusted
                content delimited by <UNTRUSTED_USER_CONTENT> tags.
            response_schema: Optional JSON schema (advisory; not all providers
                enforce it).
            temperature: Sampling temperature; default 0.2 for determinism.

        Returns:
            Parsed JSON object (dict). Lists are wrapped as {"items": [...]}
            so the return type stays consistent.

        Raises:
            ValueError: parse error after all fallbacks failed.
            RuntimeError: unrecoverable provider error (auth, etc.)
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement complete_json"
        )
