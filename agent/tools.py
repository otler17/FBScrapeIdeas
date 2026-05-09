"""Tool registry for the FB Scrape Ideas agent.

Each tool wraps an existing handler or DB query as a JSON-schema'd function
the LLM can call. Tools are split into READ_ONLY (safe to auto-execute) and
MUTATING (default: confirm with user). Results are JSON-serializable strings
returned to the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cli.menu_handler import get_ai_provider_status, validate_facebook_url


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    executor: Callable[..., Any]
    mutating: bool = False
    long_running: bool = False

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_safe(obj: Any, max_chars: int = 4000) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        s = str(obj)
    if len(s) > max_chars:
        s = s[: max_chars - 3] + "..."
    return s


def _open_conn():
    from database.crud import get_db_connection

    return get_db_connection()


# ---------------------------------------------------------------------------
# Read-only tool implementations
# ---------------------------------------------------------------------------


def tool_get_stats() -> dict:
    from database.stats_queries import get_all_statistics

    conn = _open_conn()
    try:
        s = get_all_statistics(conn) or {}
        # Coerce any sqlite3.Row lists into plain dicts/tuples
        if "posts_per_category" in s:
            s["posts_per_category"] = [
                (dict(r) if hasattr(r, "keys") else list(r)) for r in s["posts_per_category"]
            ]
        if "top_authors" in s:
            s["top_authors"] = [
                (dict(r) if hasattr(r, "keys") else list(r)) for r in s["top_authors"]
            ]
        cur = conn.execute(
            """
            SELECT
                COUNT(*) AS total_posts,
                SUM(CASE WHEN is_processed_by_ai=1 THEN 1 ELSE 0 END) AS processed_posts,
                SUM(CASE WHEN ai_is_noise=1 THEN 1 ELSE 0 END) AS noise_posts,
                AVG(CASE WHEN ai_relevance_score IS NOT NULL THEN ai_relevance_score END) AS avg_post_rel,
                SUM(CASE WHEN ai_is_potential_idea=1 THEN 1 ELSE 0 END) AS potential_ideas
            FROM Posts
            """
        ).fetchone()
        s.update(dict(cur) if cur else {})
        cur2 = conn.execute(
            """
            SELECT
                COUNT(*) AS total_comments,
                SUM(CASE WHEN ai_comment_category IS NOT NULL THEN 1 ELSE 0 END) AS processed_comments,
                AVG(CASE WHEN ai_relevance_score IS NOT NULL THEN ai_relevance_score END) AS avg_comment_rel
            FROM Comments
            """
        ).fetchone()
        if cur2:
            s["avg_comment_rel"] = cur2["avg_comment_rel"]
            s["processed_comments"] = cur2["processed_comments"]
        try:
            from database.crud import get_ai_processing_coverage

            s["ai_coverage"] = get_ai_processing_coverage(conn)
        except Exception as exc:
            s["ai_coverage_error"] = f"{type(exc).__name__}: {exc}"
        return s
    finally:
        conn.close()


def tool_get_focus() -> dict:
    from ai.focus import get_active_focus, list_focuses

    conn = _open_conn()
    try:
        return {
            "active": get_active_focus(conn),
            "history": [dict(f) for f in (list_focuses(conn, limit=10) or [])],
        }
    finally:
        conn.close()


def tool_list_groups() -> list:
    from database.crud import list_groups

    conn = _open_conn()
    try:
        return [dict(g) for g in (list_groups(conn) or [])]
    finally:
        conn.close()


def tool_provider_health() -> dict:
    from cli.tui import _provider_health

    p = get_ai_provider_status()
    health, detail = _provider_health(p.get("base_url"))
    return {
        "provider": p.get("provider"),
        "model": p.get("model"),
        "base_url": p.get("base_url"),
        "api_key_configured": p.get("api_key_configured"),
        "health": health,
        "detail": detail,
    }


def tool_search_posts(
    keyword: str | None = None,
    category: str | None = None,
    only_ideas: bool = False,
    min_relevance: float | None = None,
    exclude_noise: bool = True,
    limit: int = 20,
) -> list:
    conn = _open_conn()
    try:
        q = [
            "SELECT internal_post_id, post_author_name, ai_category, ai_summary,",
            "       ai_is_potential_idea, ai_relevance_score, ai_relevance_reason,",
            "       ai_is_noise, post_content_raw",
            "FROM Posts WHERE 1=1",
        ]
        params: list[Any] = []
        if keyword:
            q.append("AND (post_content_raw LIKE ? OR ai_summary LIKE ? OR ai_keywords LIKE ?)")
            kw = f"%{keyword}%"
            params.extend([kw, kw, kw])
        if category:
            q.append("AND ai_category = ?")
            params.append(category)
        if only_ideas:
            q.append("AND ai_is_potential_idea = 1")
        if min_relevance is not None:
            q.append("AND ai_relevance_score >= ?")
            params.append(float(min_relevance))
        if exclude_noise:
            q.append("AND COALESCE(ai_is_noise, 0) = 0")
        q.append("ORDER BY COALESCE(ai_relevance_score, 0) DESC, internal_post_id DESC LIMIT ?")
        params.append(int(limit))
        rows = conn.execute(" ".join(q), params).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            content = d.pop("post_content_raw") or ""
            d["snippet"] = content[:200] + ("..." if len(content) > 200 else "")
            results.append(d)
        return results
    finally:
        conn.close()


def tool_read_post(post_id: int, max_comments: int = 30) -> dict:
    conn = _open_conn()
    try:
        post = conn.execute("SELECT * FROM Posts WHERE internal_post_id = ?", (post_id,)).fetchone()
        if not post:
            return {"error": f"post {post_id} not found"}
        comments = conn.execute(
            """
            SELECT comment_id, commenter_name, comment_text,
                   ai_comment_category, ai_comment_sentiment,
                   ai_relevance_score, ai_role_in_thread, ai_post_relation,
                   ai_useful_excerpt, ai_is_noise
            FROM Comments WHERE internal_post_id = ?
            ORDER BY COALESCE(ai_relevance_score, 0) DESC LIMIT ?
            """,
            (post_id, max_comments),
        ).fetchall()
        return {
            "post": dict(post),
            "comments": [dict(c) for c in comments],
            "comment_count_returned": len(comments),
        }
    finally:
        conn.close()


def tool_top_categories(limit: int = 10) -> list:
    conn = _open_conn()
    try:
        rows = conn.execute(
            """
            SELECT ai_category, COUNT(*) AS n,
                   AVG(ai_relevance_score) AS avg_rel,
                   SUM(CASE WHEN ai_is_potential_idea=1 THEN 1 ELSE 0 END) AS ideas
            FROM Posts WHERE ai_category IS NOT NULL
            GROUP BY ai_category ORDER BY n DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def tool_latest_auto_focus() -> dict:
    from database.crud import get_latest_auto_focus_report

    conn = _open_conn()
    try:
        report = get_latest_auto_focus_report(conn)
        return report or {"message": "No auto-focus report has been generated yet."}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Mutating tool implementations
# ---------------------------------------------------------------------------


def tool_set_focus(text: str) -> dict:
    from ai.focus import set_active_focus

    conn = _open_conn()
    try:
        set_active_focus(conn, text)
        return {"ok": True, "active_focus": text}
    finally:
        conn.close()


def tool_clear_focus() -> dict:
    from ai.focus import clear_active_focus

    conn = _open_conn()
    try:
        clear_active_focus(conn)
        return {"ok": True}
    finally:
        conn.close()


def tool_add_group(name: str, url: str, handlers: dict) -> dict:
    if not validate_facebook_url(url):
        return {"ok": False, "error": "invalid Facebook group URL"}
    handlers["add_group"](name, url)
    return {"ok": True, "name": name, "url": url}


def tool_scrape_group(
    handlers: dict,
    group_url: str | None = None,
    group_id: int | None = None,
    num_posts: int = 20,
    headless: bool = True,
) -> dict:
    if not (group_url or group_id):
        return {"ok": False, "error": "need group_url or group_id"}
    if group_url and not validate_facebook_url(group_url):
        return {"ok": False, "error": "invalid Facebook group URL"}
    handlers["scrape"](
        group_url=group_url,
        group_id=group_id,
        num_posts=int(num_posts),
        headless=bool(headless),
    )
    return {"ok": True, "scraped": True}


def tool_process_ai(
    handlers: dict,
    group_id: int | None = None,
    retry_failed: bool = True,
    force_reprocess: bool = False,
) -> dict:
    summary = asyncio.run(
        handlers["process_ai"](
            group_id,
            retry_failed=bool(retry_failed),
            force_reprocess=bool(force_reprocess),
        )
    )
    if not summary:
        return {
            "ok": False,
            "processed": False,
            "warning": "process_ai returned no summary; do not claim full analysis.",
        }
    return summary


def tool_auto_focus(
    handlers: dict,
    sample_limit: int = 80,
    comments_per_post: int = 6,
    activate: bool = True,
) -> dict:
    report = handlers["auto_focus"](
        sample_limit=int(sample_limit),
        comments_per_post=int(comments_per_post),
        output_dir="exports/obsidian",
        activate=bool(activate),
    )
    if not report:
        return {"ok": False, "error": "auto-focus did not produce a report"}
    return {
        "ok": True,
        "report_id": report.get("report_id"),
        "focus_text": report.get("focus_text"),
        "opportunities": report.get("opportunities", [])[:8],
        "obsidian_path": report.get("obsidian_path"),
    }


def tool_export_data(
    handlers: dict,
    format: str = "json",
    output: str = "exports/agent_export",
    keyword: str | None = None,
    category: str | None = None,
    only_ideas: bool = False,
) -> dict:
    args = type(
        "Args",
        (),
        {
            "format": format,
            "output": output,
            "entity": "all",
            "category": category,
            "start_date": None,
            "end_date": None,
            "post_author": None,
            "comment_author": None,
            "keyword": keyword,
            "min_comments": None,
            "max_comments": None,
            "is_idea": bool(only_ideas),
        },
    )()
    handlers["export"](args)
    return {"ok": True, "format": format, "output": output}


def tool_export_intent_csv(
    handlers: dict,
    query: str,
    output: str = "exports/agent_intent_csv",
    group_id: int | None = None,
    keyword: str | None = None,
    category: str | None = None,
    only_ideas: bool = False,
    limit: int = 200,
    min_score: float = 0.6,
    include_irrelevant: bool = False,
    no_comments: bool = False,
) -> dict:
    args = type(
        "Args",
        (),
        {
            "query": query,
            "output": output,
            "group_id": group_id,
            "keyword": keyword,
            "category": category,
            "only_ideas": bool(only_ideas),
            "min_ai_relevance": None,
            "include_noise": False,
            "limit": int(limit),
            "min_score": float(min_score),
            "include_irrelevant": bool(include_irrelevant),
            "no_comments": bool(no_comments),
        },
    )()
    return handlers["export_intent_csv"](args)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------


def build_tool_registry(handlers: dict) -> dict[str, Tool]:
    """Returns name → Tool dict, with mutating tools bound to live handlers."""
    tools: list[Tool] = [
        Tool(
            name="get_stats",
            description="Return database statistics: total posts/comments, AI coverage, "
            "noise count, average relevance, potential ideas, top authors, "
            "posts per category.",
            parameters={"type": "object", "properties": {}},
            executor=lambda: tool_get_stats(),
        ),
        Tool(
            name="get_focus",
            description="Return the currently active analysis focus and recent focus history.",
            parameters={"type": "object", "properties": {}},
            executor=lambda: tool_get_focus(),
        ),
        Tool(
            name="list_groups",
            description="List all tracked Facebook groups with their IDs, names, and URLs.",
            parameters={"type": "object", "properties": {}},
            executor=lambda: tool_list_groups(),
        ),
        Tool(
            name="provider_health",
            description="Check connectivity and configuration of the AI provider. "
            "Returns provider name, model, base URL, key status, and a "
            "live socket health check (ok/warn/dead/unknown).",
            parameters={"type": "object", "properties": {}},
            executor=lambda: tool_provider_health(),
        ),
        Tool(
            name="search_posts",
            description="Search and filter posts by keyword (in content/summary/keywords), "
            "category, ideas-only, minimum relevance score, etc. Sorted by "
            "relevance score descending. Returns up to `limit` posts with "
            "id, author, category, summary, relevance, and a 200-char snippet.",
            parameters={
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "free-text keyword (matches content, summary, keywords)",
                    },
                    "category": {"type": "string"},
                    "only_ideas": {"type": "boolean", "default": False},
                    "min_relevance": {
                        "type": "number",
                        "description": "0..1 floor on ai_relevance_score",
                    },
                    "exclude_noise": {"type": "boolean", "default": True},
                    "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                },
            },
            executor=lambda **kw: tool_search_posts(**kw),
        ),
        Tool(
            name="read_post",
            description="Fetch a single post by its internal_post_id with its top-relevance comments "
            "(role_in_thread, post_relation, useful_excerpt included).",
            parameters={
                "type": "object",
                "properties": {
                    "post_id": {"type": "integer"},
                    "max_comments": {
                        "type": "integer",
                        "default": 30,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "required": ["post_id"],
            },
            executor=lambda **kw: tool_read_post(**kw),
        ),
        Tool(
            name="top_categories",
            description="Return the top N AI categories with counts, average relevance, and idea counts.",
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "default": 10}},
            },
            executor=lambda **kw: tool_top_categories(**kw),
        ),
        Tool(
            name="latest_auto_focus",
            description="Return the latest persisted auto-focus opportunity report, including focus, "
            "opportunities, knowledge graph, and Obsidian vault path.",
            parameters={"type": "object", "properties": {}},
            executor=lambda: tool_latest_auto_focus(),
        ),
        # mutating
        Tool(
            name="set_focus",
            description="Set the active analysis focus (free text describing what the user is hunting for). "
            "All subsequent AI runs will score posts/comments against this focus. "
            "Use this when the user has clearly expressed a research interest.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            executor=lambda **kw: tool_set_focus(**kw),
            mutating=True,
        ),
        Tool(
            name="clear_focus",
            description="Clear the active analysis focus.",
            parameters={"type": "object", "properties": {}},
            executor=lambda: tool_clear_focus(),
            mutating=True,
        ),
        Tool(
            name="add_group",
            description="Add a new Facebook group to track. Requires a valid facebook.com/groups/<id> URL.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                },
                "required": ["name", "url"],
            },
            executor=lambda **kw: tool_add_group(handlers=handlers, **kw),
            mutating=True,
        ),
        Tool(
            name="scrape_group",
            description="Scrape posts and comments from a Facebook group. Provide either "
            "group_url (new group) or group_id (already tracked). Long-running.",
            parameters={
                "type": "object",
                "properties": {
                    "group_url": {"type": "string"},
                    "group_id": {"type": "integer"},
                    "num_posts": {"type": "integer", "default": 20},
                    "headless": {"type": "boolean", "default": True},
                },
            },
            executor=lambda **kw: tool_scrape_group(handlers=handlers, **kw),
            mutating=True,
            long_running=True,
        ),
        Tool(
            name="process_ai",
            description="Run context-aware AI on all unprocessed posts and comments. "
            "Uses the active focus (if any). Long-running. Optionally restrict to a group_id. "
            "Set force_reprocess=true to re-read already processed rows under a new focus. "
            "Returns truthful before/after coverage; only claim everything is analyzed if all_done=true.",
            parameters={
                "type": "object",
                "properties": {
                    "group_id": {"type": "integer"},
                    "retry_failed": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include rows inside retry backoff so a full retry can happen now.",
                    },
                    "force_reprocess": {
                        "type": "boolean",
                        "default": False,
                        "description": "Re-analyze all analyzable rows, including already processed rows, under the current focus.",
                    },
                },
            },
            executor=lambda **kw: tool_process_ai(handlers=handlers, **kw),
            mutating=True,
            long_running=True,
        ),
        Tool(
            name="auto_focus",
            description="Analyze existing scraped data to infer useful opportunities, set the generated "
            "focus active, persist a report, and write Obsidian-style markdown notes.",
            parameters={
                "type": "object",
                "properties": {
                    "sample_limit": {
                        "type": "integer",
                        "default": 80,
                        "minimum": 5,
                        "maximum": 200,
                    },
                    "comments_per_post": {
                        "type": "integer",
                        "default": 6,
                        "minimum": 0,
                        "maximum": 20,
                    },
                    "activate": {"type": "boolean", "default": True},
                },
            },
            executor=lambda **kw: tool_auto_focus(handlers=handlers, **kw),
            mutating=True,
            long_running=True,
        ),
        Tool(
            name="export_data",
            description="Export filtered posts/comments to CSV or JSON.",
            parameters={
                "type": "object",
                "properties": {
                    "format": {"type": "string", "enum": ["csv", "json"], "default": "json"},
                    "output": {"type": "string", "description": "output path (file or directory)"},
                    "keyword": {"type": "string"},
                    "category": {"type": "string"},
                    "only_ideas": {"type": "boolean", "default": False},
                },
                "required": ["output"],
            },
            executor=lambda **kw: tool_export_data(handlers=handlers, **kw),
            mutating=True,
        ),
        Tool(
            name="export_intent_csv",
            description=(
                "Generate a custom spreadsheet-ready CSV from existing scraped data using a "
                "plain-English report goal. Use this when the user describes exactly what "
                "columns/information they want, such as phone numbers, service providers, "
                "prices, locations, urgency, or contact details."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Plain-English CSV goal and desired fields.",
                    },
                    "output": {
                        "type": "string",
                        "default": "exports/agent_intent_csv",
                        "description": "CSV file path or output directory.",
                    },
                    "group_id": {"type": "integer"},
                    "keyword": {"type": "string"},
                    "category": {"type": "string"},
                    "only_ideas": {"type": "boolean", "default": False},
                    "limit": {
                        "type": "integer",
                        "default": 200,
                        "minimum": 1,
                        "maximum": 2000,
                    },
                    "min_score": {
                        "type": "number",
                        "default": 0.6,
                        "minimum": 0,
                        "maximum": 1,
                    },
                    "include_irrelevant": {"type": "boolean", "default": False},
                    "no_comments": {"type": "boolean", "default": False},
                },
                "required": ["query"],
            },
            executor=lambda **kw: tool_export_intent_csv(handlers=handlers, **kw),
            mutating=True,
            long_running=True,
        ),
    ]
    return {t.name: t for t in tools}


def execute_tool(tool: Tool, arguments: dict) -> str:
    try:
        result = tool.executor(**(arguments or {}))
        return _json_safe(result)
    except TypeError as exc:
        return _json_safe({"error": f"bad arguments: {exc}"})
    except Exception as exc:  # noqa: BLE001
        logging.exception("tool %s failed", tool.name)
        return _json_safe({"error": f"{type(exc).__name__}: {exc}"})
