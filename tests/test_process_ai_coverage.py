import asyncio
import sqlite3
import unittest
from unittest.mock import patch

from agent.tools import tool_process_ai
from main import handle_process_ai_command


class NoCloseConnection:
    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def close(self):
        pass


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE Posts (
            internal_post_id INTEGER PRIMARY KEY,
            group_id INTEGER,
            facebook_post_id TEXT,
            post_url TEXT,
            post_content_raw TEXT,
            post_author_name TEXT,
            post_author_profile_pic_url TEXT,
            post_image_url TEXT,
            posted_at TEXT,
            scraped_at INTEGER,
            ai_category TEXT,
            ai_sub_category TEXT,
            ai_keywords TEXT,
            ai_summary TEXT,
            ai_is_potential_idea INTEGER DEFAULT 0,
            ai_reasoning TEXT,
            ai_raw_response TEXT,
            is_processed_by_ai INTEGER DEFAULT 0,
            last_ai_processing_at INTEGER,
            ai_relevance_score REAL,
            ai_relevance_reason TEXT,
            ai_focus_snapshot TEXT,
            ai_is_noise INTEGER DEFAULT 0,
            ai_last_attempted_at INTEGER,
            ai_attempt_count INTEGER DEFAULT 0,
            ai_last_error TEXT
        );
        CREATE TABLE Comments (
            comment_id INTEGER PRIMARY KEY,
            internal_post_id INTEGER,
            comment_text TEXT,
            ai_comment_category TEXT,
            ai_comment_sentiment TEXT,
            ai_comment_keywords TEXT,
            ai_comment_raw_response TEXT,
            is_processed_by_ai_comment INTEGER DEFAULT 0,
            last_ai_processing_at_comment INTEGER,
            ai_relevance_score REAL,
            ai_relevance_reason TEXT,
            ai_focus_snapshot TEXT,
            ai_is_noise INTEGER DEFAULT 0,
            ai_role_in_thread TEXT,
            ai_post_relation TEXT,
            ai_useful_excerpt TEXT,
            ai_last_attempted_at INTEGER,
            ai_attempt_count INTEGER DEFAULT 0,
            ai_last_error TEXT
        );
        CREATE TABLE AIResultsHistory (
            history_id INTEGER PRIMARY KEY,
            entity_type TEXT,
            entity_id INTEGER,
            ai_payload TEXT,
            source TEXT
        );
        """
    )
    conn.executemany(
        """
        INSERT INTO Posts (internal_post_id, group_id, post_content_raw)
        VALUES (?, 1, ?)
        """,
        [(1, "first sewing service post"), (2, "second sewing service post")],
    )
    conn.commit()
    return conn


class PartialMappingProvider:
    provider_name = "fake"

    def get_model_name(self):
        return "fake-model"

    async def analyze_posts_batch(self, posts, custom_prompt=None, user_focus=None):
        if len(posts) > 1:
            return [self._result(posts[0]["internal_post_id"])]
        return [self._result(posts[0]["internal_post_id"])]

    def analyze_post_with_comments(self, post, comments, user_focus=None):
        return {"post": None, "comments": []}

    def _result(self, post_id):
        return {
            "internal_post_id": post_id,
            "ai_category": "Problem Statement",
            "ai_sub_category": "sewing",
            "ai_keywords": ["sewing"],
            "ai_summary": "Needs sewing service.",
            "ai_is_potential_idea": 1,
            "ai_reasoning": "Service request.",
            "ai_raw_response": {"postId": f"POST_ID_{post_id}"},
            "ai_relevance_score": 0.8,
            "ai_relevance_reason": "Relevant service offer/request.",
            "ai_is_noise": 0,
        }


class FocusChangingProvider:
    provider_name = "fake"

    def get_model_name(self):
        return "fake-model"

    async def analyze_posts_batch(self, posts, custom_prompt=None, user_focus=None):
        return [self._result(post["internal_post_id"], user_focus) for post in posts]

    def analyze_post_with_comments(self, post, comments, user_focus=None):
        return {"post": None, "comments": []}

    def _result(self, post_id, user_focus):
        return {
            "internal_post_id": post_id,
            "ai_category": "Contact Extraction",
            "ai_sub_category": "phone_numbers",
            "ai_keywords": ["phone"],
            "ai_summary": f"Reprocessed for {user_focus}.",
            "ai_is_potential_idea": 0,
            "ai_reasoning": "Forced reprocess under new focus.",
            "ai_raw_response": {"postId": f"POST_ID_{post_id}"},
            "ai_relevance_score": 0.95,
            "ai_relevance_reason": "Matches new focus.",
            "ai_focus_snapshot": user_focus,
            "ai_is_noise": 0,
        }


class ProcessAICoverageTests(unittest.TestCase):
    def test_partial_post_mapping_is_retried_and_summary_is_truthful(self):
        conn = make_conn()
        try:
            with (
                patch("main.get_db_connection", return_value=NoCloseConnection(conn)),
                patch("ai.provider_factory.get_ai_provider", return_value=PartialMappingProvider()),
                patch("main.sys.stdin.isatty", return_value=False),
            ):
                summary = asyncio.run(handle_process_ai_command())
            rows = conn.execute(
                "SELECT internal_post_id, is_processed_by_ai FROM Posts ORDER BY internal_post_id"
            ).fetchall()
        finally:
            conn.close()

        self.assertEqual([row["is_processed_by_ai"] for row in rows], [1, 1])
        self.assertTrue(summary["all_done"])
        self.assertEqual(summary["posts_processed"], 2)
        self.assertEqual(summary["coverage_after"]["posts"]["remaining"], 0)

    def test_agent_process_ai_tool_returns_real_summary(self):
        summary = {"ok": True, "all_done": False, "coverage_after": {"posts": {"remaining": 3}}}

        async def fake_process_ai(group_id=None, retry_failed=True, force_reprocess=False):
            return summary

        result = tool_process_ai({"process_ai": fake_process_ai})

        self.assertFalse(result["all_done"])
        self.assertEqual(result["coverage_after"]["posts"]["remaining"], 3)

    def test_force_reprocess_reads_already_processed_posts_and_archives_history(self):
        conn = make_conn()
        conn.execute(
            """
            UPDATE Posts
            SET is_processed_by_ai = 1,
                ai_category = 'Old Category',
                ai_summary = 'Old summary',
                ai_keywords = '["old"]',
                ai_raw_response = '{}',
                last_ai_processing_at = 1
            WHERE internal_post_id = 1
            """
        )
        conn.execute(
            """
            UPDATE Posts
            SET is_processed_by_ai = 1,
                ai_category = 'Old Category',
                ai_summary = 'Old summary',
                ai_keywords = '["old"]',
                ai_raw_response = '{}',
                last_ai_processing_at = 1
            WHERE internal_post_id = 2
            """
        )
        conn.commit()

        try:
            with (
                patch("main.get_db_connection", return_value=NoCloseConnection(conn)),
                patch("ai.provider_factory.get_ai_provider", return_value=FocusChangingProvider()),
                patch("main.sys.stdin.isatty", return_value=False),
                patch("ai.focus.get_active_focus", return_value="Find all phone numbers"),
            ):
                summary = asyncio.run(handle_process_ai_command(force_reprocess=True))
            rows = conn.execute(
                """
                SELECT internal_post_id, ai_category, ai_focus_snapshot
                FROM Posts
                ORDER BY internal_post_id
                """
            ).fetchall()
            history_count = conn.execute("SELECT COUNT(*) FROM AIResultsHistory").fetchone()[0]
        finally:
            conn.close()

        self.assertEqual([row["ai_category"] for row in rows], ["Contact Extraction"] * 2)
        self.assertEqual([row["ai_focus_snapshot"] for row in rows], ["Find all phone numbers"] * 2)
        self.assertEqual(history_count, 2)
        self.assertTrue(summary["all_done"])


if __name__ == "__main__":
    unittest.main()
