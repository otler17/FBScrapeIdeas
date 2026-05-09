import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from ai.autofocus import build_auto_focus_report, collect_auto_focus_context
from database.crud import (
    get_latest_auto_focus_report,
    save_auto_focus_report,
)


class FakeProvider:
    def complete_json(self, system_prompt, user_prompt, response_schema=None, temperature=0.2):
        return {
            "focus_text": "Find urgent service requests and repeated customer pain points.",
            "executive_summary": "People repeatedly ask for help finding trusted local providers.",
            "opportunities": [
                {
                    "title": "Trusted local provider shortlist",
                    "audience": "Busy local customers",
                    "problem": "They need vetted recommendations quickly.",
                    "evidence": ["Need a reliable seamstress today"],
                    "source_post_ids": [1],
                    "suggested_offer": "Curated provider directory with request templates.",
                    "why_now": "Repeated urgent asks signal active demand.",
                    "confidence": 0.82,
                    "tags": ["local-services", "urgent-demand"],
                    "next_validation_steps": ["Interview requesters about decision criteria"],
                }
            ],
            "knowledge_graph": {
                "themes": ["service discovery"],
                "audiences": ["local customers"],
                "pain_points": ["finding trusted providers"],
                "entities": [{"name": "seamstress", "type": "topic", "notes": "common need"}],
            },
            "open_questions": ["Which criteria define trusted?"],
        }


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE Groups (
            group_id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_name TEXT,
            group_url TEXT
        );
        CREATE TABLE Posts (
            internal_post_id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_id INTEGER,
            post_url TEXT,
            post_author_name TEXT,
            post_content_raw TEXT,
            posted_at TEXT,
            scraped_at INTEGER,
            ai_category TEXT,
            ai_summary TEXT,
            ai_keywords TEXT,
            ai_is_potential_idea INTEGER,
            ai_relevance_score REAL,
            ai_relevance_reason TEXT,
            ai_is_noise INTEGER DEFAULT 0
        );
        CREATE TABLE Comments (
            comment_id INTEGER PRIMARY KEY AUTOINCREMENT,
            internal_post_id INTEGER,
            commenter_name TEXT,
            comment_text TEXT,
            ai_relevance_score REAL,
            ai_role_in_thread TEXT,
            ai_post_relation TEXT,
            ai_useful_excerpt TEXT,
            ai_is_noise INTEGER DEFAULT 0
        );
        CREATE TABLE AutoFocusReports (
            report_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            focus_text TEXT NOT NULL,
            executive_summary TEXT,
            opportunities_json TEXT NOT NULL,
            knowledge_graph_json TEXT,
            open_questions_json TEXT,
            sample_post_count INTEGER DEFAULT 0,
            obsidian_path TEXT,
            raw_response_json TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO Groups (group_name, group_url) VALUES (?, ?)",
        ("Local Help", "https://facebook.com/groups/local"),
    )
    conn.execute(
        """
        INSERT INTO Posts (
            group_id, post_url, post_author_name, post_content_raw, posted_at,
            scraped_at, ai_category, ai_summary, ai_keywords,
            ai_is_potential_idea, ai_relevance_score, ai_relevance_reason
        ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "https://facebook.com/groups/local/posts/1",
            "A Customer",
            "Need a reliable seamstress today for a last-minute repair.",
            "2026-01-01",
            1,
            "Problem Statement",
            "Customer needs urgent local sewing help.",
            json.dumps(["sewing", "urgent"]),
            1,
            0.91,
            "Urgent buyer intent.",
        ),
    )
    conn.execute(
        """
        INSERT INTO Comments (
            internal_post_id, commenter_name, comment_text, ai_relevance_score,
            ai_role_in_thread, ai_post_relation, ai_useful_excerpt
        ) VALUES (1, ?, ?, ?, ?, ?, ?)
        """,
        (
            "Neighbor",
            "Try Sara on Main Street, she fixed mine same day.",
            0.8,
            "answers",
            "on_topic",
            "Recommendation for same-day seamstress.",
        ),
    )
    conn.commit()
    return conn


class AutoFocusTests(unittest.TestCase):
    def test_collect_context_includes_posts_and_comments(self):
        conn = make_conn()
        try:
            context = collect_auto_focus_context(conn, sample_limit=10, comments_per_post=2)
        finally:
            conn.close()

        self.assertEqual(len(context), 1)
        self.assertEqual(context[0]["post_id"], 1)
        self.assertEqual(context[0]["comments"][0]["role"], "answers")

    def test_build_report_writes_obsidian_and_can_be_persisted(self):
        conn = make_conn()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                report = build_auto_focus_report(
                    conn,
                    FakeProvider(),
                    sample_limit=10,
                    comments_per_post=2,
                    output_dir=tmp,
                )
                report_id = save_auto_focus_report(conn, report)
                latest = get_latest_auto_focus_report(conn)
            finally:
                conn.close()

            vault = Path(report["obsidian_path"])
            self.assertTrue((vault / "Index.md").exists())
            self.assertTrue((vault / "Knowledge Graph.md").exists())
            self.assertEqual(report_id, 1)
            self.assertEqual(
                latest["opportunities"][0]["title"], "Trusted local provider shortlist"
            )


if __name__ == "__main__":
    unittest.main()
