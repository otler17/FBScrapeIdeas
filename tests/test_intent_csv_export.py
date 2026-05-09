import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent.tools import tool_export_intent_csv
from export.intent_csv_exporter import export_intent_csv_from_db


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE Groups (
            group_id INTEGER PRIMARY KEY,
            group_name TEXT,
            group_url TEXT
        );
        CREATE TABLE Posts (
            internal_post_id INTEGER PRIMARY KEY,
            group_id INTEGER,
            post_url TEXT,
            post_content_raw TEXT,
            post_author_name TEXT,
            posted_at TEXT,
            scraped_at TEXT,
            ai_category TEXT,
            ai_summary TEXT,
            ai_keywords TEXT,
            ai_is_potential_idea INTEGER DEFAULT 0,
            ai_relevance_score REAL,
            ai_is_noise INTEGER DEFAULT 0
        );
        CREATE TABLE Comments (
            comment_id INTEGER PRIMARY KEY,
            internal_post_id INTEGER,
            commenter_name TEXT,
            comment_text TEXT,
            comment_scraped_at TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO Groups (group_id, group_name, group_url) VALUES (1, 'Sewing Group', 'url')"
    )
    conn.executemany(
        """
        INSERT INTO Posts (
            internal_post_id, group_id, post_url, post_content_raw,
            post_author_name, posted_at, scraped_at, ai_is_noise
        ) VALUES (?, 1, ?, ?, ?, ?, ?, 0)
        """,
        [
            (
                1,
                "https://facebook.test/1",
                "I offer sewing and alteration service. Call 0555123456.",
                "Amina",
                "2026-05-01",
                "2026-05-01",
            ),
            (
                2,
                "https://facebook.test/2",
                "Selling a used chair, no sewing.",
                "Samir",
                "2026-04-30",
                "2026-04-30",
            ),
        ],
    )
    conn.execute(
        """
        INSERT INTO Comments (comment_id, internal_post_id, commenter_name, comment_text)
        VALUES (1, 1, 'Buyer', 'Where are you located?')
        """
    )
    conn.commit()
    return conn


class FakeProvider:
    def complete_json(self, system_prompt, user_prompt, temperature=0.2):
        if "Produce a JSON object with these fields" in user_prompt:
            return {
                "slug": "sewing-services",
                "relevance_criterion": "People offering sewing services or contacts.",
                "columns": [
                    {
                        "name": "service_type",
                        "description": "The sewing-related service offered",
                        "type": "string",
                    },
                    {
                        "name": "phone_number",
                        "description": "Any phone number or contact detail",
                        "type": "string",
                    },
                ],
                "include_keywords": ["sewing", "alteration", "service"],
                "exclude_keywords": [],
            }
        if "0555123456" in user_prompt:
            return {
                "is_relevant": True,
                "score": 0.93,
                "evidence_quote": "Call 0555123456",
                "reasoning": "The post offers sewing and includes a phone number.",
                "extracted": {
                    "service_type": "sewing and alterations",
                    "phone_number": "0555123456",
                },
            }
        return {
            "is_relevant": False,
            "score": 0.1,
            "evidence_quote": "",
            "reasoning": "Not a sewing service offer.",
            "extracted": {"service_type": "", "phone_number": ""},
        }


class IntentCsvExportTests(unittest.TestCase):
    def test_exports_text_described_csv_from_existing_database_rows(self):
        conn = make_conn()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                summary = export_intent_csv_from_db(
                    conn,
                    FakeProvider(),
                    query="Find people offering sewing services and their phone numbers",
                    output=tmp,
                    group_id=1,
                    limit=10,
                    relevant_only=True,
                    min_score=0.6,
                )

                self.assertTrue(summary["ok"])
                self.assertEqual(summary["rows_considered"], 2)
                self.assertEqual(summary["rows_written"], 1)
                self.assertEqual(summary["columns"], ["service_type", "phone_number"])

                output_path = Path(summary["output_path"])
                self.assertTrue(output_path.exists())
                self.assertTrue(Path(summary["schema_path"]).exists())

                with output_path.open(newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))

                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["group_name"], "Sewing Group")
                self.assertEqual(rows[0]["post_author_name"], "Amina")
                self.assertEqual(rows[0]["phone_number"], "0555123456")
                self.assertEqual(rows[0]["service_type"], "sewing and alterations")
        finally:
            conn.close()

    def test_agent_tool_passes_plain_english_csv_request_to_handler(self):
        captured = {}

        def fake_handler(args):
            captured["query"] = args.query
            captured["limit"] = args.limit
            captured["include_irrelevant"] = args.include_irrelevant
            return {"ok": True, "output_path": "exports/report.csv"}

        result = tool_export_intent_csv(
            {"export_intent_csv": fake_handler},
            query="Find sewing service phone numbers",
            limit=50,
            include_irrelevant=True,
        )

        self.assertEqual(result["output_path"], "exports/report.csv")
        self.assertEqual(captured["query"], "Find sewing service phone numbers")
        self.assertEqual(captured["limit"], 50)
        self.assertTrue(captured["include_irrelevant"])


if __name__ == "__main__":
    unittest.main()
