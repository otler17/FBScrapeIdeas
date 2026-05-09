"""User-focus management.

A "focus" is a free-text hint from the user describing what they're looking
for in the data — for example "small-business invoicing pain points" or
"unmet needs around language tutoring for kids".

The focus is *guidance*, not a filter. The AI is instructed to score every
piece of content for relevance against the focus while still surfacing
tangentially-useful information. The active focus is persisted in the
UserFocus table so it survives restarts and is auditable.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from typing import Optional

logger = logging.getLogger(__name__)


def get_active_focus(conn: sqlite3.Connection) -> Optional[str]:
    """Return the currently active focus text, or None."""
    try:
        row = conn.execute(
            "SELECT focus_text FROM UserFocus "
            "WHERE is_active = 1 ORDER BY focus_id DESC LIMIT 1"
        ).fetchone()
    except sqlite3.Error as e:
        logger.debug(f"get_active_focus: {e}")
        return None
    if not row:
        return None
    return row[0]


def set_active_focus(conn: sqlite3.Connection, focus_text: str) -> Optional[int]:
    """Deactivate any prior focus, insert a new active row. Returns focus_id."""
    text = (focus_text or "").strip()
    if not text:
        logger.warning("set_active_focus: empty text; ignoring")
        return None
    try:
        cursor = conn.cursor()
        cursor.execute("UPDATE UserFocus SET is_active = 0 WHERE is_active = 1")
        cursor.execute(
            "INSERT INTO UserFocus (focus_text, is_active, last_used_at) "
            "VALUES (?, 1, ?)",
            (text, int(time.time())),
        )
        conn.commit()
        focus_id = cursor.lastrowid
        logger.info(f"Active focus set (#{focus_id}): {text[:80]}")
        return focus_id
    except sqlite3.Error as e:
        logger.error(f"set_active_focus failed: {e}")
        conn.rollback()
        return None


def clear_active_focus(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("UPDATE UserFocus SET is_active = 0 WHERE is_active = 1")
        conn.commit()
        logger.info("Active focus cleared.")
        return True
    except sqlite3.Error as e:
        logger.error(f"clear_active_focus failed: {e}")
        return False


def list_focuses(conn: sqlite3.Connection, limit: int = 20) -> list[dict]:
    try:
        rows = conn.execute(
            "SELECT focus_id, focus_text, created_at, last_used_at, is_active "
            "FROM UserFocus ORDER BY focus_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as e:
        logger.error(f"list_focuses failed: {e}")
        return []


def touch_focus_used(conn: sqlite3.Connection) -> None:
    """Bump last_used_at on the active focus (called when a run uses it)."""
    try:
        conn.execute(
            "UPDATE UserFocus SET last_used_at = ? WHERE is_active = 1",
            (int(time.time()),),
        )
        conn.commit()
    except sqlite3.Error as e:
        logger.debug(f"touch_focus_used: {e}")


def prompt_for_focus_interactive(
    conn: sqlite3.Connection, allow_skip: bool = True
) -> Optional[str]:
    """Interactively ask the user for a focus.

    Returns the (possibly newly-set) active focus, or None if the user
    skips and no focus is currently active. Safe to call non-interactively:
    if stdin is not a tty, returns whatever active focus exists without
    prompting.
    """
    current = get_active_focus(conn)
    if not sys.stdin.isatty():
        if current is None:
            logger.info(
                "No active focus and non-interactive session — "
                "AI will use a general-usefulness lens."
            )
        return current

    print()
    print("=" * 60)
    print("  ANALYSIS FOCUS")
    print("=" * 60)
    if current:
        print(f"  Current focus: {current}")
        print("  Press Enter to keep, type new focus, or 'clear' to remove.")
    else:
        print("  No focus set. Tell me in simple terms what you're looking")
        print("  for and I'll bias my analysis toward that — but I'll still")
        print("  surface tangentially-useful info I find along the way.")
        print("  Examples:")
        print("    - 'SaaS pain points around invoicing for freelancers'")
        print("    - 'Unmet needs in language tutoring for kids'")
        print("    - 'Common frustrations with home internet in rural areas'")
        if allow_skip:
            print("  Press Enter to skip (general usefulness lens).")
    print("-" * 60)
    try:
        answer = input("  Focus> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return current

    if not answer:
        return current
    if answer.lower() in {"clear", "none", "off"}:
        clear_active_focus(conn)
        return None
    set_active_focus(conn, answer)
    return answer
