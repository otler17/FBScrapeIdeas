"""Rich terminal UI for FB Scrape Ideas.

A keyboard-driven dashboard that surfaces what's happening in the database,
the AI provider, and the active analysis focus — and routes the user into
the existing command handlers without making them remember menu numbers.

Single entry point: `run_dashboard(command_handlers)`.

Falls back to the legacy numbered menu if `rich` is not installed or the
caller passes `--legacy-menu`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import socket
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

try:  # rich is required, but degrade gracefully if it's somehow missing
    from rich import box
    from rich.align import Align
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )
    from rich.prompt import Confirm, Prompt
    from rich.rule import Rule
    from rich.table import Table
    from rich.text import Text

    RICH_AVAILABLE = True
except ImportError:  # pragma: no cover - degrade path
    RICH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Rotating tips — keep the dashboard alive between actions
# ---------------------------------------------------------------------------
TIPS = [
    "Set a focus with [bold cyan]f[/bold cyan] — the AI scores every post & comment against it.",
    "Off-topic ≠ noise. The AI only flags genuine gibberish; tangents get tagged as 'tangential'.",
    "[bold cyan]b[/bold cyan]rowse supports keyword & date filters — try a single word first, narrow down later.",
    "Re-running [bold cyan]a[/bold cyan]i is safe: only unprocessed rows are touched, and prior results are archived.",
    "[bold cyan]g[/bold cyan]roups: add a Facebook group URL once, then scrape it any time by id.",
    "Stuck on a dead tunnel? Settings → AI Provider lets you swap the base URL without leaving the app.",
    "Failed AI batches are remembered — they will be retried automatically next run.",
    "[bold cyan]e[/bold cyan]xport gives you CSV or JSON ready for spreadsheets or notebooks.",
    "Comments now know about their parent post — short replies get judged in context.",
    "Press [bold cyan]q[/bold cyan] anywhere to exit cleanly. Ctrl+C also works.",
    "Useful nuggets are stored as [italic]ai_useful_excerpt[/italic] — perfect for an 'ideas' export.",
    "[bold cyan]h[/bold cyan]ealth pings your AI base URL so you know before you run a 1000-call job.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _console() -> Console:
    return Console(highlight=False, soft_wrap=False)


def _fmt_int(n: Any) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(num: float, den: float) -> str:
    if not den:
        return "—"
    return f"{(num / den) * 100:.0f}%"


def _truncate(text: str, n: int) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def _provider_health(base_url: str | None, timeout: float = 2.0) -> tuple[str, str]:
    """Returns (status, detail) where status ∈ {ok, warn, dead, unknown}."""
    if not base_url:
        return "unknown", "no base URL configured"
    try:
        host = urlparse(base_url).hostname
        if not host:
            return "unknown", "could not parse host"
    except Exception:
        return "unknown", "could not parse url"
    try:
        sock = socket.create_connection((host, 443), timeout=timeout)
        sock.close()
        return "ok", host
    except TimeoutError:
        return "warn", f"{host} (timeout {timeout:.0f}s)"
    except OSError as exc:
        return "dead", f"{host} ({exc.__class__.__name__})"


def _gather_dashboard_data() -> dict:
    """Pull everything the dashboard cares about in one shot."""
    from ai.focus import get_active_focus
    from cli.menu_handler import get_ai_provider_status
    from database.crud import get_db_connection, get_latest_auto_focus_report, list_groups
    from database.stats_queries import get_all_statistics

    data: dict[str, Any] = {
        "stats": {},
        "groups": [],
        "focus": None,
        "provider": {},
        "ai_coverage": {},
        "auto_focus": None,
        "recent": [],
        "ts": datetime.now().strftime("%H:%M:%S"),
    }

    conn = None
    try:
        conn = get_db_connection()
        if conn:
            data["stats"] = get_all_statistics(conn) or {}
            data["groups"] = list_groups(conn) or []
            data["focus"] = get_active_focus(conn)
            cur = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN is_processed_by_ai=1 THEN 1 ELSE 0 END) AS processed_posts,
                    SUM(CASE WHEN ai_is_noise=1 THEN 1 ELSE 0 END) AS noise_posts,
                    AVG(CASE WHEN ai_relevance_score IS NOT NULL
                             THEN ai_relevance_score END) AS avg_post_rel,
                    COUNT(*) AS total
                FROM Posts
                """
            ).fetchone()
            if cur:
                data["ai_coverage"] = {
                    "processed_posts": cur["processed_posts"] or 0,
                    "noise_posts": cur["noise_posts"] or 0,
                    "avg_post_rel": cur["avg_post_rel"],
                    "total_posts": cur["total"] or 0,
                }
            cur2 = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN ai_comment_category IS NOT NULL THEN 1 ELSE 0 END) AS proc,
                    SUM(CASE WHEN ai_is_noise=1 THEN 1 ELSE 0 END) AS noise,
                    AVG(CASE WHEN ai_relevance_score IS NOT NULL
                             THEN ai_relevance_score END) AS avg_rel,
                    COUNT(*) AS total
                FROM Comments
                """
            ).fetchone()
            if cur2:
                data["ai_coverage"]["processed_comments"] = cur2["proc"] or 0
                data["ai_coverage"]["noise_comments"] = cur2["noise"] or 0
                data["ai_coverage"]["avg_comment_rel"] = cur2["avg_rel"]
                data["ai_coverage"]["total_comments"] = cur2["total"] or 0
            data["auto_focus"] = get_latest_auto_focus_report(conn)
            cur3 = conn.execute(
                """
                SELECT internal_post_id, post_content_raw, ai_category,
                       ai_relevance_score, ai_is_potential_idea, scraped_at
                FROM Posts
                ORDER BY scraped_at DESC
                LIMIT 5
                """
            ).fetchall()
            data["recent"] = [dict(r) for r in cur3] if cur3 else []
    except Exception as exc:  # noqa: BLE001
        logging.debug("dashboard data gather failed: %s", exc)
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass

    try:
        data["provider"] = get_ai_provider_status() or {}
    except Exception:
        data["provider"] = {}

    health, detail = _provider_health(data["provider"].get("base_url"))
    data["provider"]["_health"] = health
    data["provider"]["_health_detail"] = detail
    return data


# ---------------------------------------------------------------------------
# Renderers — each returns a renderable
# ---------------------------------------------------------------------------


def _render_header() -> Panel:
    title = Text("  FB SCRAPE IDEAS  ", style="bold black on cyan")
    sub = Text(" context-aware idea miner ", style="dim italic")
    return Panel(
        Align.center(Text.assemble(title, "  ", sub)),
        box=box.HEAVY,
        border_style="cyan",
        padding=(0, 1),
    )


def _render_stats(data: dict) -> Panel:
    s = data.get("stats", {}) or {}
    cov = data.get("ai_coverage", {}) or {}

    posts = s.get("total_posts", 0) or 0
    comments = s.get("total_comments", 0) or 0
    unprocessed_posts = s.get("unprocessed_posts", 0) or 0
    avg_cpp = s.get("avg_comments_per_post", 0) or 0
    proc_p = cov.get("processed_posts", 0)
    proc_c = cov.get("processed_comments", 0)
    noise_p = cov.get("noise_posts", 0)
    avg_rel_p = cov.get("avg_post_rel")
    avg_rel_c = cov.get("avg_comment_rel")

    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(justify="left", style="bold")
    table.add_column(justify="right")
    table.add_column(justify="left", style="bold")
    table.add_column(justify="right")

    def stat(label, value, color="white"):
        return Text(label, style="dim"), Text(value, style=color)

    rows = [
        (
            *stat("📰 Posts", _fmt_int(posts), "cyan"),
            *stat("💬 Comments", _fmt_int(comments), "cyan"),
        ),
        (
            *stat("🤖 Posts AI'd", f"{_fmt_int(proc_p)} ({_fmt_pct(proc_p, posts)})", "green"),
            *stat(
                "🤖 Comments AI'd", f"{_fmt_int(proc_c)} ({_fmt_pct(proc_c, comments)})", "green"
            ),
        ),
        (
            *stat(
                "⏳ Unprocessed posts",
                _fmt_int(unprocessed_posts),
                "yellow" if unprocessed_posts else "green",
            ),
            *stat("🔇 Noise posts", _fmt_int(noise_p), "magenta" if noise_p else "dim"),
        ),
        (
            *stat(
                "⭐ Avg post relevance",
                f"{avg_rel_p:.2f}" if avg_rel_p is not None else "—",
                "yellow",
            ),
            *stat(
                "⭐ Avg comment relevance",
                f"{avg_rel_c:.2f}" if avg_rel_c is not None else "—",
                "yellow",
            ),
        ),
        (
            *stat("🧵 Avg comments / post", f"{avg_cpp:.1f}" if avg_cpp else "—", "white"),
            *stat("👥 Tracked groups", _fmt_int(len(data.get("groups", []))), "white"),
        ),
    ]
    for r in rows:
        table.add_row(*r)
    return Panel(table, title="[bold]Snapshot[/bold]", border_style="bright_blue", box=box.ROUNDED)


def _render_focus(data: dict) -> Panel:
    focus = data.get("focus")
    if focus:
        body = Text.assemble(
            ("🎯  ", "bold yellow"),
            (focus, "bold white"),
            ("\n\n", ""),
            ("The AI is scoring every post & comment against this focus.\n", "dim"),
            ("Press ", "dim"),
            ("f", "bold cyan"),
            (" to change · ", "dim"),
            ("F", "bold cyan"),
            (" to clear", "dim"),
        )
        border = "yellow"
    else:
        body = Text.assemble(
            ("No focus set.\n\n", "dim italic"),
            ("Tell the AI what you're hunting for — e.g.\n", "dim"),
            ("  ‘unmet needs in language tutoring for kids’\n", "white"),
            ("  ‘SaaS pain points for freelancers’\n\n", "white"),
            ("Press ", "dim"),
            ("f", "bold cyan"),
            (" to set one.", "dim"),
        )
        border = "dim"
    return Panel(body, title="[bold]Focus[/bold]", border_style=border, box=box.ROUNDED)


def _render_auto_focus(data: dict) -> Panel:
    report = data.get("auto_focus")
    if not report:
        body = Text.assemble(
            ("No auto-focus report yet.\n\n", "dim italic"),
            ("Press ", "dim"),
            ("o", "bold bright_magenta"),
            (" to let AI extract opportunity themes and write Obsidian notes.", "dim"),
        )
        return Panel(body, title="[bold]Auto Focus[/bold]", border_style="dim", box=box.ROUNDED)

    opportunities = report.get("opportunities") or []
    top = opportunities[0].get("title") if opportunities else "No opportunities recorded"
    body = Text.assemble(
        ("Latest report #", "dim"),
        (str(report.get("report_id")), "bold magenta"),
        ("\n", ""),
        ("Focus: ", "dim"),
        (_truncate(report.get("focus_text") or "—", 90), "bold white"),
        ("\n", ""),
        ("Opportunities: ", "dim"),
        (str(len(opportunities)), "bold green"),
        ("    Sample: ", "dim"),
        (str(report.get("sample_post_count") or 0), "bold cyan"),
        ("\n", ""),
        ("Top: ", "dim"),
        (_truncate(top, 80), "yellow"),
        ("\n", ""),
        ("Vault: ", "dim"),
        (_truncate(report.get("obsidian_path") or "—", 80), "dim white"),
        ("\n\n", ""),
        ("Press ", "dim"),
        ("o", "bold bright_magenta"),
        (" to regenerate.", "dim"),
    )
    return Panel(
        body, title="[bold]Auto Focus[/bold]", border_style="bright_magenta", box=box.ROUNDED
    )


def _render_provider(data: dict) -> Panel:
    p = data.get("provider", {}) or {}
    health = p.get("_health", "unknown")
    detail = p.get("_health_detail", "")
    health_map = {
        "ok": ("●", "green", "reachable"),
        "warn": ("●", "yellow", "slow"),
        "dead": ("●", "red", "unreachable"),
        "unknown": ("●", "dim", "unknown"),
    }
    dot, color, word = health_map[health]
    key_ok = p.get("api_key_configured")
    key_dot = "✓" if key_ok else "✗"
    key_color = "green" if key_ok else "red"

    body = Text.assemble(
        (f"{dot} ", color),
        (f"{word.upper()}", f"bold {color}"),
        ("  ", ""),
        (f"{detail}", "dim"),
        ("\n", ""),
        ("Provider: ", "dim"),
        (f"{p.get('provider', 'unknown')}", "bold cyan"),
        ("    Model: ", "dim"),
        (f"{p.get('model') or 'unknown'}", "bold cyan"),
        ("\n", ""),
        ("API key: ", "dim"),
        (key_dot, f"bold {key_color}"),
        ("    Base URL: ", "dim"),
        (_truncate(p.get("base_url") or "—", 50), "dim white"),
    )
    return Panel(
        body,
        title="[bold]AI Provider[/bold]",
        border_style=color if color != "dim" else "white",
        box=box.ROUNDED,
    )


def _render_recent(data: dict) -> Panel:
    recent = data.get("recent") or []
    if not recent:
        return Panel(
            Text("No posts scraped yet. Press 's' to start.", style="dim italic"),
            title="[bold]Recent posts[/bold]",
            border_style="dim",
            box=box.ROUNDED,
        )
    table = Table(box=box.SIMPLE_HEAVY, expand=True, show_lines=False, header_style="bold")
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Category", style="cyan", width=14, no_wrap=True)
    table.add_column("Rel", justify="right", width=5)
    table.add_column("💡", justify="center", width=3)
    table.add_column("Snippet", overflow="ellipsis")
    for r in recent:
        rel = r.get("ai_relevance_score")
        rel_txt = f"{rel:.2f}" if rel is not None else "—"
        rel_style = "green" if rel and rel >= 0.6 else ("yellow" if rel and rel >= 0.3 else "dim")
        idea = "★" if r.get("ai_is_potential_idea") else ""
        table.add_row(
            str(r.get("internal_post_id", "")),
            r.get("ai_category") or "[dim]—[/dim]",
            Text(rel_txt, style=rel_style),
            Text(idea, style="bold yellow"),
            _truncate(r.get("post_content_raw") or "", 90),
        )
    return Panel(
        table, title="[bold]Recent posts[/bold]", border_style="bright_black", box=box.ROUNDED
    )


def _render_menu() -> Panel:
    """The keyboard menu. Single letters map to actions."""
    rows = [
        ("A", "agent ✨", "tell the AI your purpose — it picks the tools", "bright_magenta"),
        ("o", "auto-focus", "extract opportunity map + Obsidian notes", "bright_magenta"),
        ("s", "scrape", "pull posts & comments from a Facebook group", "cyan"),
        ("a", "ai", "run context-aware AI on unprocessed content", "magenta"),
        ("b", "browse", "list & filter posts by category, date, keyword", "blue"),
        ("e", "export", "dump CSV / JSON for spreadsheets or notebooks", "green"),
        ("g", "groups", "add, list, or remove tracked Facebook groups", "yellow"),
        ("f", "focus", "tell the AI what you're hunting for", "bright_yellow"),
        ("S", "stats", "deeper stats — top authors, categories, ideas", "white"),
        ("c", "config", "swap providers, models, API keys, prompts", "white"),
        ("h", "health", "ping the AI provider before a big run", "white"),
        ("r", "refresh", "re-pull the dashboard data", "dim"),
        ("q", "quit", "exit", "dim"),
    ]
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column(width=4, justify="right")
    table.add_column(width=10, style="bold")
    table.add_column(overflow="fold", style="dim")
    for key, name, desc, color in rows:
        table.add_row(
            Text(f"[{key}]", style=f"bold {color}"),
            Text(name, style=color),
            Text(desc, style="dim"),
        )
    return Panel(table, title="[bold]Actions[/bold]", border_style="cyan", box=box.ROUNDED)


def _render_footer() -> Panel:
    tip = random.choice(TIPS)
    return Panel(
        Text.from_markup(f"💡 {tip}"),
        border_style="dim",
        box=box.HORIZONTALS,
        padding=(0, 1),
    )


def _build_layout(data: dict) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(name="left", ratio=2),
        Layout(name="right", ratio=3),
    )
    layout["left"].split_column(
        Layout(_render_stats(data), name="stats"),
        Layout(_render_focus(data), name="focus", size=9),
        Layout(_render_auto_focus(data), name="auto_focus", size=10),
        Layout(_render_provider(data), name="provider", size=8),
    )
    layout["right"].split_column(
        Layout(_render_recent(data), name="recent"),
        Layout(_render_menu(), name="menu", size=16),
    )
    layout["header"].update(_render_header())
    layout["footer"].update(_render_footer())
    return layout


# ---------------------------------------------------------------------------
# Action wrappers — call existing handlers using rich prompts for input
# ---------------------------------------------------------------------------


def _action_scrape(console: Console, handlers: dict) -> None:
    from cli.menu_handler import validate_facebook_url

    console.print(Rule("[bold cyan]Scrape a group[/bold cyan]"))
    url = Prompt.ask("[cyan]Group URL[/cyan]")
    if not url or not validate_facebook_url(url):
        console.print("[red]Invalid Facebook group URL.[/red]")
        return
    num = Prompt.ask("[cyan]How many posts?[/cyan]", default="20")
    try:
        num_posts = max(1, int(num))
    except ValueError:
        num_posts = 20
    headless = Confirm.ask("[cyan]Headless browser?[/cyan]", default=False)
    handlers["scrape"](group_url=url, num_posts=num_posts, headless=headless)


def _action_ai(console: Console, handlers: dict) -> None:
    from cli.menu_handler import get_ai_provider_status

    console.print(Rule("[bold magenta]Context-aware AI processing[/bold magenta]"))
    status = get_ai_provider_status()
    if not status.get("api_key_configured"):
        console.print("[yellow]⚠  No API key configured for the active provider.[/yellow]")
        if not Confirm.ask("Continue anyway?", default=False):
            return
    health, detail = _provider_health(status.get("base_url"))
    if health == "dead":
        console.print(f"[red]✗ Provider unreachable: {detail}[/red]")
        if not Confirm.ask("Run anyway? (will likely fail)", default=False):
            return
    asyncio.run(handlers["process_ai"]())


def _action_auto_focus(console: Console, handlers: dict) -> None:
    from cli.menu_handler import get_ai_provider_status

    console.print(
        Rule("[bold bright_magenta]Auto-focus opportunity intelligence[/bold bright_magenta]")
    )
    status = get_ai_provider_status()
    if not status.get("api_key_configured"):
        console.print("[yellow]⚠  No API key configured for the active provider.[/yellow]")
        if not Confirm.ask("Continue anyway?", default=False):
            return
    sample = Prompt.ask("[bright_magenta]Posts to sample[/bright_magenta]", default="80")
    comments = Prompt.ask("[bright_magenta]Comments per post[/bright_magenta]", default="6")
    try:
        sample_limit = max(5, int(sample))
    except ValueError:
        sample_limit = 80
    try:
        comments_per_post = max(0, int(comments))
    except ValueError:
        comments_per_post = 6
    handlers["auto_focus"](
        sample_limit=sample_limit,
        comments_per_post=comments_per_post,
        output_dir="exports/obsidian",
        activate=True,
    )


def _action_browse(console: Console, handlers: dict) -> None:
    console.print(Rule("[bold blue]Browse posts[/bold blue]"))
    filters: dict[str, Any] = {}
    cat = Prompt.ask("[blue]Category[/blue] (Enter to skip)", default="").strip()
    if cat:
        filters["category"] = cat
    kw = Prompt.ask("[blue]Keyword[/blue] (Enter to skip)", default="").strip()
    if kw:
        filters["keyword"] = kw
    only_ideas = Confirm.ask("Only show potential ideas?", default=False)
    if only_ideas:
        filters["is_idea"] = True
    handlers["view"](filters=filters)


def _action_export(console: Console, handlers: dict) -> None:
    console.print(Rule("[bold green]Export data[/bold green]"))
    fmt = Prompt.ask("[green]Format[/green]", choices=["csv", "json"], default="csv")
    out = Prompt.ask("[green]Output path[/green] (file or directory)")
    if not out:
        console.print("[red]Output path is required.[/red]")
        return

    args = type(
        "Args",
        (),
        {
            "format": fmt,
            "output": out,
            "entity": "all",
            "category": None,
            "start_date": None,
            "end_date": None,
            "post_author": None,
            "comment_author": None,
            "keyword": None,
            "min_comments": None,
            "max_comments": None,
            "is_idea": False,
        },
    )()
    handlers["export"](args)


def _action_groups(console: Console, handlers: dict) -> None:
    from cli.menu_handler import validate_facebook_url
    from database.crud import get_db_connection, list_groups

    console.print(Rule("[bold yellow]Groups[/bold yellow]"))
    conn = get_db_connection()
    groups = list_groups(conn) if conn else []
    if conn:
        conn.close()

    table = Table(box=box.SIMPLE_HEAVY, header_style="bold yellow")
    table.add_column("ID", justify="right", style="dim")
    table.add_column("Name", style="bold")
    table.add_column("URL", style="cyan", overflow="ellipsis")
    if not groups:
        console.print("[dim italic]No groups tracked yet.[/dim italic]")
    else:
        for g in groups:
            table.add_row(
                str(g.get("group_id")), g.get("group_name") or "—", g.get("group_url") or "—"
            )
        console.print(table)

    action = (
        Prompt.ask(
            "\n[yellow]a[/yellow]dd · [yellow]r[/yellow]emove · [yellow]Enter[/yellow] to go back",
            default="",
        )
        .strip()
        .lower()
    )
    if action == "a":
        name = Prompt.ask("[yellow]Group name[/yellow]")
        url = Prompt.ask("[yellow]Group URL[/yellow]")
        if not name or not validate_facebook_url(url):
            console.print("[red]Invalid name or URL.[/red]")
            return
        handlers["add_group"](name, url)
    elif action == "r":
        gid = Prompt.ask("[yellow]Group ID to remove[/yellow]")
        try:
            handlers["remove_group"](int(gid))
        except ValueError:
            console.print("[red]Invalid id.[/red]")


def _action_focus(console: Console, handlers: dict, clear: bool = False) -> None:
    from ai.focus import (
        clear_active_focus,
        get_active_focus,
        list_focuses,
        set_active_focus,
    )
    from database.crud import get_db_connection

    console.print(Rule("[bold yellow]Focus[/bold yellow]"))

    conn = get_db_connection()
    if not conn:
        console.print("[red]Could not open database.[/red]")
        return
    try:
        if clear:
            clear_active_focus(conn)
            console.print("[green]✓ Active focus cleared.[/green]")
            return

        current = get_active_focus(conn)
        if current:
            console.print(f"Current focus: [bold yellow]{current}[/bold yellow]")
        else:
            console.print("[dim italic]No focus set yet.[/dim italic]")

        recent = list_focuses(conn, limit=5)
        if recent:
            console.print("\n[dim]Recent focuses:[/dim]")
            for f in recent:
                marker = "[bold yellow]★[/bold yellow]" if f.get("is_active") else " "
                console.print(f"  {marker} #{f['focus_id']}  {f['focus_text']}")

        console.print(
            "\n[dim]Examples: ‘unmet needs in language tutoring for kids’, "
            "‘SaaS pain points for freelancers’, ‘DIY home automation frustrations’[/dim]"
        )
        text = Prompt.ask(
            "\n[yellow]New focus[/yellow] (Enter to keep current, type [bold]-[/bold] to clear)",
            default="",
        ).strip()
        if not text:
            return
        if text == "-":
            clear_active_focus(conn)
            console.print("[green]✓ Active focus cleared.[/green]")
            return
        set_active_focus(conn, text)
        console.print(f"[green]✓ Focus set:[/green] [bold yellow]{text}[/bold yellow]")
    finally:
        conn.close()


def _action_stats(console: Console, handlers: dict) -> None:
    console.print(Rule("[bold]Stats[/bold]"))
    handlers["stats"]()


def _action_health(console: Console, handlers: dict) -> None:
    from cli.menu_handler import get_ai_provider_status

    console.print(Rule("[bold]Provider health check[/bold]"))
    p = get_ai_provider_status()

    table = Table(box=box.SIMPLE, show_header=False)
    table.add_column(style="dim")
    table.add_column(style="bold")
    table.add_row("Provider", p.get("provider", "—"))
    table.add_row("Model", p.get("model") or "—")
    table.add_row("Base URL", p.get("base_url") or "—")
    table.add_row("API key", "configured" if p.get("api_key_configured") else "missing")
    console.print(table)

    with Progress(
        SpinnerColumn(), TextColumn("[cyan]Pinging…"), TimeElapsedColumn(), transient=True
    ) as prog:
        task = prog.add_task("ping", total=None)
        t0 = time.monotonic()
        health, detail = _provider_health(p.get("base_url"))
        elapsed = (time.monotonic() - t0) * 1000
        prog.update(task, completed=1)

    color = {"ok": "green", "warn": "yellow", "dead": "red", "unknown": "dim"}[health]
    icon = {"ok": "✓", "warn": "⚠", "dead": "✗", "unknown": "?"}[health]
    console.print(f"\n[{color}]{icon} {health.upper()}[/{color}]  {detail}  ({elapsed:.0f} ms)")
    if health == "dead":
        console.print("[dim]Tip: try [bold]c[/bold] (config) → swap base URL.[/dim]")


def _action_config(console: Console, handlers: dict) -> None:
    from cli.menu_handler import handle_settings_menu

    handle_settings_menu()


def _action_agent(console: Console, handlers: dict) -> None:
    """Drop into the conversational agent."""
    try:
        from agent.runner import AgentRunner
    except ImportError as exc:
        console.print(f"[red]Agent unavailable:[/red] {exc}")
        return
    auto = bool(os.environ.get("FBS_AGENT_AUTO"))
    runner = AgentRunner(handlers, console=console, auto=auto)
    runner.run_interactive()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def _read_key(console: Console) -> str:
    try:
        return console.input("\n[bold cyan]›[/bold cyan] ").strip()
    except (EOFError, KeyboardInterrupt):
        return "q"


def run_launcher(command_handlers: dict[str, Callable]) -> None:
    """Welcome screen offering Agent (✨) or Dashboard."""
    if not RICH_AVAILABLE:
        from cli.menu_handler import run_interactive_menu

        run_interactive_menu(command_handlers)
        return

    console = _console()
    while True:
        console.clear()
        console.print(_render_header())
        console.print(
            Panel(
                Text.from_markup(
                    "\n[bold]How would you like to work today?[/bold]\n\n"
                    "  [bold bright_magenta]\\[A][/bold bright_magenta]  ✨  [bold]Agent mode[/bold] — "
                    "tell the AI your purpose; it decides which tools to use.\n"
                    '        [dim]e.g. "find me posts about invoicing pain and export them"[/dim]\n\n'
                    "  [bold cyan]\\[D][/bold cyan]  📊  [bold]Dashboard[/bold] — "
                    "rich keyboard-driven UI with stats and shortcut keys.\n\n"
                    "  [bold]\\[L][/bold]  📜  [bold]Legacy menu[/bold] — the classic numbered menu.\n\n"
                    "  [bold dim]\\[q][/bold dim]      quit\n"
                ),
                border_style="cyan",
                box=box.ROUNDED,
            )
        )
        try:
            choice = console.input("[bold cyan]›[/bold cyan] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if choice in {"q", "quit", "exit"}:
            return
        if choice in {"a", "agent", ""}:  # default Enter → agent
            try:
                from agent.runner import AgentRunner
            except ImportError as exc:
                console.print(f"[red]Agent unavailable:[/red] {exc}")
                console.input("[dim]Enter to continue…[/dim]")
                continue
            auto = bool(os.environ.get("FBS_AGENT_AUTO"))
            runner = AgentRunner(command_handlers, console=console, auto=auto)
            runner.run_interactive()
            continue
        if choice in {"d", "dash", "dashboard"}:
            run_dashboard(command_handlers)
            continue
        if choice in {"l", "legacy"}:
            from cli.menu_handler import run_interactive_menu

            run_interactive_menu(command_handlers)
            continue
        console.print(f"[red]Unknown choice:[/red] {choice}")


def run_dashboard(command_handlers: dict[str, Callable]) -> None:
    """Main TUI entry point. Replaces the legacy numbered menu."""
    if not RICH_AVAILABLE:  # pragma: no cover
        from cli.menu_handler import run_interactive_menu

        run_interactive_menu(command_handlers)
        return

    console = _console()
    actions: dict[str, Callable[[Console, dict], None]] = {
        "A": _action_agent,
        "o": _action_auto_focus,
        "s": _action_scrape,
        "a": _action_ai,
        "b": _action_browse,
        "e": _action_export,
        "g": _action_groups,
        "f": _action_focus,
        "F": lambda c, h: _action_focus(c, h, clear=True),
        "S": _action_stats,
        "c": _action_config,
        "h": _action_health,
    }
    aliases = {"1": "s", "2": "a", "3": "b", "4": "e", "5": "c", "6": "q"}

    no_clear = bool(os.environ.get("FBS_NO_CLEAR"))

    while True:
        if not no_clear:
            console.clear()
        try:
            data = _gather_dashboard_data()
            console.print(_build_layout(data), height=min(40, console.size.height))
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Could not render dashboard: {exc}[/red]")
            console.print("[dim]Falling back to compact menu.[/dim]\n")
            console.print(_render_menu())

        choice = _read_key(console)
        if not choice:
            continue

        choice = aliases.get(choice, choice)
        if choice in {"q", "quit", "exit"}:
            console.print("[dim]Bye 👋[/dim]")
            return
        if choice in {"r", "refresh"}:
            continue

        action = actions.get(choice) or actions.get(choice.lower())
        if not action:
            console.print(
                f"[red]Unknown action:[/red] [bold]{choice}[/bold]  [dim](try one of the letters above)[/dim]"
            )
            console.input("[dim]Press Enter to continue…[/dim]")
            continue

        try:
            action(console, command_handlers)
        except KeyboardInterrupt:
            console.print("\n[yellow]Operation cancelled.[/yellow]")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]✗ Error during action ‘{choice}’:[/red] {exc}")
            logging.exception("TUI action failed")

        try:
            console.input("\n[dim]Press Enter to return to dashboard…[/dim]")
        except (EOFError, KeyboardInterrupt):
            return
