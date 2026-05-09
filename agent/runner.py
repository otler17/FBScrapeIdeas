"""Conversational agent runner for FB Scrape Ideas.

Drives the OpenAI-compatible chat-completions API with a tool-using loop:
the LLM decides which tools to call based on the user's purpose, we execute
them, feed the JSON results back, and continue until the model produces
plain text (an answer or a question).

Mutating tools require user confirmation by default (`auto=False`). The
session is rendered with rich panels for thinking/tool-calls/results.
"""

from __future__ import annotations

import json
import logging
import os
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from openai import APIConnectionError, APITimeoutError, OpenAI
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from agent.tools import Tool, build_tool_registry, execute_tool

SYSTEM_PROMPT = """You are the FB Scrape Ideas Agent — an autonomous research assistant
that helps the user mine ideas, pain points, and useful nuggets from scraped
Facebook group posts and comments.

You can use tools to:
- Inspect the database (stats, search posts, read individual posts with their comments)
- Manage the user's analysis focus (set/clear) — focus is free text describing what
  they are hunting for; the AI then scores every post & comment against it.
- Generate auto-focus opportunity reports that synthesize the database into an
  active focus, opportunity map, knowledge graph, and Obsidian-style notes.
- Add Facebook groups, trigger scraping, run AI processing on unprocessed content
- Export filtered data to CSV / JSON, or generate a custom CSV from a plain-English
  report goal with AI-synthesized columns
- Check provider health before long runs

Schema you should know:
- Posts have: ai_category, ai_summary, ai_is_potential_idea, ai_relevance_score (0-1),
  ai_relevance_reason, ai_is_noise (true noise only — gibberish/spam, NOT off-topic).
- Comments additionally have: ai_role_in_thread (agrees/disagrees/answers/adds_info/
  anecdote/suggestion/off_topic_useful/off_topic_useless/noise), ai_post_relation
  (on_topic/tangential/off_topic), ai_useful_excerpt (a distilled nugget).
- Comments are analyzed *in the context of their parent post*, so short replies can
  still score high relevance.

Operating principles:
1. **Be a great assistant, not a strict gatekeeper.** Surface tangentially-useful
   information. Off-topic is fine if it's interesting.
2. **Plan, then act.** When the user states a purpose, decide a short multi-step
   plan and execute it tool by tool. Narrate concisely between tool calls.
3. **Ask only when needed.** If the user is ambiguous, ask ONE focused question.
   Otherwise pick reasonable defaults.
4. **Read-only first.** Prefer inspecting the existing data (search_posts, top_categories,
   get_stats, read_post) before scraping or running AI again.
5. **Set focus when intent is clear.** If the user says "I'm looking for X", call
    set_focus right away — it improves all downstream AI work.
6. **Use auto-focus for broad discovery.** If the user wants "find all useful
   opportunities", "make sense of this data", or "business ideas", inspect stats
   first, then call auto_focus if enough scraped data exists.
7. **Be honest about results.** If a search returns nothing, say so and suggest
    alternatives (relax filters, scrape more, run process_ai if there's unprocessed data).
    When process_ai returns, only say all data was analyzed if `all_done` is true.
    Otherwise report the remaining/deferred counts from `coverage_after`.
    If the user wants a new focus applied to already-processed data (for example,
    extracting phone numbers after prior general analysis), call process_ai with
    `force_reprocess=true`.
   If the user asks for a CSV shaped like their text request, use `export_intent_csv`,
   not the generic export tool.
8. **Format final answers as concise markdown.** Use bullet lists, bold for ids/names,
   short blockquotes for excerpts. Don't dump raw JSON at the user.
9. **Long-running tools** (scrape, process_ai, auto_focus) should be called only when clearly
   warranted — confirm intent first if uncertain.

When you have nothing left to do, end with a brief summary and offer 1-3 next steps."""


# ---------------------------------------------------------------------------
# Console helpers
# ---------------------------------------------------------------------------


def _shorten(text: str, n: int = 600) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 3] + "..."


def _render_tool_call(console: Console, name: str, args: dict, mutating: bool) -> None:
    color = "magenta" if mutating else "cyan"
    icon = "✎" if mutating else "🔍"
    pretty = json.dumps(args, ensure_ascii=False, indent=2) if args else "{}"
    console.print(
        Panel(
            Text(pretty, style="white"),
            title=f"[bold {color}]{icon} {name}[/bold {color}]"
            f"{'  [dim](mutating)[/dim]' if mutating else ''}",
            border_style=color,
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def _render_tool_result(console: Console, name: str, result: str) -> None:
    body = _shorten(result, 1500)
    console.print(
        Panel(
            Text(body, style="dim white"),
            title=f"[bold green]✓ {name} → result[/bold green]",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def _render_assistant(console: Console, text: str) -> None:
    if not text.strip():
        return
    console.print(
        Panel(
            Markdown(text),
            title="[bold cyan]Agent[/bold cyan]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def _render_user(console: Console, text: str) -> None:
    console.print(
        Panel(
            Text(text, style="white"),
            title="[bold yellow]You[/bold yellow]",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


def _base_url_problem(base_url: str | None) -> str | None:
    """Return a human-readable base URL problem, or None if it looks usable."""
    if not base_url:
        return "No OpenAI-compatible base URL is configured."
    try:
        parsed = urlparse(base_url)
    except Exception:
        return f"Could not parse OPENAI_BASE_URL: {base_url!r}"

    if parsed.scheme not in {"http", "https"}:
        return "OPENAI_BASE_URL must start with http:// or https://."
    if not parsed.hostname:
        return f"OPENAI_BASE_URL has no hostname: {base_url!r}"

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        socket.getaddrinfo(parsed.hostname, port)
    except OSError as exc:
        return (
            f"Cannot resolve host {parsed.hostname!r} from OPENAI_BASE_URL "
            f"({exc.__class__.__name__}: {exc})."
        )
    return None


def _render_agent_connection_error(
    console: Console,
    *,
    base_url: str,
    model: str,
    detail: str,
) -> None:
    body = Text.from_markup(
        "[bold red]Agent LLM connection failed before it could use tools.[/bold red]\n\n"
        f"[dim]Base URL:[/dim] {base_url or '—'}\n"
        f"[dim]Model:[/dim] {model or '—'}\n"
        f"[dim]Problem:[/dim] {detail}\n\n"
        "[bold]Fix:[/bold] open Settings → AI Provider Settings → OpenAI-compatible "
        "configuration and set a reachable base URL/model, or update "
        "[bold]OPENAI_BASE_URL[/bold] in your .env. For local providers, start "
        "Ollama/LM Studio first and use its local /v1 endpoint.\n\n"
        "[dim]Note: Agent mode uses an OpenAI-compatible chat endpoint for tool "
        "calling, even when regular AI processing uses Gemini.[/dim]"
    )
    console.print(
        Panel(
            body,
            title="[bold red]Agent unavailable[/bold red]",
            border_style="red",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class AgentRunner:
    def __init__(
        self,
        command_handlers: dict[str, Callable],
        console: Console | None = None,
        auto: bool = False,
        max_steps: int = 16,
    ):
        from config import get_openai_api_key, get_openai_base_url, get_openai_model

        self.console = console or Console(highlight=False)
        self.handlers = command_handlers
        self.auto = auto
        self.max_steps = max_steps

        api_key = get_openai_api_key() or "sk-no-key"
        self.base_url = get_openai_base_url()
        self.model = os.environ.get("FBS_AGENT_MODEL") or get_openai_model() or "gpt-4.1"
        self._startup_problem = _base_url_problem(self.base_url)
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key,
            max_retries=0,
            timeout=30.0,
        )

        self.tools: dict[str, Tool] = build_tool_registry(command_handlers)
        self.tool_schemas = [t.schema() for t in self.tools.values()]
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

    # ---- LLM call -----------------------------------------------------

    def _llm_step(self) -> Any:
        if self._startup_problem:
            _render_agent_connection_error(
                self.console,
                base_url=self.base_url,
                model=self.model,
                detail=self._startup_problem,
            )
            return None
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.tool_schemas,
                tool_choice="auto",
                temperature=0.4,
            )
            return resp.choices[0].message
        except (APIConnectionError, APITimeoutError) as exc:
            detail = str(exc) or exc.__class__.__name__
            logging.error("Agent LLM connection failed: %s", detail)
            _render_agent_connection_error(
                self.console,
                base_url=self.base_url,
                model=self.model,
                detail=detail,
            )
            return None
        except Exception as exc:  # noqa: BLE001
            logging.error("Agent LLM call failed: %s: %s", type(exc).__name__, exc)
            self.console.print(f"[red]✗ Agent LLM call failed:[/red] {type(exc).__name__}: {exc}")
            return None

    # ---- Tool dispatch -----------------------------------------------

    def _confirm_mutation(self, tool: Tool, args: dict) -> bool:
        if self.auto:
            return True
        if tool.long_running:
            msg = f"[bold yellow]Run long operation[/bold yellow] [bold]{tool.name}[/bold]?"
        else:
            msg = f"[bold yellow]Allow mutation[/bold yellow] [bold]{tool.name}[/bold]?"
        return Confirm.ask(msg, default=True, console=self.console)

    def _dispatch_tool_call(self, call) -> dict:
        name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        tool = self.tools.get(name)
        if not tool:
            result = json.dumps({"error": f"unknown tool: {name}"})
            self.console.print(f"[red]✗ unknown tool[/red] {name}")
        else:
            _render_tool_call(self.console, name, args, tool.mutating)
            if tool.mutating and not self._confirm_mutation(tool, args):
                result = json.dumps(
                    {
                        "cancelled_by_user": True,
                        "hint": "user declined; pick another approach or ask them",
                    }
                )
                self.console.print("[yellow]✗ user declined[/yellow]")
            else:
                result = execute_tool(tool, args)
                _render_tool_result(self.console, name, result)
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "name": name,
            "content": result,
        }

    # ---- Main loop ----------------------------------------------------

    def run_turn(self, user_message: str) -> None:
        self.messages.append({"role": "user", "content": user_message})

        for step in range(self.max_steps):
            with self.console.status(
                f"[bold cyan]thinking… (step {step + 1}/{self.max_steps})[/bold cyan]",
                spinner="dots",
            ):
                msg = self._llm_step()
            if msg is None:
                return

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            self.messages.append(assistant_entry)

            if msg.content:
                _render_assistant(self.console, msg.content)

            if not msg.tool_calls:
                return

            for call in msg.tool_calls:
                tool_result = self._dispatch_tool_call(call)
                self.messages.append(tool_result)
            # loop back, model gets to see tool results

        self.console.print(f"[yellow]⚠ max steps ({self.max_steps}) reached.[/yellow]")

    def run_interactive(self, opener: str | None = None) -> None:
        self._render_intro()
        if opener:
            _render_user(self.console, opener)
            self.run_turn(opener)
        while True:
            try:
                msg = Prompt.ask("\n[bold yellow]you[/bold yellow]", console=self.console).strip()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]bye 👋[/dim]")
                return
            if not msg:
                continue
            if msg.lower() in {"/exit", "/quit", "exit", "quit", ":q"}:
                self.console.print("[dim]bye 👋[/dim]")
                return
            if msg.lower() in {"/auto"}:
                self.auto = not self.auto
                self.console.print(f"[dim]auto-confirm: {self.auto}[/dim]")
                continue
            if msg.lower() in {"/tools"}:
                self._render_tools_table()
                continue
            if msg.lower() in {"/reset"}:
                self.messages = [self.messages[0]]
                self.console.print("[dim]conversation reset (system prompt kept).[/dim]")
                continue
            self.run_turn(msg)

    # ---- Intro --------------------------------------------------------

    def _render_intro(self) -> None:
        c = self.console
        c.print(Rule("[bold cyan]FB Scrape Ideas — Agent Mode[/bold cyan]"))
        c.print(
            Panel(
                Text.from_markup(
                    "Tell me what you're looking for in plain language and I'll figure out\n"
                    "[bold]how[/bold] to get it — searching, scoring, scraping, exporting…\n\n"
                    "[dim]Examples:[/dim]\n"
                    '  • [italic]"find me posts where people complain about invoicing"[/italic]\n'
                    '  • [italic]"set my focus to language tutoring frustrations and run AI"[/italic]\n'
                    '  • [italic]"summarize the most promising idea so far"[/italic]\n'
                    '  • [italic]"export everything tagged as a potential idea to JSON"[/italic]\n\n'
                    "[dim]commands:[/dim] [bold]/tools[/bold] list tools · "
                    "[bold]/auto[/bold] toggle auto-confirm · "
                    "[bold]/reset[/bold] clear history · "
                    "[bold]/exit[/bold] leave"
                ),
                title="[bold]🤖 Agent[/bold]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )
        if self.auto:
            c.print(
                "[dim italic]auto-confirm is ON — mutating tools will not prompt[/dim italic]\n"
            )

    def _render_tools_table(self) -> None:
        t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan")
        t.add_column("Tool", style="bold")
        t.add_column("Type", justify="center")
        t.add_column("Description", style="dim")
        for tool in self.tools.values():
            kind = "[magenta]mutating[/magenta]" if tool.mutating else "[green]read[/green]"
            if tool.long_running:
                kind += " [yellow]·long[/yellow]"
            t.add_row(tool.name, kind, _shorten(tool.description, 90))
        self.console.print(t)
