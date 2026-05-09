import argparse
import asyncio
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from typing import Optional

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

from config import get_db_path, get_env_file_path, is_first_run, run_setup_wizard
from database.crud import (
    add_comments_for_post,
    add_group,
    add_scraped_post,
    close_scrape_run,
    get_ai_processing_coverage,
    get_all_categorized_posts,
    get_comments_for_post,
    get_db_connection,
    get_distinct_values,
    get_group_by_id,
    get_unprocessed_comments,
    get_unprocessed_comments_grouped,
    get_unprocessed_posts,
    list_groups,
    open_scrape_run,
    record_comment_ai_failure,
    record_comment_ai_failures,
    record_post_ai_failure,
    record_post_ai_failures,
    remove_group,
    save_auto_focus_report,
    update_comment_with_ai_results,
    update_post_with_ai_results,
)
from database.db_setup import init_db
from database.stats_queries import get_all_statistics

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("WDM").setLevel(logging.WARNING)
logging.getLogger("webdriver_manager").setLevel(logging.WARNING)

# Current Chrome user-agent string (Chrome 131)
CHROME_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def get_or_create_group_id(
    conn: sqlite3.Connection, group_url: str, group_name: str = None
) -> int | None:
    """
    Gets the group_id for a given URL, creating a new group entry if it doesn't exist.

    Args:
        conn: Database connection
        group_url: URL of the Facebook group
        group_name: Optional name for the group (used when creating new group)

    Returns:
        group_id if found/created, None on error
    """
    try:
        cursor = conn.cursor()

        cursor.execute("SELECT group_id FROM Groups WHERE group_url = ?", (group_url,))
        existing = cursor.fetchone()
        if existing:
            return existing[0]

        if not group_name:
            group_name = f"Group from {group_url}"

        cursor.execute(
            "INSERT INTO Groups (group_name, group_url) VALUES (?, ?)",
            (group_name, group_url),
        )
        conn.commit()
        return cursor.lastrowid

    except sqlite3.Error as e:
        logging.error(f"Error getting/creating group: {e}")
        conn.rollback()
        return None


def handle_scrape_command(
    group_url: str = None,
    group_id: int = None,
    num_posts: int = 20,
    headless: bool = False,
    *,
    ai_intent: bool = False,
    intent_query: str | None = None,
    target_relevant: int = 10,
    max_posts: int = 100,
    relevance_threshold: float = 0.6,
    skip_prefilter_misses: bool = False,
):
    """Handles the Facebook scraping process for a specific group.

    Args:
        group_url: URL of the Facebook group (either URL or ID must be provided)
        group_id: ID of an existing group (either URL or ID must be provided)
        num_posts: Number of posts to scrape (default: 20)
        headless: Run browser in headless mode (default: False)
        ai_intent: Enable AI-driven intent mode (custom CSV per query).
        intent_query: Free-text "what are you looking for?". Required in
            --ai-intent mode when stdin is not a TTY; otherwise prompted.
        target_relevant: Stop after K relevant posts collected (ai_intent only).
        max_posts: Hard cap on posts to evaluate (ai_intent only). Overrides
            num_posts in that mode.
        relevance_threshold: Minimum AI score (0..1) for "relevant" counting.
        skip_prefilter_misses: When True, skip deep-comments + AI eval for
            posts that fail the cheap keyword prefilter (still logged in CSV).
    """
    if not group_url and not group_id:
        logging.error("Either --group-url or --group-id must be provided")
        return

    scrape_run_id: int | None = None
    scrape_run_status = "ok"
    scrape_run_error: str | None = None
    scraped_count = 0
    added_count = 0

    # ------------------------------------------------------------------ #
    # AI-intent: validate & synthesize schema BEFORE Selenium startup.
    # Fail fast on bad input — Selenium startup is slow and the user
    # shouldn't wait for it just to learn their query is missing.
    # ------------------------------------------------------------------ #
    intent_schema = None
    ai_provider = None
    if ai_intent:
        from ai.intent_engine import (
            CircuitBreakerError,
            cheap_prefilter,
            evaluate_post,
            make_circuit_breaker,
            synthesize_schema,
        )
        from ai.provider_factory import get_ai_provider
        from export.ai_csv_writer import AIIntentCSVWriter, build_output_path

        # Resolve the query.
        query = (intent_query or "").strip()
        if not query:
            if sys.stdin.isatty():
                try:
                    print()
                    query = input("[AI-intent] What are you looking for in this group?\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    logging.error("Aborted: no intent query provided.")
                    return
            else:
                logging.error(
                    "--ai-intent without --intent-query and no TTY available. "
                    'Provide --intent-query "..." when running headless.'
                )
                return
        if not query:
            logging.error("Aborted: empty intent query.")
            return

        # Override num_posts with max_posts in AI mode.
        num_posts = max_posts
        logging.info(
            f"[AI-intent] query={query!r} target_relevant={target_relevant} "
            f"max_posts={max_posts} threshold={relevance_threshold}"
        )

        # Get the provider and synthesize the CSV schema NOW.
        try:
            ai_provider = get_ai_provider()
        except Exception as e:
            logging.error(f"[AI-intent] Could not initialize AI provider: {e}")
            return

        try:
            intent_schema = synthesize_schema(query, ai_provider)
        except Exception as e:
            logging.error(
                f"[AI-intent] Schema synthesis failed: {type(e).__name__}: {e}. "
                "Aborting before Selenium startup."
            )
            return

        logging.info(
            f"[AI-intent] schema synthesized: slug={intent_schema.slug!r} "
            f"columns={[c.name for c in intent_schema.columns]} "
            f"include_kw={intent_schema.include_keywords} "
            f"exclude_kw={intent_schema.exclude_keywords}"
        )

    logging.info(f"Running scrape command (fetching {num_posts} posts). Headless: {headless}")

    # Import scraper-specific modules here to avoid circular imports
    from config import get_facebook_credentials
    from scraper.facebook_scraper import (
        fetch_all_comments_for_post,
        login_to_facebook,
        scrape_authenticated_group,
    )

    driver = None
    conn = None
    try:
        username, password = get_facebook_credentials()

        logging.info("Initializing Selenium WebDriver...")

        # Prevent Chrome from invoking the real xdg-open when FB serves
        # mobile-app deep links (fb://, intent://, …). xdg-open can hang
        # on stdin in a headless/no-DE environment and freezes the whole
        # Selenium session. Front of PATH wins.
        shim_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin-shim")
        if os.path.isdir(shim_dir):
            os.environ["PATH"] = shim_dir + os.pathsep + os.environ.get("PATH", "")
            logging.info(f"Prepended xdg-open shim dir to PATH: {shim_dir}")

        # Kill every fallback path Chrome could use to delegate URL opens
        # to the host OS (the freedesktop "Open With…" portal, GTK portal,
        # GIO/GVFS, AT-SPI bridges). Without these, Chrome bypasses the
        # PATH shim by going straight to D-Bus.
        os.environ["GTK_USE_PORTAL"] = "0"
        os.environ["GIO_USE_VFS"] = "local"
        os.environ["NO_AT_BRIDGE"] = "1"
        os.environ["BROWSER"] = "true"  # /bin/true → no-op
        # Prevent Chrome from contacting the freedesktop portal via D-Bus
        # for protocol-handler dispatch.
        os.environ.pop("DBUS_SESSION_BUS_ADDRESS", None)
        os.environ.pop("XDG_CURRENT_DESKTOP", None)
        logging.info(
            "Sanitized env: portal/D-Bus/GIO disabled so Chrome can't bypass the xdg-open shim."
        )

        options = webdriver.ChromeOptions()

        # Use a portable Chrome-for-Testing if installed (works around the
        # snap-Chromium "DevToolsActivePort file doesn't exist" issue and
        # Ubuntu 24+ AppArmor user-namespace restrictions). Override with
        # CHROME_BINARY / CHROMEDRIVER_PATH env vars if needed.
        cft_chrome = os.environ.get(
            "CHROME_BINARY",
            os.path.expanduser("~/opt/chrome-for-testing/chrome-linux64/chrome"),
        )
        cft_driver = os.environ.get(
            "CHROMEDRIVER_PATH",
            os.path.expanduser("~/opt/chrome-for-testing/chromedriver-linux64/chromedriver"),
        )
        if os.path.exists(cft_chrome):
            options.binary_location = cft_chrome
            logging.info(f"Using Chrome binary at {cft_chrome}")

        # Required on Ubuntu 24+ where unprivileged user namespaces are
        # restricted by AppArmor; harmless elsewhere.
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")

        # First-run / default-browser / external-protocol prompts can all
        # block the Selenium session (especially via xdg-open). Suppress
        # every entry-point so Chrome never delegates to the host shell.
        options.add_argument("--no-first-run")
        options.add_argument("--no-default-browser-check")
        options.add_argument("--disable-default-apps")
        options.add_argument("--disable-extensions")
        options.add_argument("--disable-features=ExternalProtocolDialog")

        # Suppress Chrome's "Remember Password" / autofill prompts which
        # otherwise appear as a modal after login and intercept navigation.
        options.add_experimental_option(
            "prefs",
            {
                "credentials_enable_service": False,
                "profile.password_manager_enabled": False,
                "profile.password_manager_leak_detection": False,
                "autofill.profile_enabled": False,
                # Block external-protocol launches (fb://, intent://, mailto:, …)
                # so Chrome never spawns xdg-open and stalls the session.
                "protocol_handler.excluded_schemes": {
                    "fb": True,
                    "intent": True,
                    "mailto": True,
                    "tel": True,
                    "sms": True,
                    "skype": True,
                    "magnet": True,
                    "ms-windows-store": True,
                },
            },
        )
        options.add_argument(
            "--disable-features=PasswordManagerOnboarding,PasswordLeakDetection,AutofillServerCommunication"
        )

        # Reduce automation fingerprints so Facebook doesn't immediately
        # serve the bot-trap login variant (which has no #email field).
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)

        if headless:
            options.add_argument("--headless=new")
            options.add_argument("--window-size=1920,1080")

        options.add_argument(f"user-agent={CHROME_USER_AGENT}")

        # Persistent profile: keeps cookies / 2FA "trusted device" so the
        # user only solves the FB security checkpoint ONCE. Override with
        # FB_PROFILE_DIR env var if needed.
        profile_dir = os.environ.get(
            "FB_PROFILE_DIR",
            os.path.expanduser("~/.fb_scrape_profile"),
        )
        os.makedirs(profile_dir, exist_ok=True)
        options.add_argument(f"--user-data-dir={profile_dir}")
        logging.info(f"Using Chrome profile dir: {profile_dir}")

        if os.path.exists(cft_driver):
            service = Service(cft_driver)
        else:
            service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=options)
        logging.info("WebDriver initialized.")

        # Inject a script that runs on every page load BEFORE FB's own JS,
        # neutralizing any deep-link triggers that would otherwise cause
        # Chrome to ask the OS to open a fb:// / intent:// URL (which in
        # turn pops the system "Open With…" portal dialog).
        try:
            deep_link_killer = r"""
            (() => {
              const BAD = /^(fb|intent|fb-messenger|whatsapp|tg|skype):/i;
              const sanitize = (root) => {
                root.querySelectorAll('a[href]').forEach(a => {
                  try { if (BAD.test(a.getAttribute('href') || '')) {
                    a.removeAttribute('href');
                    a.setAttribute('data-stripped-deep-link', '1');
                  } } catch(e) {}
                });
              };
              // Kill any window.open / location.href / assign to deep links
              const _open = window.open;
              window.open = function(u, ...rest) {
                if (typeof u === 'string' && BAD.test(u)) { return null; }
                return _open.call(this, u, ...rest);
              };
              const _assign = window.location.assign?.bind(window.location);
              if (_assign) {
                window.location.assign = function(u) {
                  if (typeof u === 'string' && BAD.test(u)) return;
                  return _assign(u);
                };
              }
              // Sanitize on load and on every DOM mutation
              const tick = () => sanitize(document);
              if (document.readyState !== 'loading') tick();
              else document.addEventListener('DOMContentLoaded', tick);
              new MutationObserver(tick).observe(
                document.documentElement, { childList: true, subtree: true }
              );
            })();
            """
            driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": deep_link_killer},
            )
            logging.info("Installed CDP deep-link killer (fb://, intent://, …).")
        except Exception as e:
            logging.warning(f"Could not install deep-link killer: {e}")

        login_success = login_to_facebook(driver, username, password)

        if login_success:
            logging.info("Facebook login successful.")

            conn = get_db_connection()
            if conn:
                if group_url and not group_id:
                    group_id = get_or_create_group_id(conn, group_url)
                    if not group_id:
                        logging.error("Failed to resolve or create group from URL")
                        return

                # Resolve the real FB URL from the DB when we only have an
                # internal group_id. Passing a placeholder like "ID:1" to
                # driver.get() makes Chrome treat "id:" as a custom URL
                # scheme and delegate to xdg-open — which pops the
                # system "Open With…" dialog.
                resolved_url = group_url
                if not resolved_url and group_id:
                    row = conn.execute(
                        "SELECT group_url FROM Groups WHERE group_id = ?",
                        (group_id,),
                    ).fetchone()
                    if row and row[0]:
                        resolved_url = row[0]
                        logging.info(f"Resolved group_id={group_id} → {resolved_url}")
                    else:
                        logging.error(
                            f"Could not resolve group_id={group_id} to a URL in the Groups table."
                        )
                        return

                scrape_run_id = open_scrape_run(conn, group_id)
                if scrape_run_id is not None:
                    logging.info(f"Started scrape run #{scrape_run_id} for group {group_id}.")

                scraped_posts_generator = scrape_authenticated_group(
                    driver,
                    resolved_url,
                    num_posts,
                )

                # Open the AI-intent CSV writer if we're in that mode.
                csv_ctx = None
                circuit_breaker = None
                relevant_count = 0
                eval_count = 0
                prefilter_skipped = 0
                ai_failed = 0
                if ai_intent:
                    # Pull a label out of the URL for the filename.
                    group_label = (resolved_url or "group").rstrip("/").split("/")[-1] or "group"
                    out_path = build_output_path(intent_schema, group_label)
                    csv_ctx = AIIntentCSVWriter(out_path, intent_schema).__enter__()
                    circuit_breaker = make_circuit_breaker()
                    logging.info(f"[AI-intent] Writing CSV to {out_path}")

                added_count = 0
                scraped_count = 0
                try:
                    for post in scraped_posts_generator:
                        scraped_count += 1

                        # ----- AI-intent staged funnel ----------------- #
                        if ai_intent:
                            feed_comments = post.get("comments") or []
                            stage = cheap_prefilter(post, feed_comments, intent_schema)

                            comments_status = ""
                            evaluation = None

                            if stage == "miss" and skip_prefilter_misses:
                                prefilter_skipped += 1
                                from ai.intent_engine import Evaluation

                                evaluation = Evaluation(
                                    ai_status="skipped_prefilter",
                                    is_relevant=False,
                                    score=0.0,
                                    reasoning="No include keywords matched in post body or feed comments.",
                                )
                                comments_status = "skipped_prefilter"
                                comments_for_eval = feed_comments
                            else:
                                # Fetch deep comments for hit/borderline (and for miss when
                                # the user opted not to skip).
                                comments_for_eval = feed_comments
                                if post.get("post_url"):
                                    try:
                                        full_comments = fetch_all_comments_for_post(
                                            driver, post["post_url"]
                                        )
                                        if full_comments:
                                            prev = len(feed_comments)
                                            post["comments"] = full_comments
                                            comments_for_eval = full_comments
                                            comments_status = "fetched_deep"
                                            logging.info(
                                                f"Comments for {post['post_url']}: "
                                                f"{prev} (feed) → {len(full_comments)} (deep)"
                                            )
                                    except Exception as e:
                                        logging.warning(
                                            f"Deep-comment fetch failed for {post['post_url']}: "
                                            f"{type(e).__name__}: {e}"
                                        )
                                        comments_status = "deep_fetch_failed"

                                if not comments_status:
                                    comments_status = "feed_only"

                                # AI evaluation.
                                try:
                                    evaluation = evaluate_post(
                                        post,
                                        comments_for_eval,
                                        intent_schema,
                                        ai_provider,
                                        circuit_breaker=circuit_breaker,
                                    )
                                except CircuitBreakerError as e:
                                    logging.error(f"[AI-intent] {e}")
                                    raise

                            eval_count += 1
                            if evaluation.ai_status != "ok":
                                ai_failed += 1
                            elif (
                                evaluation.score or 0.0
                            ) >= relevance_threshold and evaluation.is_relevant:
                                relevant_count += 1

                            csv_ctx.write_row(
                                post,
                                evaluation,
                                comments_total=len(comments_for_eval or []),
                                comments_status=comments_status,
                            )

                            # Light-touch DB persistence (so existing process-ai / view
                            # commands still see the post). DB does NOT get the AI
                            # extraction — the CSV is authoritative for that.
                            try:
                                internal_post_id = add_scraped_post(conn, post, group_id)
                                if internal_post_id:
                                    added_count += 1
                                    if post.get("comments"):
                                        add_comments_for_post(
                                            conn, internal_post_id, post["comments"]
                                        )
                            except Exception as e:
                                logging.warning(
                                    f"DB persist failed for {post.get('post_url')}: {e}"
                                )

                            # Stop if we've collected enough relevant posts.
                            if relevant_count >= target_relevant:
                                logging.info(
                                    f"[AI-intent] Hit target_relevant={target_relevant}; stopping."
                                )
                                break

                            # Soft warning: very low relevance rate.
                            if eval_count == 20 and relevant_count == 0:
                                logging.warning(
                                    "[AI-intent] 20 posts evaluated, 0 relevant. "
                                    "Consider refining your --intent-query."
                                )
                            continue
                        # ----- End AI-intent branch -------------------- #

                        # Legacy (non-AI-intent) branch — unchanged behavior.
                        if post.get("post_url"):
                            try:
                                full_comments = fetch_all_comments_for_post(
                                    driver, post["post_url"]
                                )
                                if full_comments:
                                    prev = len(post.get("comments") or [])
                                    post["comments"] = full_comments
                                    logging.info(
                                        f"Comments for {post['post_url']}: "
                                        f"{prev} (feed) → {len(full_comments)} (deep)"
                                    )
                            except Exception as e:
                                logging.warning(
                                    f"Deep-comment fetch failed for {post['post_url']}: "
                                    f"{type(e).__name__}: {e}"
                                )
                        try:
                            internal_post_id = add_scraped_post(conn, post, group_id)
                            if internal_post_id:
                                added_count += 1
                                if post.get("comments"):
                                    add_comments_for_post(conn, internal_post_id, post["comments"])
                            else:
                                logging.warning(
                                    f"Failed to add post {post.get('post_url')}. Skipping comments for this post."
                                )
                        except Exception as e:
                            logging.error(f"Error saving post {post.get('post_url')}: {e}")
                finally:
                    if csv_ctx is not None:
                        try:
                            csv_ctx.__exit__(None, None, None)
                        except Exception as e:
                            logging.warning(f"Error closing AI CSV: {e}")

                if ai_intent:
                    logging.info(
                        f"[AI-intent] Done. evaluated={eval_count} "
                        f"relevant={relevant_count} (>= {relevance_threshold}) "
                        f"prefilter_skipped={prefilter_skipped} "
                        f"ai_failures={ai_failed} "
                        f"db_persisted={added_count}"
                    )
                elif scraped_count > 0:
                    logging.info(
                        f"Scraped {scraped_count} posts. Successfully added {added_count} new posts (and their comments) to the database."
                    )
                else:
                    logging.info("No posts were scraped.")
            else:
                logging.error("Could not connect to the database.")

        else:
            logging.error("Facebook login failed. Cannot proceed with scraping.")

    except ValueError as e:
        scrape_run_status = "error"
        scrape_run_error = f"Configuration error: {e}"
        logging.error(f"Configuration error: {e}")
    except Exception as e:
        scrape_run_status = "error"
        scrape_run_error = f"{type(e).__name__}: {e}"
        logging.error(f"An error occurred during the scraping process: {e}", exc_info=True)
    finally:
        if driver:
            try:
                driver.quit()
                logging.info("WebDriver closed.")
            except Exception as e:
                logging.warning(f"Error closing WebDriver: {e}")
        if conn:
            try:
                close_scrape_run(
                    conn,
                    scrape_run_id,
                    status=scrape_run_status,
                    posts_seen=scraped_count,
                    posts_added=added_count,
                    error=scrape_run_error,
                )
            except Exception as e:
                logging.warning(f"Error closing scrape run: {e}")
            try:
                conn.close()
                logging.info("Database connection closed.")
            except Exception as e:
                logging.warning(f"Error closing database connection: {e}")


def _chunk_by_count(items: list[dict], max_items: int) -> list[list[dict]]:
    max_items = max(1, int(max_items))
    return [items[i : i + max_items] for i in range(0, len(items), max_items)]


def _merge_batches_by_count(
    token_batches: list[list[dict]],
    max_items: int,
) -> list[list[dict]]:
    batches: list[list[dict]] = []
    for batch in token_batches:
        batches.extend(_chunk_by_count(batch, max_items))
    return batches


def _coverage_log(prefix: str, coverage: dict) -> None:
    posts = coverage.get("posts", {})
    comments = coverage.get("comments", {})
    logging.info(
        "%s AI coverage: posts=%s/%s (remaining=%s, deferred=%s), "
        "comments=%s/%s (remaining=%s, deferred=%s)",
        prefix,
        posts.get("processed", 0),
        posts.get("total_analyzable", 0),
        posts.get("remaining", 0),
        posts.get("deferred_recent_failures", 0),
        comments.get("processed", 0),
        comments.get("total_analyzable", 0),
        comments.get("remaining", 0),
        comments.get("deferred_recent_failures", 0),
    )


def _retry_missing_comments_joint(
    conn: sqlite3.Connection,
    ai_provider,
    post_ctx: dict,
    comments: list[dict],
    user_focus: str | None,
) -> set[int]:
    """Retry a missed comment chunk once and return recovered comment IDs."""
    if not comments:
        return set()
    try:
        retry_joint = ai_provider.analyze_post_with_comments(
            post_ctx,
            comments,
            user_focus=user_focus,
        )
    except Exception as exc:
        logging.error(
            "Joint comment retry failed for post %s: %s",
            post_ctx.get("internal_post_id"),
            exc,
        )
        return set()

    recovered: set[int] = set()
    for result in retry_joint.get("comments", []) or []:
        cid = result.get("comment_id")
        if cid is None:
            continue
        try:
            update_comment_with_ai_results(conn, cid, result)
            recovered.add(cid)
        except Exception as exc:
            logging.error("Retry update failed for comment %s: %s", cid, exc)
            record_comment_ai_failure(
                conn,
                cid,
                f"retry_db_update_failed: {type(exc).__name__}: {exc}",
            )
    return recovered


async def handle_process_ai_command(
    group_id: int = None,
    *,
    retry_failed: bool = False,
    force_reprocess: bool = False,
    max_passes: int = 2,
):
    """Handles the AI processing of scraped posts for a specific group.

    Args:
        group_id: Optional ID of the group to process posts from. If None, processes all groups.
        retry_failed: Include rows currently inside retry backoff.
        force_reprocess: Re-read all analyzable rows, including already processed
            rows, and overwrite AI fields while preserving prior snapshots in
            AIResultsHistory.
        max_passes: Safety cap for repeated attempts when retry_failed is enabled.
    """
    from ai.focus import (
        get_active_focus,
        prompt_for_focus_interactive,
        touch_focus_used,
    )
    from ai.gemini_service import create_post_batches
    from ai.provider_factory import get_ai_provider

    logging.info("Running process-ai command...")

    # Get AI provider
    try:
        ai_provider = get_ai_provider()
        logging.info(
            f"Using AI provider: {ai_provider.provider_name} ({ai_provider.get_model_name()})"
        )
    except Exception as e:
        logging.error(f"Failed to initialize AI provider: {e}")
        return

    conn = get_db_connection()
    if not conn:
        logging.error("Could not connect to the database.")
        return

    user_focus = (
        prompt_for_focus_interactive(conn) if sys.stdin.isatty() else get_active_focus(conn)
    )
    if user_focus:
        logging.info(f"Active focus: {user_focus}")
        touch_focus_used(conn)
    else:
        logging.info("No active focus — using general-usefulness lens.")

    try:
        coverage_before = get_ai_processing_coverage(conn, group_id)
        _coverage_log("Before", coverage_before)

        summary = {
            "ok": True,
            "group_id": group_id,
            "retry_failed": retry_failed,
            "force_reprocess": force_reprocess,
            "posts_processed": 0,
            "posts_failed": 0,
            "comments_processed": 0,
            "comments_failed": 0,
            "coverage_before": coverage_before,
            "coverage_after": None,
            "all_done": False,
        }

        unprocessed_posts = get_unprocessed_posts(
            conn,
            group_id,
            include_recent_failures=retry_failed,
            force_reprocess=force_reprocess,
        )
        if not unprocessed_posts:
            logging.info(
                "No %s posts found in the database.",
                "analyzable" if force_reprocess else "unprocessed",
            )
        else:
            logging.info(
                "Retrieved %s %s posts from the database.",
                len(unprocessed_posts),
                "analyzable" if force_reprocess else "unprocessed",
            )
            for i, post in enumerate(unprocessed_posts[: min(5, len(unprocessed_posts))]):
                logging.debug(
                    f"  Post {i + 1}: ID={post.get('internal_post_id')}, URL={post.get('post_url')}"
                )

            max_posts_per_call = max(1, int(os.environ.get("FBS_AI_POSTS_PER_CALL", "10")))
            max_post_tokens = max(2000, int(os.environ.get("FBS_AI_POST_MAX_TOKENS", "24000")))
            logging.info(
                f"Found {len(unprocessed_posts)} unprocessed posts. "
                f"Creating batches (max_posts={max_posts_per_call}, max_tokens={max_post_tokens})..."
            )
            post_batches = _merge_batches_by_count(
                create_post_batches(unprocessed_posts, max_tokens=max_post_tokens),
                max_posts_per_call,
            )

            processed_count = 0
            for i, batch in enumerate(post_batches):
                logging.info(
                    f"Processing batch {i + 1}/{len(post_batches)} with {len(batch)} posts..."
                )
                try:
                    ai_results = await ai_provider.analyze_posts_batch(batch, user_focus=user_focus)

                    batch_ids = {p["internal_post_id"] for p in batch}
                    successful_ids: set[int] = set()
                    if ai_results:
                        logging.info(
                            f"Received {len(ai_results)} mapped AI results for batch {i + 1}."
                        )
                        for result in ai_results:
                            internal_post_id = result.get("internal_post_id")
                            if internal_post_id in batch_ids:
                                try:
                                    logging.debug(
                                        f"Attempting to update post {internal_post_id} with AI results."
                                    )
                                    update_post_with_ai_results(conn, internal_post_id, result)
                                    logging.debug(
                                        f"Successfully updated post {internal_post_id} with AI results."
                                    )
                                    processed_count += 1
                                    successful_ids.add(internal_post_id)
                                except Exception as db_e:
                                    logging.error(
                                        f"Error updating post {internal_post_id} with AI results: {db_e}"
                                    )
                                    record_post_ai_failure(
                                        conn,
                                        internal_post_id,
                                        f"db_update_failed: {type(db_e).__name__}: {db_e}",
                                    )
                            else:
                                logging.error(
                                    "AI result missing or mismatched 'internal_post_id'. "
                                    f"Cannot update database for result: {result}"
                                )
                    missing_ids = sorted(batch_ids - successful_ids)
                    if missing_ids:
                        logging.warning(
                            "Batch %s/%s only mapped %s/%s posts; retrying %s missing posts singly.",
                            i + 1,
                            len(post_batches),
                            len(successful_ids),
                            len(batch),
                            len(missing_ids),
                        )
                        id_to_post = {p["internal_post_id"]: p for p in batch}
                        recovered_ids: set[int] = set()
                        for missing_id in missing_ids:
                            try:
                                retry_results = await ai_provider.analyze_posts_batch(
                                    [id_to_post[missing_id]], user_focus=user_focus
                                )
                                retry_result = retry_results[0] if retry_results else None
                                if (
                                    retry_result
                                    and retry_result.get("internal_post_id") == missing_id
                                ):
                                    update_post_with_ai_results(conn, missing_id, retry_result)
                                    processed_count += 1
                                    recovered_ids.add(missing_id)
                            except Exception as retry_e:
                                logging.error(
                                    f"Single-post retry failed for {missing_id}: {retry_e}"
                                )
                        still_missing = sorted(set(missing_ids) - recovered_ids)
                        if still_missing:
                            summary["posts_failed"] += len(still_missing)
                            record_post_ai_failures(
                                conn,
                                still_missing,
                                "provider_no_mapping_after_single_retry",
                            )
                    if not ai_results:
                        logging.warning(f"No AI results returned or mapped for batch {i + 1}.")
                except Exception as batch_e:
                    logging.error(f"Error processing batch {i + 1}: {batch_e}")
                    summary["posts_failed"] += len(batch)
                    record_post_ai_failures(
                        conn,
                        [p["internal_post_id"] for p in batch],
                        f"{type(batch_e).__name__}: {batch_e}",
                    )

            summary["posts_processed"] = processed_count
            logging.info(f"Successfully processed {processed_count} posts with AI.")

        # ----------------------------------------------------------------
        # Comments: prefer joint per-post analysis (post + its comments) so
        # comments are scored in their post's context. Fall back to the legacy
        # per-batch path if the provider doesn't implement joint analysis.
        # ----------------------------------------------------------------
        groups = get_unprocessed_comments_grouped(
            conn,
            group_id,
            include_recent_failures=retry_failed,
            force_reprocess=force_reprocess,
        )
        if not groups:
            logging.info(
                "No %s comments found in the database.",
                "analyzable" if force_reprocess else "unprocessed",
            )
        else:
            total_comments = sum(len(g["comments"]) for g in groups)
            logging.info(
                f"Found {total_comments} unprocessed comments across "
                f"{len(groups)} posts. Running joint per-post analysis..."
            )
            processed_comment_count = 0
            joint_supported = True

            # Comments-per-call cap to keep prompts within model limits.
            MAX_COMMENTS_PER_CALL = int(os.environ.get("FBS_AI_COMMENTS_PER_CALL", "20"))

            for gi, group in enumerate(groups, start=1):
                post_ctx = group["post"]
                comments = group["comments"]
                # Chunk huge comment threads
                chunks = [
                    comments[i : i + MAX_COMMENTS_PER_CALL]
                    for i in range(0, len(comments), MAX_COMMENTS_PER_CALL)
                ]
                for ci, chunk in enumerate(chunks, start=1):
                    logging.info(
                        f"[{gi}/{len(groups)}] Post {post_ctx['internal_post_id']} "
                        f"chunk {ci}/{len(chunks)}: {len(chunk)} comments"
                    )
                    chunk_ids = [c["comment_id"] for c in chunk]
                    try:
                        if joint_supported:
                            joint = ai_provider.analyze_post_with_comments(
                                post_ctx, chunk, user_focus=user_focus
                            )
                            mapped_post = joint.get("post")
                            mapped_comments = joint.get("comments", [])
                            # Update post if we got a re-categorization
                            if mapped_post:
                                try:
                                    update_post_with_ai_results(
                                        conn,
                                        post_ctx["internal_post_id"],
                                        mapped_post,
                                    )
                                except Exception as db_e:
                                    logging.error(
                                        f"Error updating post {post_ctx['internal_post_id']}: {db_e}"
                                    )
                            if mapped_comments:
                                for result in mapped_comments:
                                    cid = result.get("comment_id")
                                    if cid is None:
                                        continue
                                    try:
                                        update_comment_with_ai_results(conn, cid, result)
                                        processed_comment_count += 1
                                    except Exception as db_e:
                                        logging.error(f"Error updating comment {cid}: {db_e}")
                                # Mark any unreturned IDs as a soft failure
                                returned_ids = {r.get("comment_id") for r in mapped_comments}
                                missed = [i for i in chunk_ids if i not in returned_ids]
                                if missed:
                                    recovered_ids = _retry_missing_comments_joint(
                                        conn,
                                        ai_provider,
                                        post_ctx,
                                        [c for c in chunk if c["comment_id"] in missed],
                                        user_focus,
                                    )
                                    processed_comment_count += len(recovered_ids)
                                    missed_after_retry = [
                                        i for i in missed if i not in recovered_ids
                                    ]
                                    if missed_after_retry:
                                        summary["comments_failed"] += len(missed_after_retry)
                                        record_comment_ai_failures(
                                            conn,
                                            missed_after_retry,
                                            "joint_no_mapping_after_retry",
                                        )
                            else:
                                logging.warning(
                                    "Joint analysis returned no comment results "
                                    f"for post {post_ctx['internal_post_id']} chunk {ci}."
                                )
                                recovered_ids = _retry_missing_comments_joint(
                                    conn, ai_provider, post_ctx, chunk, user_focus
                                )
                                processed_comment_count += len(recovered_ids)
                                if len(recovered_ids) < len(chunk_ids):
                                    unresolved = [i for i in chunk_ids if i not in recovered_ids]
                                    summary["comments_failed"] += len(unresolved)
                                    record_comment_ai_failures(
                                        conn,
                                        unresolved,
                                        "joint_no_results_after_retry",
                                    )
                        else:
                            raise NotImplementedError("joint not supported")
                    except NotImplementedError:
                        joint_supported = False
                        logging.info(
                            "Provider lacks joint analysis; falling back to "
                            "per-batch comment analysis for the rest of this run."
                        )
                        try:
                            ai_comment_results = ai_provider.analyze_comments_batch(chunk)
                            if ai_comment_results:
                                returned_ids = set()
                                for result in ai_comment_results:
                                    cid = result.get("comment_id")
                                    if cid is None:
                                        continue
                                    try:
                                        update_comment_with_ai_results(conn, cid, result)
                                        processed_comment_count += 1
                                        returned_ids.add(cid)
                                    except Exception as db_e:
                                        logging.error(f"Error updating comment {cid}: {db_e}")
                                        record_comment_ai_failure(
                                            conn,
                                            cid,
                                            f"db_update_failed: {type(db_e).__name__}: {db_e}",
                                        )
                                missed = [i for i in chunk_ids if i not in returned_ids]
                                if missed:
                                    summary["comments_failed"] += len(missed)
                                    record_comment_ai_failures(conn, missed, "fallback_no_mapping")
                            else:
                                summary["comments_failed"] += len(chunk_ids)
                                record_comment_ai_failures(conn, chunk_ids, "fallback_no_results")
                        except Exception as fb_e:
                            logging.error(f"Fallback comment batch failed: {fb_e}")
                            summary["comments_failed"] += len(chunk_ids)
                            record_comment_ai_failures(
                                conn, chunk_ids, f"{type(fb_e).__name__}: {fb_e}"
                            )
                    except Exception as joint_e:
                        logging.error(
                            f"Joint analysis error for post "
                            f"{post_ctx['internal_post_id']} chunk {ci}: {joint_e}"
                        )
                        summary["comments_failed"] += len(chunk_ids)
                        record_comment_ai_failures(
                            conn, chunk_ids, f"{type(joint_e).__name__}: {joint_e}"
                        )

            summary["comments_processed"] = processed_comment_count
            logging.info(f"Successfully processed {processed_comment_count} comments with AI.")

        coverage_after = get_ai_processing_coverage(conn, group_id)
        summary["coverage_after"] = coverage_after
        summary["all_done"] = coverage_after.get("all_done", False)
        _coverage_log("After", coverage_after)
        if not summary["all_done"]:
            posts = coverage_after.get("posts", {})
            comments = coverage_after.get("comments", {})
            logging.warning(
                "AI processing is NOT complete: %s posts and %s comments remain. "
                "%s posts and %s comments are deferred by retry backoff. "
                "Use --retry-failed to include recent failures immediately.",
                posts.get("remaining", 0),
                comments.get("remaining", 0),
                posts.get("deferred_recent_failures", 0),
                comments.get("deferred_recent_failures", 0),
            )
        else:
            logging.info("AI processing coverage is complete for all analyzable rows.")
        return summary

    except Exception as e:
        logging.error(
            f"An error occurred during AI processing or database update: {e}",
            exc_info=True,
        )
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            conn.close()
        except Exception as e:
            logging.warning(f"Error closing database connection: {e}")


def handle_view_command(group_id: int = None, filters: dict = None, limit: int = None):
    """Displays posts from the database, optionally filtered by group and other criteria.

    Args:
        group_id: Optional ID of the group to view posts from
        filters: Dictionary of additional filters to apply
        limit: Maximum number of posts to display
    """
    if filters is None:
        filters = {}

    while True:
        filterable_fields = {
            "ai_category": "Category",
            "post_author_name": "Author Name",
            "ai_is_potential_idea": "Potential Idea",
        }
        print("\nAvailable filter fields:")
        for i, (_field_key, field_label) in enumerate(filterable_fields.items(), start=1):
            print(f"{i}. {field_label}")
        print("0. Apply filters and view posts")
        print("-1. Clear all filters")

        try:
            choice = int(input("Select a field to filter by or 0 to view: "))
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue
        except KeyboardInterrupt:
            print("\nOperation cancelled.")
            return

        if choice == 0:
            break
        elif choice == -1:
            filters = {}
            print("All filters cleared.")
        elif 1 <= choice <= len(filterable_fields):
            selected_key = list(filterable_fields.keys())[choice - 1]
            selected_label = filterable_fields[selected_key]

            conn = get_db_connection()
            if conn:
                try:
                    distinct_values = get_distinct_values(conn, selected_key)
                    if not distinct_values:
                        print(f"No distinct values found for {selected_label}.")
                    else:
                        print(f"\nAvailable {selected_label} values:")
                        for i, value in enumerate(distinct_values, start=1):
                            print(f"{i}. {value}")
                        print("0. Back to field selection")

                        try:
                            value_choice = int(
                                input(f"Select a {selected_label} value to filter by: ")
                            )
                        except ValueError:
                            print("Invalid input. No value selected.")
                            value_choice = 0
                        except KeyboardInterrupt:
                            print("\nOperation cancelled.")
                            return

                        if 1 <= value_choice <= len(distinct_values):
                            selected_value = distinct_values[value_choice - 1]
                            print(f"Added filter: {selected_label} = {selected_value}")
                            filters[selected_key] = selected_value
                        elif value_choice != 0:
                            print("Invalid choice.")
                except Exception as e:
                    print(f"Error retrieving distinct values: {e}")
                finally:
                    conn.close()
            else:
                print("Could not connect to the database.")
        else:
            print("Invalid choice. Please try again.")

    if filters:
        print("\nActive filters:")
        for key, value in filters.items():
            field_label = filterable_fields.get(key, key)
            print(f"- {field_label}: {value}")
    else:
        print("\nNo active filters")

    conn = get_db_connection()
    if conn:
        try:
            if limit:
                filters["limit"] = limit

            filter_field = filters.pop("field", None)
            filter_value = filters.pop("value", None) if "value" in filters else None

            posts = (
                get_all_categorized_posts(conn, group_id, filters, filter_field, filter_value)
                if group_id
                else get_all_categorized_posts(conn, None, filters, filter_field, filter_value)
            )
            if not posts:
                print("No categorized posts found in the database.")
                return

            print(f"Found {len(posts)} categorized posts:")
            for post in posts:
                print("-" * 20)
                print(f"Post URL: {post.get('post_url', 'N/A')}")
                print(f"Author: {post.get('post_author_name', 'N/A')}")
                if post.get("post_author_profile_pic_url"):
                    print(f"Author Profile Pic: {post['post_author_profile_pic_url']}")
                if post.get("post_image_url"):
                    print(f"Post Image: {post['post_image_url']}")
                print(f"Posted At: {post.get('posted_at', 'N/A')}")
                print(f"Content: {post.get('post_content_raw', 'N/A')}")
                print(f"Category: {post.get('ai_category', 'N/A')}")
                if post.get("ai_sub_category"):
                    print(f"Sub-category: {post['ai_sub_category']}")
                print(f"Summary: {post.get('ai_summary', 'N/A')}")
                print(f"Potential Idea: {'Yes' if post.get('ai_is_potential_idea') else 'No'}")
                if post.get("ai_keywords"):
                    if isinstance(post["ai_keywords"], list):
                        print(f"Keywords: {', '.join(post['ai_keywords'])}")
                    else:
                        print(f"Keywords: {post['ai_keywords']}")
                if post.get("ai_reasoning"):
                    print(f"Reasoning: {post['ai_reasoning']}")

                comments = get_comments_for_post(conn, post["internal_post_id"])
                if comments:
                    print("  Comments:")
                    for comment in comments:
                        print(f"    - Commenter: {comment.get('commenter_name', 'N/A')}")
                        if comment.get("commenter_profile_pic_url"):
                            print(f"      Pic: {comment['commenter_profile_pic_url']}")
                        print(f"      Text: {comment.get('comment_text', 'N/A')}")
                else:
                    print("  No comments.")

        except Exception as e:
            print(f"An error occurred during viewing posts: {e}")
        finally:
            conn.close()
    else:
        print("Could not connect to the database.")


def handle_export_command(args):
    """Handles the export-data command."""
    from export import exporter

    filters = {
        "category": args.category,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "post_author": args.post_author,
        "comment_author": args.comment_author,
        "keyword": args.keyword,
        "min_comments": args.min_comments,
        "max_comments": args.max_comments,
        "is_idea": args.is_idea,
    }

    filters = {k: v for k, v in filters.items() if v is not None and v != ""}

    conn = get_db_connection()
    if not conn:
        logging.error("Failed to connect to database. Export aborted.")
        return

    try:
        result = exporter.fetch_data_for_export(conn, filters, args.entity)

        has_data = any(len(data) > 0 for data in result.values())
        if not has_data:
            logging.warning("No data found for the specified filters and entity.")
            return

        paths = exporter.get_output_paths(args.output, args.format)

        if args.format == "csv":
            exporter.export_to_csv(result, args.output)
            for data_type, path in paths.items():
                if result[data_type]:
                    logging.info(
                        f"Successfully exported {len(result[data_type])} {data_type} to CSV: {path}"
                    )
        elif args.format == "json":
            exporter.export_to_json(result, args.output)
            for data_type, path in paths.items():
                if result[data_type]:
                    logging.info(
                        f"Successfully exported {len(result[data_type])} {data_type} to JSON: {path}"
                    )
        else:
            logging.error(f"Unsupported export format: {args.format}")

    except Exception as e:
        logging.error(f"Error during export: {e}", exc_info=True)
    finally:
        conn.close()


def handle_export_intent_csv_command(args):
    """Handles custom plain-English CSV reports from existing DB data."""
    from ai.provider_factory import get_ai_provider
    from export.intent_csv_exporter import export_intent_csv_from_db

    filters = {
        "category": getattr(args, "category", None),
        "keyword": getattr(args, "keyword", None),
        "only_ideas": getattr(args, "only_ideas", False),
        "min_ai_relevance": getattr(args, "min_ai_relevance", None),
        "exclude_noise": not getattr(args, "include_noise", False),
    }
    filters = {k: v for k, v in filters.items() if v is not None and v != ""}

    conn = get_db_connection()
    if not conn:
        logging.error("Failed to connect to database. Intent CSV export aborted.")
        return {"ok": False, "error": "database connection failed"}

    try:
        provider = get_ai_provider()
        summary = export_intent_csv_from_db(
            conn,
            provider,
            query=args.query,
            output=args.output,
            group_id=getattr(args, "group_id", None),
            filters=filters,
            limit=getattr(args, "limit", 200),
            include_comments=not getattr(args, "no_comments", False),
            relevant_only=not getattr(args, "include_irrelevant", False),
            min_score=getattr(args, "min_score", 0.6),
        )
        if summary.get("ok"):
            logging.info(
                "Intent CSV exported %s/%s rows to %s with columns: %s",
                summary.get("rows_written"),
                summary.get("rows_considered"),
                summary.get("output_path"),
                ", ".join(summary.get("columns", [])),
            )
        else:
            logging.warning("Intent CSV export produced no file: %s", summary.get("error"))
        return summary
    except Exception as e:
        logging.error(f"Error during intent CSV export: {e}", exc_info=True)
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()


def handle_add_group_command(group_name: str, group_url: str):
    """Handles adding a new Facebook group to track."""
    logging.info(f"Adding new group: {group_name} ({group_url})")

    conn = get_db_connection()
    if not conn:
        logging.error("Could not connect to the database.")
        return

    try:
        group_id = add_group(conn, group_name, group_url)
        if group_id:
            logging.info(f"Successfully added group with ID: {group_id}")
        else:
            logging.error("Failed to add group - it may already exist")
    except Exception as e:
        logging.error(f"Error adding group: {e}")
    finally:
        conn.close()


def handle_list_groups_command():
    """Handles listing all tracked Facebook groups."""
    logging.info("Listing all groups...")

    conn = get_db_connection()
    if not conn:
        logging.error("Could not connect to the database.")
        return

    try:
        groups = list_groups(conn)
        if not groups:
            logging.info("No groups found in database.")
            return

        logging.info("\n===== Tracked Groups =====")
        for group in groups:
            print(f"ID: {group['group_id']}")
            print(f"Name: {group['group_name']}")
            print(f"URL: {group['group_url']}")
            print("-" * 20)
    except Exception as e:
        logging.error(f"Error listing groups: {e}")
    finally:
        conn.close()


def handle_remove_group_command(group_id: int):
    """Handles removing a group and its posts from tracking."""
    logging.info(f"Removing group with ID: {group_id}")

    conn = get_db_connection()
    if not conn:
        logging.error("Could not connect to the database.")
        return

    try:
        group = get_group_by_id(conn, group_id)
        if not group:
            logging.error(f"No group found with ID: {group_id}")
            return

        if remove_group(conn, group_id):
            logging.info(f"Successfully removed group {group['group_name']} (ID: {group_id})")
        else:
            logging.error(f"Failed to remove group {group_id}")
    except Exception as e:
        logging.error(f"Error removing group: {e}")
    finally:
        conn.close()


def handle_stats_command():
    """Handles the stats command to display summary statistics."""
    conn = get_db_connection()
    if not conn:
        logging.error("Could not connect to the database.")
        return

    try:
        stats = get_all_statistics(conn)

        print("\n===== Database Statistics =====")
        print(f"Total Posts: {stats['total_posts']}")
        print(f"Unprocessed Posts: {stats['unprocessed_posts']}")
        print(f"Total Comments: {stats['total_comments']}")
        print(f"Average Comments per Post: {stats['avg_comments_per_post']}")

        print("\nPosts per Category:")
        for category, count in stats["posts_per_category"]:
            print(f"  {category}: {count}")

        print("\nTop Authors by Post Count:")
        for author, count in stats["top_authors"]:
            print(f"  {author}: {count} posts")

    except Exception as e:
        logging.error(f"Error generating statistics: {e}")
    finally:
        conn.close()


def handle_auto_focus_command(
    sample_limit: int = 80,
    comments_per_post: int = 6,
    output_dir: str = "exports/obsidian",
    *,
    activate: bool = True,
):
    """Generate an opportunity-focused AI report from scraped data."""
    from ai.autofocus import build_auto_focus_report
    from ai.focus import set_active_focus
    from ai.provider_factory import get_ai_provider

    logging.info(
        "Running auto-focus: sample_limit=%s comments_per_post=%s output_dir=%s",
        sample_limit,
        comments_per_post,
        output_dir,
    )

    try:
        ai_provider = get_ai_provider()
    except Exception as e:
        logging.error(f"Failed to initialize AI provider for auto-focus: {e}")
        return None

    conn = get_db_connection()
    if not conn:
        logging.error("Could not connect to the database.")
        return None

    try:
        report = build_auto_focus_report(
            conn,
            ai_provider,
            sample_limit=sample_limit,
            comments_per_post=comments_per_post,
            output_dir=output_dir,
        )
        report_id = save_auto_focus_report(conn, report)
        report["report_id"] = report_id
        if activate:
            set_active_focus(conn, report["focus_text"])

        print("\n===== Auto Focus Report =====")
        print(f"Report ID: {report_id if report_id is not None else 'not saved'}")
        print(f"Active Focus: {report['focus_text']}")
        print(f"Obsidian Vault: {report.get('obsidian_path')}")
        print(f"Sampled Posts: {report.get('sample_post_count')}")
        print("\nExecutive Summary:")
        print(report.get("executive_summary") or "No summary returned.")
        print("\nTop Opportunities:")
        for idx, opp in enumerate((report.get("opportunities") or [])[:8], start=1):
            confidence = opp.get("confidence", 0)
            print(f"{idx}. {opp.get('title')} ({confidence:.2f})")
            if opp.get("audience"):
                print(f"   Audience: {opp['audience']}")
            if opp.get("suggested_offer"):
                print(f"   Offer: {opp['suggested_offer']}")
        return report
    except Exception as e:
        logging.error(f"Auto-focus failed: {type(e).__name__}: {e}", exc_info=True)
        return None
    finally:
        conn.close()


def check_first_run():
    """Check if this is first run and offer setup wizard."""
    if is_first_run():
        print("\n" + "=" * 60)
        print("  Welcome to FB Scrape Ideas!")
        print("=" * 60)
        print("\nIt looks like this is your first time running the app.")
        print("Let's set up your credentials.\n")

        try:
            setup = input("Run setup now? (y/n): ").lower().strip()
            if setup == "y":
                run_setup_wizard()
            else:
                print("\nYou can run setup later with: python main.py setup")
                print("Or credentials will be requested when needed.\n")
        except (EOFError, KeyboardInterrupt):
            print("\n\nSkipping setup. Credentials will be requested when needed.\n")


def handle_setup_command():
    """Handle the setup command to run the setup wizard."""
    print("\n" + "=" * 60)
    print("  FB Scrape Ideas - Setup")
    print("=" * 60)
    run_setup_wizard()


def handle_focus_command(action: str = "show", text: str | None = None):
    """Manage the active analysis focus.

    Args:
        action: 'show' (default), 'set', 'clear', or 'list'.
        text: focus text required when action == 'set'.
    """
    from ai.focus import (
        clear_active_focus,
        get_active_focus,
        list_focuses,
        set_active_focus,
    )

    conn = get_db_connection()
    if conn is None:
        logging.error("Could not connect to the database.")
        return
    try:
        if action == "show":
            current = get_active_focus(conn)
            if current:
                print(f"Active focus: {current}")
            else:
                print('No active focus set. Use `focus set "..."` to set one.')
        elif action == "set":
            if not text or not text.strip():
                print('Error: focus text is required. Usage: focus set "your focus text"')
                return
            set_active_focus(conn, text)
            print(f"Focus set: {text.strip()}")
        elif action == "clear":
            clear_active_focus(conn)
            print("Active focus cleared.")
        elif action == "list":
            entries = list_focuses(conn)
            if not entries:
                print("No focus entries recorded yet.")
                return
            print(f"{'ID':>4}  {'Active':>6}  Text")
            print("-" * 60)
            for e in entries:
                marker = "  *" if e.get("is_active") else ""
                print(f"{e['focus_id']:>4}  {marker:>6}  {e['focus_text']}")
        else:
            print(f"Unknown focus action: {action}")
    finally:
        conn.close()


def handle_prune_exports_command(directory: str = "exports", days: int = 30, dry_run: bool = False):
    """Delete files in `directory` whose mtime is older than `days` days."""
    if not os.path.isdir(directory):
        logging.warning(f"prune-exports: directory not found: {directory}")
        return
    cutoff = time.time() - days * 86400
    removed = 0
    kept = 0
    total_bytes = 0
    for entry in os.scandir(directory):
        if not entry.is_file():
            continue
        try:
            st = entry.stat()
        except OSError as e:
            logging.warning(f"prune-exports: stat failed for {entry.path}: {e}")
            continue
        if st.st_mtime < cutoff:
            total_bytes += st.st_size
            if dry_run:
                logging.info(f"[dry-run] would delete: {entry.path} ({st.st_size} bytes)")
            else:
                try:
                    os.remove(entry.path)
                    logging.info(f"deleted: {entry.path}")
                except OSError as e:
                    logging.warning(f"prune-exports: delete failed for {entry.path}: {e}")
                    continue
            removed += 1
        else:
            kept += 1
    verb = "would delete" if dry_run else "deleted"
    logging.info(
        f"prune-exports: {verb} {removed} file(s) "
        f"(~{total_bytes / 1024:.1f} KB), kept {kept}, dir={directory}, "
        f"older-than={days}d"
    )


def main():
    """Main entry point for the FB Scrape Ideas CLI application."""
    from cli.menu_handler import run_cli

    # Check for setup command first (before full CLI parsing)
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        handle_setup_command()
        return

    # Only show first-run wizard for interactive mode (no command-line args)
    # This prevents blocking when running CLI commands
    if len(sys.argv) == 1:
        check_first_run()

    try:
        init_db()

        conn = get_db_connection()
        if conn is None:
            logging.error("Failed to connect to database after initialization")
            return

        cursor = conn.cursor()

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
        required_tables = {"Groups", "Posts", "Comments"}

        missing_tables = required_tables - tables
        if missing_tables:
            logging.error(f"Missing required tables: {missing_tables}")
            conn.close()
            return

        conn.close()
        logging.info("Database initialized successfully with all required tables.")
    except Exception as e:
        logging.error(f"Database initialization failed: {e}")
        return

    command_handlers = {
        "scrape": handle_scrape_command,
        "process_ai": handle_process_ai_command,
        "view": handle_view_command,
        "export": handle_export_command,
        "export_intent_csv": handle_export_intent_csv_command,
        "add_group": handle_add_group_command,
        "list_groups": handle_list_groups_command,
        "remove_group": handle_remove_group_command,
        "stats": handle_stats_command,
        "prune_exports": handle_prune_exports_command,
        "focus": handle_focus_command,
        "auto_focus": handle_auto_focus_command,
    }

    run_cli(command_handlers)


if __name__ == "__main__":
    main()
