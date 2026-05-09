import concurrent.futures
import json
import logging
import os
import random
import re
import tempfile
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

import dateparser
import requests
from bs4 import BeautifulSoup
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    NoSuchElementException,
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webdriver import WebDriver
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .timestamp_parser import parse_fb_timestamp

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger().setLevel(logging.INFO)

POST_CONTAINER_S = (
    By.CSS_SELECTOR,
    'div.x1yztbdb.x1n2onr6.xh8yej3.x1ja2u2z, div[role="article"], div[data-ad-preview="message"], div[data-pagelet^="FeedUnit_"]',
)
POST_PERMALINK_XPATH_S = (
    By.XPATH,
    ".//a[contains(@href, '/posts/')] | .//a[contains(@href, '/videos/')] | .//a[contains(@href, '/photos/')] | .//abbr/ancestor::a",
)
POST_TIMESTAMP_FALLBACK_XPATH_S = (By.XPATH, ".//abbr | .//a/span[@data-lexical-text='true']")
FEED_OR_SCROLLER_S = (By.CSS_SELECTOR, "div[role='feed'], div[data-testid='post_scroller']")
FEED_OR_SCROLLER_XPATH_S = (By.XPATH, "//div[@role='feed'] | //div[@data-testid='post_scroller']")
SEE_MORE_BUTTON_XPATH_S = (
    By.XPATH,
    ".//div[@role='button'][contains(., 'See more') or contains(., 'Show more')] | .//a[contains(., 'See more') or contains(., 'Show more')]",
)

POST_CONTAINER_BS = 'div.x1yztbdb.x1n2onr6.xh8yej3.x1ja2u2z, div[role="article"]'

AUTHOR_PIC_SVG_IMG_BS = "div:first-child svg image"
AUTHOR_PIC_IMG_BS = 'div:first-child img[alt*="profile picture"], div:first-child img[data-imgperflogname*="profile"]'
SPECIFIC_AUTHOR_PIC_BS = 'div[role="button"] svg image'
AUTHOR_PROFILE_PIC_BS = f"{AUTHOR_PIC_SVG_IMG_BS}, {AUTHOR_PIC_IMG_BS}, {SPECIFIC_AUTHOR_PIC_BS}"

AUTHOR_NAME_PRIMARY_BS = 'h2 strong, h2 a[role="link"] strong, h3 strong, h3 a[role="link"] strong, a[aria-label][href*="/user/"] > strong, a[aria-label][href*="/profile.php"] > strong'
ANON_AUTHOR_NAME_BS = 'h2[id^="«r"] strong object div'
GENERAL_AUTHOR_NAME_BS = 'a[href*="/groups/"][href*="/user/"] span, a[href*="/profile.php"] span, span > strong > a[role="link"]'
AUTHOR_NAME_BS = f"{AUTHOR_NAME_PRIMARY_BS}, {ANON_AUTHOR_NAME_BS}, {GENERAL_AUTHOR_NAME_BS}"

POST_TEXT_CONTAINER_BS = 'div[data-ad-rendering-role="story_message"], div[data-ad-preview="message"], div[data-ad-comet-preview="message"]'
GENERIC_TEXT_DIV_BS = (
    'div[dir="auto"]:not([class*=" "]):not(:has(button)):not(:has(a[role="button"]))'
)

POST_IMAGE_BS = (
    'img.x168nmei, div[data-imgperflogname="MediaGridPhoto"] img, div[style*="background-image"]'
)

COMMENT_CONTAINER_BS = 'div[aria-label*="Comment by"], ul > li div[role="article"]'

COMMENTER_PIC_SVG_IMG_BS = "svg image"
COMMENTER_PIC_IMG_BS = 'img[alt*="profile picture"], img[data-imgperflogname*="profile"]'
SPECIFIC_COMMENTER_PIC_BS = 'a[role="link"] svg image'
COMMENTER_PROFILE_PIC_BS = (
    f"{COMMENTER_PIC_SVG_IMG_BS}, {COMMENTER_PIC_IMG_BS}, {SPECIFIC_COMMENTER_PIC_BS}"
)


COMMENTER_NAME_PRIMARY_BS = 'a[href*="/user/"] span, a[href*="/profile.php"] span, span > a[role="link"] > span > span[dir="auto"]'
GENERAL_COMMENTER_NAME_BS = (
    'div[role="button"] > strong > span, a[aria-hidden="false"][role="link"]'
)
COMMENTER_NAME_BS = f"{COMMENTER_NAME_PRIMARY_BS}, {GENERAL_COMMENTER_NAME_BS}"

COMMENT_TEXT_PRIMARY_BS = (
    'div[data-ad-preview="message"] > span, div[dir="auto"][style="text-align: start;"]'
)
COMMENT_TEXT_CONTAINER_FALLBACK_BS = ".xmjcpbm.xtq9sad + div, .xv55zj0 + div"
COMMENT_ACTUAL_TEXT_FALLBACK_BS = 'div[dir="auto"], span[dir="auto"]'

COMMENT_ID_LINK_BS = "a[href*='comment_id=']"
COMMENT_TIMESTAMP_ABBR_BS = "abbr[title]"
COMMENT_TIMESTAMP_LINK_BS = "a[aria-label*='Comment permalink']"

POST_TIMESTAMP_ABBR_BS = "abbr[title]"
POST_TIMESTAMP_LINK_TEXT_BS = 'a[href*="/posts/"] span[data-lexical-text="true"], a[href*="/videos/"] span[data-lexical-text="true"], a[href*="/photos/"] span[data-lexical-text="true"]'


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(
        (NoSuchElementException, StaleElementReferenceException, TimeoutException)
    ),
    reraise=True,
)
def check_facebook_session(driver: WebDriver) -> bool:
    """
    Checks if the current Selenium WebDriver instance is still logged into Facebook.
    A simple check is to see if a known element on the logged-in homepage exists.
    """
    logging.info("Checking Facebook session status...")
    try:
        driver.get("https://www.facebook.com/")
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located(
                (By.CSS_SELECTOR, "div[role='feed'], a[aria-label='Home']")
            )
        )
        logging.debug("Session appears to be active.")
        return True
    except (TimeoutException, NoSuchElementException, WebDriverException) as e:
        logging.warning(f"Session appears to be inactive or check failed: {e}")
        return False


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(
        (NoSuchElementException, StaleElementReferenceException, TimeoutException)
    ),
    reraise=True,
)
def _find_first(driver, selectors, timeout=20, what="element"):
    """Try each (by, value) selector; return the first one that becomes visible.

    Logs every attempt so timeouts are easy to debug.
    """
    last_exc = None
    for by, value in selectors:
        logging.info(f"  trying {what} selector: {by} = {value!r}")
        try:
            el = WebDriverWait(driver, timeout).until(
                EC.visibility_of_element_located((by, value))
            )
            logging.info(f"  ✓ {what} matched: {by} = {value!r}")
            return el
        except (NoSuchElementException, TimeoutException) as e:
            last_exc = e
            logging.info(f"  ✗ {what} selector did not match within {timeout}s")
    raise TimeoutException(
        f"None of {len(selectors)} selectors for {what} matched. "
        f"Last error: {last_exc}"
    )


def _click_first(driver, selectors, timeout=20, what="element"):
    last_exc = None
    for by, value in selectors:
        logging.info(f"  trying clickable {what} selector: {by} = {value!r}")
        try:
            el = WebDriverWait(driver, timeout).until(
                EC.element_to_be_clickable((by, value))
            )
            logging.info(f"  ✓ {what} clickable: {by} = {value!r}")
            return el
        except (NoSuchElementException, TimeoutException) as e:
            last_exc = e
            logging.info(f"  ✗ {what} not clickable")
    raise TimeoutException(
        f"None of {len(selectors)} selectors for {what} were clickable. "
        f"Last error: {last_exc}"
    )


def login_to_facebook(driver: WebDriver, username: str, password: str) -> bool:
    """
    Automates logging into Facebook using provided credentials.

    Resilient against multiple FB markup variants:
      - legacy form (#email / #pass / name="login")
      - 2024+ Meta-rebrand form (placeholder-based, autocomplete attributes)
      - cookie banners

    Returns:
        True if login is successful, False otherwise.
    """
    login_successful = False
    try:
        # First, check whether the persistent profile already has a valid
        # session. If so, skip the form entirely — the previous run's cookies
        # (including the "trusted device" 2FA flag) keep us signed in.
        logging.info("Checking for an existing FB session…")
        driver.get("https://www.facebook.com/")
        time.sleep(3)
        cur = driver.current_url.lower()
        logging.info(f"After visiting facebook.com: URL={driver.current_url}")
        if (
            "login" not in cur
            and "checkpoint" not in cur
            and "two_step" not in cur
        ):
            try:
                WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located(
                        (
                            By.CSS_SELECTOR,
                            "div[role='feed'], a[aria-label='Home'], "
                            "div[data-pagelet*='Feed'], div[role='banner']",
                        )
                    )
                )
                logging.info(
                    "✓ Already logged in via persistent profile — "
                    "skipping login form."
                )
                return True
            except TimeoutException:
                logging.info(
                    "No existing session detected; falling through to "
                    "credential-based login."
                )

        target_url = "https://www.facebook.com/login.php"
        logging.info(f"Navigating to Facebook login page: {target_url}")
        driver.get(target_url)
        time.sleep(2)
        logging.info(f"Page loaded. Current URL: {driver.current_url}")
        logging.info(f"Page title: {driver.title!r}")

        # ---- cookie banner (best-effort) ----
        try:
            accept_button = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable(
                    (By.CSS_SELECTOR, "button[data-cookiebanner='accept_button']")
                )
            )
            accept_button.click()
            logging.info("Accepted cookie consent.")
            time.sleep(1)
        except (NoSuchElementException, TimeoutException):
            logging.info("No cookie banner (or already dismissed).")

        # ---- email field ----
        logging.info("Locating email/phone field…")
        email_field = _find_first(
            driver,
            selectors=[
                (By.ID, "email"),
                (By.NAME, "email"),
                (By.CSS_SELECTOR, "input[autocomplete='username']"),
                (By.CSS_SELECTOR, "input[name='email']"),
                (By.CSS_SELECTOR, "input[type='text'][placeholder*='mail' i]"),
                (By.CSS_SELECTOR, "input[placeholder*='mobile' i]"),
                (By.XPATH, "//input[@type='text' and (contains(@placeholder,'mail') or contains(@placeholder,'mobile') or contains(@aria-label,'mail'))]"),
            ],
            timeout=15,
            what="email-field",
        )
        email_field.clear()
        email_field.send_keys(username)
        logging.info("Username entered.")

        # ---- password field ----
        logging.info("Locating password field…")
        password_field = _find_first(
            driver,
            selectors=[
                (By.ID, "pass"),
                (By.NAME, "pass"),
                (By.CSS_SELECTOR, "input[autocomplete='current-password']"),
                (By.CSS_SELECTOR, "input[type='password']"),
            ],
            timeout=15,
            what="password-field",
        )
        password_field.clear()
        password_field.send_keys(password)
        logging.info("Password entered.")

        # ---- login button ----
        logging.info("Locating login button…")
        login_button = _click_first(
            driver,
            selectors=[
                (By.NAME, "login"),
                (By.ID, "loginbutton"),
                (By.CSS_SELECTOR, "button[name='login']"),
                (By.CSS_SELECTOR, "button[type='submit']"),
                (By.XPATH, "//button[.//span[normalize-space()='Log in'] or normalize-space()='Log in' or @value='Log in']"),
                (By.XPATH, "//div[@role='button' and (contains(.,'Log in') or contains(.,'Log In'))]"),
            ],
            timeout=15,
            what="login-button",
        )
        login_button.click()
        logging.info("Login button clicked. Waiting for post-login redirect…")

        # ---- post-login detection ----
        # Wait until URL leaves /login.php — that's the only reliable signal
        # that FB accepted credentials. Anything else (role=main, etc.) is
        # also rendered on the login page itself and yields false positives.
        try:
            WebDriverWait(driver, 30).until(
                lambda d: "login.php" not in d.current_url.lower()
            )
            logging.info(f"URL changed off /login.php → {driver.current_url}")

            # If FB demands 2FA / a security checkpoint, pause and let the
            # user solve it manually in the visible Chrome window. With a
            # persistent profile (--user-data-dir) this only happens once.
            if any(
                tok in driver.current_url.lower()
                for tok in ("two_step_verification", "checkpoint", "/login/device-based")
            ):
                manual_wait_s = int(os.environ.get("FB_MANUAL_2FA_WAIT", "300"))
                logging.warning(
                    f"⚠️  Facebook is asking for 2FA / a security check. "
                    f"Please solve it MANUALLY in the open Chrome window. "
                    f"Waiting up to {manual_wait_s}s for you to finish…"
                )
                WebDriverWait(driver, manual_wait_s).until(
                    lambda d: not any(
                        tok in d.current_url.lower()
                        for tok in (
                            "two_step_verification",
                            "checkpoint",
                            "login.php",
                            "/login/device-based",
                        )
                    )
                )
                logging.info(
                    f"2FA cleared. Now at: {driver.current_url}"
                )

            # now wait for actual feed / home shell
            WebDriverWait(driver, 30).until(
                EC.presence_of_element_located(
                    (
                        By.CSS_SELECTOR,
                        "div[role='feed'], a[aria-label='Home'], "
                        "div[data-pagelet*='Feed'], div[role='banner']",
                    )
                )
            )
            logging.info(
                f"Login successful. Current URL: {driver.current_url}, "
                f"title: {driver.title!r}"
            )
            login_successful = True
        except TimeoutException:
            cur = driver.current_url
            logging.warning(
                f"Post-login wait timed out. Current URL: {cur}, "
                f"title: {driver.title!r}"
            )
            if "checkpoint" in cur.lower() or "two_step" in cur.lower():
                logging.error(
                    "Facebook is showing a security checkpoint / 2FA page. "
                    "Solve it manually in the open Chrome window, then re-run."
                )
            error_message = driver.find_elements(
                By.CSS_SELECTOR,
                "div[data-testid='login_error_message'], "
                "div._9ay7, div._62fz",
            )
            if error_message:
                logging.error(
                    f"Facebook login error: {error_message[0].text!r}"
                )
            try:
                tmp = tempfile.gettempdir()
                shot = os.path.join(tmp, "fb_login_failure.png")
                html_path = os.path.join(tmp, "fb_login_failure.html")
                driver.save_screenshot(shot)
                with open(html_path, "w") as f:
                    f.write(driver.page_source)
                logging.error(f"Saved diagnostics: {shot} + {html_path}")
            except Exception as diag_err:
                logging.debug(f"Could not save login diagnostics: {diag_err}")
            login_successful = False

    except (NoSuchElementException, TimeoutException) as e:
        logging.error(
            f"Selenium element error during login (username={username[:3]}***): "
            f"{type(e).__name__}: {e}"
        )
        try:
            tmp = tempfile.gettempdir()
            shot = os.path.join(tmp, "fb_login_failure.png")
            html = os.path.join(tmp, "fb_login_failure.html")
            driver.save_screenshot(shot)
            with open(html, "w") as f:
                f.write(driver.page_source)
            logging.error(
                f"Saved diagnostics: screenshot={shot}, html={html}, "
                f"current_url={driver.current_url}"
            )
        except Exception as inner:
            logging.error(f"Could not save diagnostics: {inner}")
        login_successful = False
    except WebDriverException as e:
        logging.error(
            f"WebDriver error during login (username={username[:3]}***): "
            f"{type(e).__name__}: {e}"
        )
        login_successful = False
    except Exception as e:
        logging.error(
            f"An unexpected error occurred during login "
            f"(username={username[:3]}***): {type(e).__name__}: {e}"
        )
        login_successful = False

    return login_successful


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(
        (NoSuchElementException, StaleElementReferenceException, TimeoutException)
    ),
    reraise=True,
)
def _get_post_identifiers_from_element(
    post_element: Any, group_url_for_logging: str
) -> tuple[str | None, str | None, bool]:
    """
    Extracts post_url and post_id from a Selenium WebElement.
    Also determines if the element is likely a valid post.
    This function is called by the main thread.
    """
    post_url = None
    post_id = None
    is_valid_post_candidate = False

    try:
        link_elements = post_element.find_elements(
            POST_PERMALINK_XPATH_S[0], POST_PERMALINK_XPATH_S[1]
        )
        if link_elements:
            raw_url = link_elements[0].get_attribute("href")
            if raw_url:
                parsed_url = urlparse(raw_url)
                if "facebook.com" in parsed_url.netloc:
                    post_url = parsed_url.scheme + "://" + parsed_url.netloc + parsed_url.path
                    is_valid_post_candidate = True

                    path_parts = parsed_url.path.split("/")
                    for part_name in ["posts", "videos", "photos", "watch", "story"]:
                        if part_name in path_parts:
                            try:
                                id_candidate = path_parts[path_parts.index(part_name) + 1]
                                if id_candidate.isdigit() or re.match(
                                    r"^[a-zA-Z0-9._-]+$", id_candidate
                                ):
                                    post_id = id_candidate
                                    break
                            except IndexError:
                                pass

                    if not post_id:
                        query_params = parse_qs(parsed_url.query)
                        for q_param in ["story_fbid", "fbid", "v", "photo_id", "id"]:
                            if q_param in query_params and query_params[q_param][0].strip():
                                post_id = query_params[q_param][0]
                                break

                    if not post_id:
                        id_match = re.search(r"/(\d{10,})/?", parsed_url.path)
                        if id_match:
                            post_id = id_match.group(1)

        if not is_valid_post_candidate:
            try:
                post_element.find_element(
                    POST_TIMESTAMP_FALLBACK_XPATH_S[0], POST_TIMESTAMP_FALLBACK_XPATH_S[1]
                )
                is_valid_post_candidate = True
            except NoSuchElementException:
                is_valid_post_candidate = False

        if is_valid_post_candidate and not post_id:
            try:
                post_id = f"generated_{uuid.uuid4().hex[:12]}"
                logging.debug(
                    f"Generated fallback post_id: {post_id} for post at {post_url or 'unknown URL'} in group {group_url_for_logging}"
                )
            except Exception as e_gen_id:
                logging.warning(f"Could not generate fallback post_id: {e_gen_id}")
                post_id = f"generated_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    except NoSuchElementException:
        logging.debug(
            f"Could not find standard post link/identifier elements in group {group_url_for_logging}."
        )
        is_valid_post_candidate = False
    except StaleElementReferenceException:
        # Expected during DOM mutations while scrolling; caller will retry on next scroll.
        logging.debug(
            f"Stale element while extracting post identifiers in group {group_url_for_logging}; will retry on next scroll."
        )
        is_valid_post_candidate = False
    except Exception as e:
        logging.warning(
            f"Error in _get_post_identifiers_from_element for group {group_url_for_logging}: {e}"
        )
        is_valid_post_candidate = False

    return post_url, post_id, is_valid_post_candidate


def _extract_data_from_post_html(
    post_html_content: str,
    post_url_from_main: str | None,
    post_id_from_main: str | None,
    group_url_context: str,
    fields_to_scrape: list[str] | None = None,
) -> dict[str, Any] | None:
    """
    Extracts detailed information from a post's HTML content using BeautifulSoup.
    Selectively scrapes fields based on fields_to_scrape.
    This function is executed by worker threads and does not use Selenium WebDriver.
    """
    soup = BeautifulSoup(post_html_content, "html.parser")
    post_data = {
        "facebook_post_id": post_id_from_main,
        "post_url": post_url_from_main,
        "content_text": "N/A",
        "posted_at": None,
        "scraped_at": datetime.now(UTC).isoformat(),
        "post_author_name": None,
        "post_author_profile_pic_url": None,
        "post_image_url": None,
        "comments": [],
    }

    scrape_all_fields = not fields_to_scrape

    if scrape_all_fields or "post_author_profile_pic_url" in fields_to_scrape:
        try:
            author_pic_el = soup.select_one(AUTHOR_PROFILE_PIC_BS)
            if author_pic_el:
                if author_pic_el.name == "image" and author_pic_el.has_attr("xlink:href"):
                    post_data["post_author_profile_pic_url"] = author_pic_el["xlink:href"]
                elif author_pic_el.name == "img" and author_pic_el.has_attr("src"):
                    post_data["post_author_profile_pic_url"] = author_pic_el["src"]
        except Exception as e:
            logging.debug(
                f"BS: Could not extract author profile picture for post {post_id_from_main}: {e}"
            )

    if scrape_all_fields or "post_author_name" in fields_to_scrape:
        try:
            author_name_el = soup.select_one(AUTHOR_NAME_BS)
            if author_name_el:
                post_data["post_author_name"] = author_name_el.get_text(strip=True)
        except Exception as e:
            logging.debug(f"BS: Could not extract author name for post {post_id_from_main}: {e}")

    if scrape_all_fields or "content_text" in fields_to_scrape:
        try:
            text_content = "N/A"
            text_container = soup.select_one(POST_TEXT_CONTAINER_BS)
            if text_container:
                parts = []
                for elem in text_container.find_all(string=False, recursive=False):
                    if not elem.find(["button", "a"], attrs={"role": "button"}):
                        elem_text = elem.get_text(separator=" ", strip=True)
                        if elem_text:
                            parts.append(elem_text)
                if parts:
                    text_content = "\n".join(parts)
                else:
                    text_content = text_container.get_text(separator=" ", strip=True)

            if not text_content or text_content == "N/A":
                generic_text_div = soup.select_one(GENERIC_TEXT_DIV_BS)
                if generic_text_div:
                    text_content = generic_text_div.get_text(separator=" ", strip=True)

            post_data["content_text"] = (
                text_content if text_content and text_content.strip() else "N/A"
            )
        except Exception as e:
            logging.error(
                f"BS: Error extracting post text for {post_id_from_main}: {e}", exc_info=True
            )
            post_data["content_text"] = "N/A"

    if scrape_all_fields or "post_image_url" in fields_to_scrape:
        try:
            img_el = soup.select_one(POST_IMAGE_BS)
            if img_el:
                if img_el.name == "img" and img_el.has_attr("src"):
                    post_data["post_image_url"] = img_el["src"]
                elif img_el.name == "div" and img_el.has_attr("style"):
                    style_attr = img_el["style"]
                    match = re.search(r'background-image:\s*url\("?([^")]*)"?\)', style_attr)
                    if match:
                        post_data["post_image_url"] = match.group(1)
        except Exception as e:
            logging.debug(f"BS: Could not extract post image for {post_id_from_main}: {e}")

    if scrape_all_fields or "posted_at" in fields_to_scrape:
        try:
            raw_timestamp = None
            abbr_el = soup.select_one(POST_TIMESTAMP_ABBR_BS)
            if abbr_el and abbr_el.get("title"):
                raw_timestamp = abbr_el.get("title")
                logging.debug(
                    f"BS: Timestamp from abbr[@title]: {raw_timestamp} for post {post_id_from_main}"
                )

            if not raw_timestamp:
                time_link_el = soup.select_one(POST_TIMESTAMP_LINK_TEXT_BS)
                if time_link_el:
                    raw_timestamp = time_link_el.get_text(strip=True)
                    logging.debug(
                        f"BS: Timestamp from specific link text: {raw_timestamp} for post {post_id_from_main}"
                    )

            if not raw_timestamp:
                potential_time_links = soup.select(
                    'div[role="article"] a[href*="/posts/"], div[role="article"] a[href*="/videos/"], div[role="article"] a[href*="/photos/"], div[role="article"] a[aria-label]'
                )
                for link in potential_time_links:
                    link_title = link.get("title")
                    if link_title and len(link_title) > 5:
                        if dateparser.parse(link_title, settings={"STRICT_PARSING": False}):
                            raw_timestamp = link_title
                            logging.debug(
                                f"BS: Timestamp from potential link title: {raw_timestamp} for post {post_id_from_main}"
                            )
                            break

                    if raw_timestamp:
                        break

                    link_aria_label = link.get("aria-label")
                    if link_aria_label and len(link_aria_label) > 5:
                        if dateparser.parse(link_aria_label, settings={"STRICT_PARSING": False}):
                            raw_timestamp = link_aria_label
                            logging.debug(
                                f"BS: Timestamp from potential link aria-label: {raw_timestamp} for post {post_id_from_main}"
                            )
                            break

                    if raw_timestamp:
                        break

                    link_text = link.get_text(strip=True)
                    if (
                        link_text
                        and len(link_text) > 2
                        and len(link_text) < 30
                        and not (
                            link_text.lower() == (post_data.get("post_author_name") or "").lower()
                            or "comment" in link_text.lower()
                        )
                    ):
                        if dateparser.parse(link_text, settings={"STRICT_PARSING": False}):
                            raw_timestamp = link_text
                            logging.debug(
                                f"BS: Timestamp from potential link text: {raw_timestamp} for post {post_id_from_main}"
                            )
                            break
                if not raw_timestamp:
                    logging.debug(
                        f"BS: All timestamp extraction methods failed for post {post_id_from_main}"
                    )

            if raw_timestamp:
                parsed_dt = parse_fb_timestamp(raw_timestamp)
                if parsed_dt:
                    post_data["posted_at"] = parsed_dt.isoformat()
                    logging.debug(
                        f"BS: Successfully parsed timestamp '{raw_timestamp}' to '{post_data['posted_at']}' for post {post_id_from_main}"
                    )
                else:
                    logging.warning(
                        f"BS: Failed to parse raw timestamp '{raw_timestamp}' for post {post_id_from_main}"
                    )
                    post_data["posted_at"] = None
            else:
                logging.debug(
                    f"BS: Could not extract any raw timestamp string for post {post_id_from_main}"
                )
                post_data["posted_at"] = None
        except Exception as e:
            logging.warning(
                f"BS: Error during timestamp extraction for post {post_id_from_main}: {e}",
                exc_info=True,
            )
            post_data["posted_at"] = None

    if scrape_all_fields or "comments" in fields_to_scrape:
        try:
            comment_elements_soup = soup.select(COMMENT_CONTAINER_BS)
            for comment_s_el in comment_elements_soup:
                comment_details = {
                    "commenterProfilePic": None,
                    "commenterName": None,
                    "commentText": "N/A",
                    "commentFacebookId": None,
                    "comment_timestamp": None,
                }
                if scrape_all_fields or "commenterProfilePic" in fields_to_scrape:
                    commenter_pic_s_el = comment_s_el.select_one(COMMENTER_PROFILE_PIC_BS)
                    if commenter_pic_s_el:
                        if commenter_pic_s_el.name == "image" and commenter_pic_s_el.has_attr(
                            "xlink:href"
                        ):
                            comment_details["commenterProfilePic"] = commenter_pic_s_el[
                                "xlink:href"
                            ]
                        elif commenter_pic_s_el.name == "img" and commenter_pic_s_el.has_attr(
                            "src"
                        ):
                            comment_details["commenterProfilePic"] = commenter_pic_s_el["src"]

                if scrape_all_fields or "commenterName" in fields_to_scrape:
                    commenter_name_s_el = comment_s_el.select_one(COMMENTER_NAME_BS)
                    if commenter_name_s_el:
                        comment_details["commenterName"] = commenter_name_s_el.get_text(strip=True)

                if scrape_all_fields or "commentText" in fields_to_scrape:
                    comment_text_s_el = comment_s_el.select_one(COMMENT_TEXT_PRIMARY_BS)
                    if comment_text_s_el:
                        comment_details["commentText"] = comment_text_s_el.get_text(strip=True)
                    else:
                        fb_text_container = comment_s_el.select_one(
                            COMMENT_TEXT_CONTAINER_FALLBACK_BS
                        )
                        if fb_text_container:
                            actual_text_el = fb_text_container.select_one(
                                COMMENT_ACTUAL_TEXT_FALLBACK_BS
                            )
                            if actual_text_el:
                                comment_details["commentText"] = actual_text_el.get_text(strip=True)
                            elif fb_text_container.get_text(strip=True):
                                comment_details["commentText"] = fb_text_container.get_text(
                                    strip=True
                                )

                if scrape_all_fields or "commentFacebookId" in fields_to_scrape:
                    comment_id_link = comment_s_el.select_one(COMMENT_ID_LINK_BS)
                    if comment_id_link and comment_id_link.has_attr("href"):
                        parsed_comment_url = urlparse(comment_id_link["href"])
                        comment_id_qs = parse_qs(parsed_comment_url.query)
                        if "comment_id" in comment_id_qs:
                            comment_details["commentFacebookId"] = comment_id_qs["comment_id"][0]
                    if not comment_details["commentFacebookId"] and comment_s_el.has_attr(
                        "data-commentid"
                    ):
                        comment_details["commentFacebookId"] = comment_s_el["data-commentid"]
                    if not comment_details["commentFacebookId"]:
                        comment_details["commentFacebookId"] = (
                            f"bs_fallback_{uuid.uuid4().hex[:10]}"
                        )

                if scrape_all_fields or "comment_timestamp" in fields_to_scrape:
                    raw_comment_time = None
                    comment_time_abbr_el = comment_s_el.select_one(COMMENT_TIMESTAMP_ABBR_BS)
                    if comment_time_abbr_el and comment_time_abbr_el.get("title"):
                        raw_comment_time = comment_time_abbr_el["title"]
                    else:
                        comment_time_link_el = comment_s_el.select_one(COMMENT_TIMESTAMP_LINK_BS)
                        if comment_time_link_el:
                            raw_comment_time = comment_time_link_el.get(
                                "aria-label"
                            ) or comment_time_link_el.get_text(strip=True)
                    if raw_comment_time:
                        parsed_comment_dt = parse_fb_timestamp(raw_comment_time)
                        comment_details["comment_timestamp"] = (
                            parsed_comment_dt.isoformat() if parsed_comment_dt else None
                        )

                if comment_details["commenterName"] or (
                    comment_details["commentText"] and comment_details["commentText"] != "N/A"
                ):
                    post_data["comments"].append(comment_details)
            logging.debug(
                f"BS: Extracted {len(post_data['comments'])} comments for post {post_id_from_main}"
            )
        except Exception as e:
            logging.warning(f"BS: Error extracting comments for post {post_id_from_main}: {e}")

    if (post_data["post_url"] or post_data["facebook_post_id"]) and (
        post_data["content_text"] != "N/A"
        or post_data["posted_at"] is not None
        or post_data["post_author_name"] is not None
    ):
        return post_data
    else:
        logging.debug(
            f"BS: Skipping post {post_id_from_main} due to missing essential data (URL/ID, Text, Time, Author)."
        )
        return None


def scrape_authenticated_group(
    driver: WebDriver, group_url: str, num_posts: int, fields_to_scrape: list[str] | None = None
) -> Iterator[dict[str, Any]]:
    """
    Scrapes posts from a Facebook group, yielding data for each post.
    Uses parallel processing for HTML parsing and selective field scraping.

    Args:
        driver: An initialized and authenticated Selenium WebDriver instance.
        group_url: The URL of the Facebook group.
        num_posts: The number of posts to attempt to scrape.

    Returns:
        A list of dictionaries, each representing a post with essential information.
    """
    processed_post_urls: set[str] = set()
    processed_post_ids: set[str] = set()

    logging.info(f"Navigating to group: {group_url}")
    try:
        # FB sometimes redirects direct /groups/<id> hits to / when there's
        # no referrer (anti-automation heuristic). Visit the Groups hub
        # first so the next navigation looks like a normal in-app click.
        try:
            driver.get("https://www.facebook.com/groups/feed/")
            time.sleep(3)
            logging.info(
                f"Groups hub loaded. URL: {driver.current_url}"
            )
        except Exception as e:
            logging.warning(f"Could not load /groups/feed/ first: {e}")

        driver.get(group_url)
        time.sleep(3)
        # Dismiss any post-login modal (e.g. "Remember password",
        # "Save your login info") that might intercept the page.
        try:
            from selenium.webdriver.common.keys import Keys

            driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ESCAPE)
            time.sleep(1)
        except Exception:
            pass

        # If FB still redirected us away from the group URL, retry up to
        # 4 times with longer waits — FB's SPA can take 10+ seconds to
        # settle on the group route after the first hit.
        for attempt in range(1, 5):
            if "/groups/" in driver.current_url and "/feed" not in driver.current_url.split("?")[0].rstrip("/"):
                break
            logging.info(
                f"[attempt {attempt}/4] FB at {driver.current_url} "
                f"— re-navigating to group."
            )
            driver.get(group_url)
            time.sleep(5 + attempt * 2)

        logging.info(
            f"Group page loaded. URL: {driver.current_url}, "
            f"title: {driver.title!r}"
        )

        # Wait for feed element and at least one post
        try:
            WebDriverWait(driver, 30).until(
                EC.presence_of_element_located(FEED_OR_SCROLLER_S)
            )
            logging.info("Feed element found.")
        except TimeoutException:
            try:
                tmp = tempfile.gettempdir()
                shot = os.path.join(tmp, "fb_group_failure.png")
                html_path = os.path.join(tmp, "fb_group_failure.html")
                driver.save_screenshot(shot)
                with open(html_path, "w") as f:
                    f.write(driver.page_source)
                logging.error(
                    f"Group feed not found. URL={driver.current_url}, "
                    f"title={driver.title!r}. Saved diagnostics to "
                    f"{shot} and {html_path}. "
                    "Common causes: not a member of the group, group is "
                    "private/restricted, group URL is wrong, or FB requires "
                    "another verification step."
                )
            except Exception as diag_err:
                logging.debug(f"Could not save group-load diagnostics: {diag_err}")
            raise

        # Wait for at least one post to appear
        WebDriverWait(driver, 30).until(EC.presence_of_element_located(POST_CONTAINER_S))
        logging.debug("At least one post detected.")

        if (
            "groups/" not in driver.current_url
            or "not_found" in driver.current_url
            or "login" in driver.current_url
        ):
            logging.warning(
                f"Potential issue accessing group URL {group_url}. Current URL: {driver.current_url}. May require manual navigation or login handling."
            )
            if group_url not in driver.current_url:
                driver.get(group_url)
                WebDriverWait(driver, 30).until(
                    EC.presence_of_element_located(FEED_OR_SCROLLER_XPATH_S)
                )

        extracted_count = 0
        max_scroll_attempts = 50
        consecutive_no_new_posts = 0
        MAX_CONSECUTIVE_NO_POSTS = 3
        MAX_WORKERS = 5

        logging.info(
            f"Starting to scrape up to {num_posts} posts from {group_url} using {MAX_WORKERS} workers..."
        )

        scroll_attempt = 0
        last_on_page_post_count = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            active_futures: list[concurrent.futures.Future] = []

            while extracted_count < num_posts and scroll_attempt < max_scroll_attempts:
                scroll_attempt += 1

                # Scroll to bottom to ensure all posts load
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")

                # Rate limiting with random jitter to avoid detection
                scroll_delay = random.uniform(1.5, 3.5)
                logging.debug(
                    f"Scroll {scroll_attempt}: Waiting {scroll_delay:.2f}s before next action"
                )
                time.sleep(scroll_delay)

                try:
                    # Wait for either new posts or timeout
                    expected_count = last_on_page_post_count
                    WebDriverWait(driver, 10).until(
                        lambda d, cnt=expected_count: len(
                            d.find_elements(POST_CONTAINER_S[0], POST_CONTAINER_S[1])
                        )
                        > cnt
                    )
                    consecutive_no_new_posts = 0
                except TimeoutException:
                    consecutive_no_new_posts += 1
                    logging.debug(
                        f"Scroll attempt {scroll_attempt}: No new posts detected. Consecutive misses: {consecutive_no_new_posts}"
                    )
                except Exception as e:
                    logging.warning(
                        f"Unexpected error during scroll wait on attempt {scroll_attempt} for group {group_url}: {e}"
                    )
                    raise  # Re-raise to maintain original behavior

                # Modified overlay handling with more robust selectors and checks
                overlay_container_selectors = [
                    "//div[@data-testid='dialog']",
                    "//div[contains(@role, 'dialog') and contains(@aria-hidden, 'false')]",
                    "//div[contains(@aria-label, 'Save your login info') and @role='dialog']",
                    "//div[contains(@aria-label, 'Turn on notifications') and @role='dialog']",
                    "//div[@aria-label='View site information' and @role='dialog']",
                    "//div[@role='presentation' and contains(@class, 'overlay')]",
                ]
                for overlay_selector_xpath in overlay_container_selectors:
                    try:
                        dismiss_button_xpaths = [
                            ".//button[text()='Not Now']",
                            ".//button[contains(text(),'Not now')]",
                            ".//button[contains(text(),'Not Now')]",
                            ".//a[@aria-label='Close']",
                            ".//button[@aria-label='Close']",
                            ".//button[contains(@aria-label, 'close')]",
                            ".//div[@role='button'][@aria-label='Close']",
                            ".//button[contains(text(), 'Close')]",
                            ".//button[contains(text(), 'Dismiss')]",
                            ".//button[contains(text(), 'Later')]",
                            ".//div[@role='button'][contains(text(), 'Not Now')]",
                            ".//div[@role='button'][contains(text(), 'Later')]",
                            ".//div[@aria-label='Close' and @role='button']",
                            ".//i[@aria-label='Close dialog']",
                        ]

                        potential_overlays = driver.find_elements(By.XPATH, overlay_selector_xpath)

                        for overlay_candidate in potential_overlays:
                            if overlay_candidate.is_displayed():
                                logging.debug(
                                    f"Visible overlay detected with selector: {overlay_selector_xpath}. Attempting to dismiss."
                                )
                                dismissed_this_one = False
                                for btn_xpath in dismiss_button_xpaths:
                                    try:
                                        dismiss_button = WebDriverWait(overlay_candidate, 1).until(
                                            EC.element_to_be_clickable((By.XPATH, btn_xpath))
                                        )
                                        if (
                                            dismiss_button.is_displayed()
                                            and dismiss_button.is_enabled()
                                        ):
                                            driver.execute_script(
                                                "arguments[0].click();", dismiss_button
                                            )
                                            logging.debug(
                                                f"Clicked dismiss button ('{btn_xpath}') in overlay {overlay_selector_xpath}."
                                            )
                                            WebDriverWait(driver, 5).until(
                                                EC.invisibility_of_element(overlay_candidate)
                                            )
                                            logging.debug(
                                                f"Overlay {overlay_selector_xpath} confirmed dismissed."
                                            )
                                            dismissed_this_one = True
                                            break
                                    except (TimeoutException, NoSuchElementException):
                                        logging.debug(
                                            f"Dismiss button '{btn_xpath}' not found or not clickable in overlay {overlay_selector_xpath}."
                                        )
                                    except StaleElementReferenceException:
                                        logging.info(
                                            f"Overlay or button became stale during dismissal attempt for {overlay_selector_xpath}, likely dismissed."
                                        )
                                        dismissed_this_one = True
                                        break
                                    except Exception as e_dismiss:
                                        logging.error(
                                            f"Error clicking dismiss button '{btn_xpath}' in overlay {overlay_selector_xpath}: {e_dismiss}"
                                        )
                                if dismissed_this_one:
                                    break

                    except Exception as e_overlay_check:
                        logging.debug(
                            f"Error checking/processing overlay selector {overlay_selector_xpath}: {e_overlay_check}"
                        )

                current_post_elements = driver.find_elements(
                    POST_CONTAINER_S[0], POST_CONTAINER_S[1]
                )
                new_posts_count = len(current_post_elements) - last_on_page_post_count

                if new_posts_count > 0:
                    consecutive_no_new_posts = 0
                    logging.info(f"Found {new_posts_count} new posts on scroll {scroll_attempt}")
                else:
                    consecutive_no_new_posts += 1
                    logging.debug(
                        f"No new posts on scroll {scroll_attempt}. Consecutive misses: {consecutive_no_new_posts}"
                    )

                last_on_page_post_count = len(current_post_elements)
                logging.info(
                    f"Scroll {scroll_attempt}: Total posts: {last_on_page_post_count}, Scraped: {extracted_count}/{num_posts}. Active tasks: {len(active_futures)}."
                )

                # Only stop if we've tried enough times and have some posts
                if consecutive_no_new_posts >= MAX_CONSECUTIVE_NO_POSTS and extracted_count > 0:
                    logging.info(
                        f"No new posts for {consecutive_no_new_posts} scrolls but have {extracted_count} posts. Stopping."
                    )
                    break

                for post_element in current_post_elements:
                    if extracted_count >= num_posts:
                        break

                    temp_post_url, temp_post_id, is_candidate = _get_post_identifiers_from_element(
                        post_element, group_url
                    )

                    if not is_candidate:
                        logging.debug(
                            "Element skipped as not a valid post candidate by identifier check."
                        )
                        continue

                    if (temp_post_url and temp_post_url in processed_post_urls) or (
                        temp_post_id and temp_post_id in processed_post_ids
                    ):
                        continue

                    try:
                        see_more_button = WebDriverWait(post_element, 1).until(
                            EC.element_to_be_clickable(SEE_MORE_BUTTON_XPATH_S)
                        )
                        driver.execute_script(
                            "arguments[0].scrollIntoView({block: 'center', inline: 'nearest'});",
                            see_more_button,
                        )
                        time.sleep(0.2)
                        see_more_button = WebDriverWait(post_element, 1).until(
                            EC.element_to_be_clickable(see_more_button)
                        )
                        see_more_button.click()
                        time.sleep(0.5)
                        logging.debug(
                            f"Clicked 'See more' for post {temp_post_id or temp_post_url}"
                        )
                    except (TimeoutException, NoSuchElementException):
                        logging.debug(
                            f"No 'See more' button or not clickable for post {temp_post_id or temp_post_url}"
                        )
                    except Exception as e_sm:
                        logging.warning(
                            f"Error clicking 'See more' for {temp_post_id or temp_post_url}: {e_sm}"
                        )

                    post_html_content = post_element.get_attribute("outerHTML")
                    if not post_html_content:
                        logging.warning(
                            f"Could not get outerHTML for post {temp_post_id or temp_post_url}. Skipping."
                        )
                        continue

                    if temp_post_url:
                        processed_post_urls.add(temp_post_url)
                    if temp_post_id:
                        processed_post_ids.add(temp_post_id)

                    future = executor.submit(
                        _extract_data_from_post_html,
                        post_html_content,
                        temp_post_url,
                        temp_post_id,
                        group_url,
                        fields_to_scrape,
                    )
                    active_futures.append(future)

                completed_futures_in_batch = [f for f in active_futures if f.done()]
                for future in completed_futures_in_batch:
                    active_futures.remove(future)
                    if extracted_count >= num_posts:
                        continue

                    try:
                        result = future.result(timeout=1)
                        if result:
                            yield result
                            extracted_count += 1
                            logging.debug(
                                f"Yielded post {extracted_count}/{num_posts} (ID: {result.get('facebook_post_id')}) by worker."
                            )
                    except concurrent.futures.TimeoutError:
                        logging.warning(
                            "Timeout getting result from a future. Will retry or discard later."
                        )
                        active_futures.append(future)
                    except Exception as e_future:
                        logging.error(
                            f"Error processing a post in worker thread: {e_future}", exc_info=True
                        )

                if extracted_count >= num_posts:
                    logging.info(f"Target of {num_posts} posts reached. Finalizing...")
                    break

            logging.info(
                f"Scroll attempts finished or target reached. Waiting for {len(active_futures)} remaining tasks..."
            )
            for future in concurrent.futures.as_completed(active_futures, timeout=30):
                if extracted_count >= num_posts:
                    break
                try:
                    result = future.result()
                    if result:
                        yield result
                        extracted_count += 1
                        logging.debug(
                            f"Yielded post {extracted_count}/{num_posts} (ID: {result.get('facebook_post_id')}) during final collection."
                        )
                except Exception as e_final_future:
                    logging.error(
                        f"Error in final collection from worker: {e_final_future}", exc_info=True
                    )

        logging.info(f"Finished scraping generator. Total posts yielded: {extracted_count}.")
        if extracted_count < num_posts:
            logging.warning(
                f"Generator finished, but only yielded {extracted_count} posts, less than requested {num_posts}."
            )

    except TimeoutException as e:
        logging.error(
            f"Main thread timed out waiting for elements while scraping group {group_url}: {e}"
        )
    except NoSuchElementException as e:
        logging.error(
            f"Main thread could not find expected elements while scraping group {group_url}. Selectors may be outdated: {e}"
        )
    except WebDriverException as e:
        logging.error(f"A WebDriver error occurred during group scraping for {group_url}: {e}")
    except Exception as e:
        logging.error(
            f"An unexpected error occurred during group scraping for {group_url}: {type(e).__name__}: {e}",
            exc_info=True,
        )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(
        (NoSuchElementException, StaleElementReferenceException, TimeoutException)
    ),
    reraise=True,
)
def is_facebook_session_valid(driver: WebDriver) -> bool:
    """
    Performs a basic check to see if the current Facebook session in the driver is still active.
    """
    try:
        logging.info("Checking Facebook session validity...")
        driver.get("https://www.facebook.com/settings")
        WebDriverWait(driver, 10).until(
            EC.url_contains("settings")
            or EC.presence_of_element_located((By.CSS_SELECTOR, "div[aria-label='Facebook']"))
        )
        logging.debug("Session appears valid.")
        return True
    except TimeoutException as e:
        logging.warning(
            f"Session check timed out or redirected to login. Session may be invalid: {e}"
        )
        return False
    except WebDriverException as e:
        logging.error(f"WebDriver error during session check: {type(e).__name__}: {e}")
        return False
    except Exception as e:
        logging.error(f"An unexpected error occurred during session check: {type(e).__name__}: {e}")
        return False


# ===========================================================================
# Deep comment loader: opens a post permalink, switches to "All comments",
# expands every "View more comments" / "View N replies" button, and returns
# the fully-loaded comment list parsed via the existing BS4 selectors.
# ===========================================================================

# ---------------------------------------------------------------------------
# Multilingual keyword lists. FB localizes all UI text based on the user
# account language, so keyword matching must be language-agnostic.
# Lowercased, accent-stripped substrings — match if ANY appears in the
# button's text/aria-label.
# ---------------------------------------------------------------------------
# "View more comments" / "View N more comments" / "Previous comments" / etc.
_KW_VIEW_MORE_COMMENTS = [
    # English
    "view more comments", "view previous comments", "more comments",
    "previous comments", "view comments",
    # French
    "voir plus de commentaires", "afficher plus de commentaires",
    "afficher les commentaires precedents", "voir les commentaires precedents",
    "plus de commentaires", "commentaires precedents",
    "afficher d'autres commentaires", "voir d'autres commentaires",
    # Spanish
    "ver mas comentarios", "mas comentarios", "ver comentarios anteriores",
    # Arabic
    "عرض المزيد من التعليقات", "عرض تعليقات سابقة", "تعليقات سابقة",
    "عرض المزيد", "المزيد من التعليقات",
    # German
    "weitere kommentare anzeigen", "vorherige kommentare anzeigen",
    "mehr kommentare", "weitere kommentare",
    # Portuguese
    "ver mais comentarios", "comentarios anteriores",
    # Italian
    "visualizza altri commenti", "altri commenti", "commenti precedenti",
]

# "View N replies" / "View more replies" — keywords MUST contain a "view"
# verb. Bare "Reply" / "Répondre" would match the per-comment composer.
_KW_VIEW_REPLIES = [
    # English
    "view replies", "view reply", "view more replies",
    "view previous replies", "view all replies",
    "show replies", "show more replies", "show all replies",
    "all replies", "more replies",
    # French
    "voir les reponses", "afficher les reponses", "voir plus de reponses",
    "afficher plus de reponses", "voir reponse", "afficher reponse",
    "voir toutes les reponses", "afficher toutes les reponses",
    # Spanish
    "ver respuestas", "ver mas respuestas", "ver todas las respuestas",
    "mostrar respuestas",
    # Arabic
    "عرض الردود", "عرض المزيد من الردود", "عرض كل الردود",
    # German
    "antworten anzeigen", "weitere antworten anzeigen", "alle antworten anzeigen",
    # Portuguese
    "ver respostas", "ver mais respostas", "ver todas as respostas",
    # Italian
    "visualizza risposte", "visualizza altre risposte", "mostra risposte",
]

# Keywords that mean "close / cancel / hide" — we must NEVER click these
# even if they happen to also contain a comment-related word.
_KW_CLOSE_HIDE = [
    "close", "cancel", "hide", "dismiss",
    "fermer", "annuler", "masquer",
    "cerrar", "cancelar", "ocultar",
    "إغلاق", "الغاء", "إلغاء", "اخفاء",
    "schliessen", "abbrechen", "ausblenden",
    "fechar", "cancelar", "ocultar",
    "chiudi", "annulla", "nascondi",
]

# "See more" inside a long comment body
_KW_SEE_MORE_TEXT = [
    "see more", "show more",
    "voir plus", "afficher plus",
    "ver mas", "mostrar mas",
    "عرض المزيد", "اظهر المزيد",
    "mehr anzeigen",
    "ver mais", "mostrar mais",
    "altro", "mostra altro",
]

# Sort dropdown current label ("Most relevant", "Newest", "All comments")
_KW_SORT_CURRENT = [
    "most relevant", "newest", "all comments", "most recent",
    "plus pertinents", "les plus recents", "tous les commentaires",
    "mas relevantes", "mas recientes", "todos los comentarios",
    "الأكثر صلة", "الأحدث", "كل التعليقات",
    "relevanteste", "neueste", "alle kommentare",
    "mais relevantes", "mais recentes", "todos os comentarios",
    "piu pertinenti", "piu recenti", "tutti i commenti",
]

# "All comments" menu option after opening the sort dropdown
_KW_SORT_ALL = [
    "all comments",
    "tous les commentaires",
    "todos los comentarios",
    "كل التعليقات",
    "alle kommentare",
    "todos os comentarios",
    "tutti i commenti",
]


def _strip_accents(s: str) -> str:
    import unicodedata
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _norm(s: str) -> str:
    """Lowercase + strip accents + collapse whitespace."""
    if not s:
        return ""
    return " ".join(_strip_accents(s).lower().split())


def _click_buttons_by_text_keywords(
    driver: WebDriver,
    keywords: list[str],
    max_clicks: int,
    label: str,
    exclude_keywords: list[str] | None = None,
    scope_selector: str | None = None,
    regex_patterns: list[str] | None = None,
) -> int:
    """
    JS-based fast clicker. Multilingual, accent-insensitive.
    - Scans `[role=button]` only inside `scope_selector` (if provided),
      else the whole page.
    - Skips anchors and elements within an anchor (would navigate away).
    - ALWAYS excludes Close / Cancel / Hide keywords.
    - Skips elements outside the visible viewport extent (avoids stale
      offscreen refs).
    - Dedup via a per-tab WeakSet.
    `regex_patterns`: list of JS-compatible regex source strings (no
    /flags/) tested case-insensitively against the normalized text.
    A button matches if it matches ANY keyword OR ANY regex pattern.
    Returns total clicks.
    """
    js = r"""
    const kws = arguments[0];
    const excl = arguments[1];
    const maxClicks = arguments[2];
    const scopeSel = arguments[3];
    const rxSrc = arguments[4] || [];
    const rxs = rxSrc.map(s => new RegExp(s, "i"));
    const norm = s => (s || "")
        .normalize("NFKD")
        .replace(/[\u0300-\u036f]/g, "")
        .toLowerCase()
        .replace(/\s+/g, " ")
        .trim();
    if (!window.__fbDeepClicked) window.__fbDeepClicked = new WeakSet();
    const seen = window.__fbDeepClicked;
    let root = document;
    if (scopeSel) {
        const scopeEl = document.querySelector(scopeSel);
        if (!scopeEl) return -1;  // signal: scope vanished
        root = scopeEl;
    }
    const nodes = root.querySelectorAll('[role="button"]');
    let clicks = 0;
    const matched = [];
    for (const el of nodes) {
        if (clicks >= maxClicks) break;
        if (seen.has(el)) continue;
        const rects = el.getClientRects();
        if (rects.length === 0) continue;
        const r = rects[0];
        if (r.width < 4 || r.height < 4) continue;
        if (el.closest('a')) continue;
        const txt = norm((el.innerText || el.textContent || "") + " " + (el.getAttribute("aria-label") || ""));
        if (!txt || txt.length > 200) continue;
        const kwHit = kws.some(k => txt.includes(k));
        const rxHit = rxs.some(r => r.test(txt));
        if (!kwHit && !rxHit) continue;
        if (excl.length && excl.some(k => txt.includes(k))) continue;
        matched.push(el);
        seen.add(el);
        clicks++;
    }
    for (const el of matched) {
        try {
            el.scrollIntoView({block: "center", behavior: "instant"});
            el.click();
        } catch (e) {}
    }
    return clicks;
    """
    norm_kw = [_norm(k) for k in keywords]
    # Always exclude close/hide/cancel — they should never be clicked.
    excl = list(exclude_keywords or [])
    excl.extend(_KW_CLOSE_HIDE)
    norm_excl = [_norm(k) for k in excl]
    rx = list(regex_patterns or [])
    total = 0
    for pass_idx in range(6):
        if total >= max_clicks:
            break
        try:
            n = driver.execute_script(
                js, norm_kw, norm_excl, max_clicks - total, scope_selector, rx
            )
        except Exception as e:
            logging.debug(f"  JS click pass failed: {e}")
            break
        if n == -1:
            logging.warning(f"  · scope '{scope_selector}' vanished — aborting '{label}'")
            return -1
        if not n:
            break
        total += n
        time.sleep(1.4)
    logging.info(f"  · expanded {total} '{label}' button(s)")
    return total


def _resolve_post_scope(driver: WebDriver) -> str | None:
    """
    Decide what CSS selector targets the post container we should operate
    inside. FB renders post permalinks one of two ways:
      (a) Modal dialog over the group feed → div[role='dialog']
      (b) Standalone page → main div[role='article']
    There can be multiple dialogs (cookie banners, notification prompts);
    we pick the LARGEST visible dialog that contains an <article>, falling
    back to the largest dialog overall.
    Returns a stable selector via [data-fb-scope] attribute we set
    ourselves, or None if nothing matches.
    """
    pick_js = r"""
    // Tag the right dialog with data-fb-scope="post" for stable targeting.
    document.querySelectorAll('[data-fb-scope]').forEach(e => e.removeAttribute('data-fb-scope'));
    const dialogs = Array.from(document.querySelectorAll('div[role="dialog"]'));
    function area(el) {
      const r = el.getBoundingClientRect();
      return Math.max(0, r.width) * Math.max(0, r.height);
    }
    let best = null, bestArea = 0;
    // Prefer dialogs that contain an article AND have substantial area.
    for (const d of dialogs) {
      if (!d.querySelector('[role="article"]')) continue;
      const a = area(d);
      if (a > bestArea) { best = d; bestArea = a; }
    }
    // Fallback: largest dialog overall (>200x200) if none had an article.
    if (!best) {
      for (const d of dialogs) {
        const a = area(d);
        if (a > bestArea && a > 200*200) { best = d; bestArea = a; }
      }
    }
    if (best) {
      best.setAttribute('data-fb-scope', 'post');
      return 'dialog';
    }
    const article = document.querySelector('div[role="main"] div[role="article"]');
    if (article) {
      // Walk up to the article's nearest sizeable container.
      let el = article;
      while (el && el.parentElement && area(el.parentElement) < 1.2 * area(el)) {
        el = el.parentElement;
      }
      el.setAttribute('data-fb-scope', 'post');
      return 'standalone';
    }
    return null;
    """
    try:
        kind = driver.execute_script(pick_js)
        if kind == "dialog":
            logging.info("  · post is rendered as MODAL DIALOG")
            return "[data-fb-scope='post']"
        if kind == "standalone":
            logging.info("  · post is rendered as standalone page")
            return "[data-fb-scope='post']"
    except Exception as e:
        logging.debug(f"  scope resolution failed: {e}")
    logging.warning("  · could not resolve post scope; falling back to whole page")
    return None


def _scope_alive(driver: WebDriver, scope_selector: str | None) -> bool:
    """Returns True if the scope element is still in the DOM."""
    if not scope_selector:
        return True
    try:
        return bool(
            driver.execute_script(
                "return !!document.querySelector(arguments[0]);", scope_selector
            )
        )
    except Exception:
        return False


def _scroll_within_scope(driver: WebDriver, scope_selector: str | None, rounds: int = 3) -> None:
    """Scroll the scope's internal scroller (or the page if no scope).
    Repeatedly until scrollHeight stabilizes or `rounds` reached."""
    js = r"""
    const sel = arguments[0];
    let target = null;
    if (sel) {
        const dlg = document.querySelector(sel);
        if (!dlg) return -1;
        // Find the scroller: deepest descendant with overflow-y auto/scroll
        // and scrollHeight > clientHeight.
        const all = dlg.querySelectorAll('*');
        let best = null; let bestHeight = 0;
        for (const el of all) {
            const cs = getComputedStyle(el);
            if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') &&
                el.scrollHeight > el.clientHeight + 50) {
                if (el.scrollHeight > bestHeight) { best = el; bestHeight = el.scrollHeight; }
            }
        }
        target = best || dlg;
    }
    if (target) {
        target.scrollTop = target.scrollHeight;
        return target.scrollHeight;
    } else {
        window.scrollTo(0, document.body.scrollHeight);
        return document.body.scrollHeight;
    }
    """
    last = -1
    stable = 0
    for _ in range(rounds):
        try:
            h = driver.execute_script(js, scope_selector)
        except Exception:
            return
        if h == -1:
            return  # scope vanished
        if h == last:
            stable += 1
            if stable >= 2:
                return
        else:
            stable = 0
        last = h
        time.sleep(1.2)


def _count_comment_containers(driver: WebDriver, scope_selector: str | None = None) -> int:
    """Count comment-shaped elements inside the scope (or the whole page)."""
    js = r"""
    const sel = arguments[0];
    const root = sel ? document.querySelector(sel) : document;
    if (!root) return -1;
    const els = root.querySelectorAll(
        'div[aria-label*="Comment"], div[aria-label*="commentaire"], '
        + 'div[aria-label*="تعليق"], div[aria-label*="comentario"], '
        + 'div[aria-label*="Kommentar"], ul > li div[role="article"]'
    );
    return els.length;
    """
    try:
        n = driver.execute_script(js, scope_selector)
        return max(n, 0)
    except Exception:
        return 0


def _try_switch_to_all_comments(driver: WebDriver, scope_selector: str | None = None) -> bool:
    """Best-effort switch of the comments sort dropdown to 'All comments'.
    Scoped to `scope_selector` if given, so we don't grab feed-level UI."""
    norm_current = [_norm(k) for k in _KW_SORT_CURRENT]
    norm_all = [_norm(k) for k in _KW_SORT_ALL]
    open_js = r"""
    const kws = arguments[0];
    const scopeSel = arguments[1];
    const norm = s => (s || "")
        .normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
        .toLowerCase().replace(/\s+/g, " ").trim();
    const root = scopeSel ? document.querySelector(scopeSel) : document;
    if (!root) return null;
    const buttons = root.querySelectorAll('[role="button"]');
    for (const el of buttons) {
        const rects = el.getClientRects();
        if (rects.length === 0) continue;
        const txt = norm((el.innerText || el.textContent || "") + " " + (el.getAttribute("aria-label") || ""));
        if (!txt || txt.length > 80) continue;
        if (kws.some(k => txt.includes(k))) {
            el.scrollIntoView({block: "center", behavior: "instant"});
            el.click();
            return txt;
        }
    }
    return null;
    """
    pick_js = r"""
    const kws = arguments[0];
    const excludes = arguments[1];
    const norm = s => (s || "")
        .normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
        .toLowerCase().replace(/\s+/g, " ").trim();
    const items = document.querySelectorAll('[role="menuitem"], [role="menuitemcheckbox"], [role="menuitemradio"]');
    for (const el of items) {
        // FB menu items render: <title>\n<description>. We only want
        // to match against the TITLE so that the "Newest" option's
        // description "Show all comments with the newest first" doesn't
        // hijack the "all comments" keyword.
        const raw = (el.innerText || el.textContent || "");
        const firstLine = norm(raw.split(/\r?\n/)[0] || "");
        const ariaLabel = norm(el.getAttribute("aria-label") || "");
        // aria-label on FB is typically just the title (no description),
        // so we use it as a second authoritative source.
        const candidates = [firstLine, ariaLabel].filter(Boolean);
        if (!candidates.length) continue;
        const matchesExclude = candidates.some(c => excludes.some(x => c.includes(x)));
        if (matchesExclude) continue;
        const matches = candidates.some(c => kws.some(k => c.includes(k)));
        if (matches) {
            el.click();
            return firstLine || ariaLabel;
        }
    }
    return null;
    """
    try:
        opened = driver.execute_script(open_js, norm_current, scope_selector)
        if not opened:
            logging.info("  · sort dropdown not found — keeping default sort")
            return False
        time.sleep(1.0)
        # Menu items render at document root (portal-style), so don't scope.
        # Exclude "Newest" / "Most relevant" titles explicitly — their
        # description text often contains "all comments" which would
        # otherwise hijack our keyword match.
        sort_excludes = [_norm(k) for k in [
            "most relevant", "newest", "most recent",
            "plus pertinents", "les plus recents",
            "mas relevantes", "mas recientes",
            "الأكثر صلة", "الأحدث",
            "relevanteste", "neueste",
            "mais relevantes", "mais recentes",
            "piu pertinenti", "piu recenti",
        ]]
        picked = driver.execute_script(pick_js, norm_all, sort_excludes)
        if picked:
            logging.info(f"  ✓ switched comment sort to 'All comments' (matched: '{picked[:40]}')")
            time.sleep(2.0)
            return True
        # Couldn't find option — close the menu by clicking elsewhere
        try:
            driver.execute_script("document.body.click();")
            time.sleep(0.3)
        except Exception:
            pass
    except Exception as e:
        logging.debug(f"  sort switch failed: {e}")
    return False


# (legacy `_scroll_to_load_lazy_comments` and duplicate
# `_count_comment_containers` were removed — superseded by the scope-aware
# `_scroll_within_scope` and `_count_comment_containers` defined above.)


def fetch_all_comments_for_post(
    driver: WebDriver,
    post_url: str,
    max_view_more_clicks: int = 60,
    max_reply_clicks: int = 200,
) -> list[dict[str, Any]]:
    """
    Open `post_url` in a NEW tab, fully expand all comments and replies,
    parse them via the same selectors used by feed scraping, then close
    the tab and return the list.

    Falls back to an empty list on any failure (post body / replies still
    available from the feed-level extraction).
    """
    if not post_url or "/posts/" not in post_url and "/permalink" not in post_url:
        logging.info(f"  skipping deep-comments: not a permalink ({post_url})")
        return []

    original_handles = driver.window_handles
    original_handle = driver.current_window_handle
    try:
        logging.info(f"  → deep-comments: opening {post_url}")
        driver.switch_to.new_window("tab")
        driver.get(post_url)
        # Wait for FB to render either a dialog (modal post) or article.
        try:
            WebDriverWait(driver, 25).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR,
                     "div[role='dialog'], div[role='main'] div[role='article']")
                )
            )
        except TimeoutException:
            logging.warning("  permalink did not render an article in 25s")

        # Generous initial settle so React fully hydrates the comments.
        time.sleep(5)

        # Resolve the post scope (modal dialog vs standalone article).
        # Note: we DO NOT press Escape — that would close the modal and
        # dump us back on the group feed, where we'd start scrolling forever.
        scope_selector = _resolve_post_scope(driver)

        if not _scope_alive(driver, scope_selector):
            logging.warning("  · post scope is not alive — bailing")
            return []

        baseline = _count_comment_containers(driver, scope_selector)
        logging.info(f"  · {baseline} comment container(s) visible after initial load")

        # 1. Switch sort to "All comments" (best-effort, multilingual).
        _try_switch_to_all_comments(driver, scope_selector)
        time.sleep(1.5)

        # 2. Iteratively expand: scroll the dialog's internal scroller,
        # click view-more / view-replies, repeat until the count stops
        # growing. All clicks are scoped to the post container so we
        # never grab the close button or feed UI.
        prev_count = baseline
        stable_rounds = 0
        for round_idx in range(5):
            if not _scope_alive(driver, scope_selector):
                logging.warning(f"  · scope died during round {round_idx + 1}, stopping")
                break

            # First, scroll the post scroller so lazy comment chunks render.
            _scroll_within_scope(driver, scope_selector, rounds=3)

            try:
                clicked_more = _click_buttons_by_text_keywords(
                    driver,
                    _KW_VIEW_MORE_COMMENTS,
                    max_clicks=max_view_more_clicks,
                    label=f"view-more-comments r{round_idx + 1}",
                    exclude_keywords=["repl", "repon", "respu", "antwort", "ردود", "رد"],
                    scope_selector=scope_selector,
                    # FB renders patterns like "View 12 more comments",
                    # "View previous comments", "Voir 5 commentaires de plus".
                    regex_patterns=[
                        r"view (\d+ )?(more |previous |all )?comments?",
                        r"view comments?",
                        r"voir (\d+ )?(plus de |precedents? |tous les )?commentaires?",
                        r"afficher (\d+ )?(plus de |tous les )?commentaires?",
                        r"ver (\d+ )?(mas |todos los |anteriores )?comentarios?",
                        r"(\d+ )?previous comments?",
                    ],
                )
                if clicked_more == -1:
                    break
                clicked_replies = _click_buttons_by_text_keywords(
                    driver,
                    _KW_VIEW_REPLIES,
                    max_clicks=max_reply_clicks,
                    label=f"view-replies r{round_idx + 1}",
                    scope_selector=scope_selector,
                    # FB renders "View 1 reply", "View all 4 replies",
                    # "Voir les 3 reponses", "Ver 2 respuestas", etc.
                    # Crucially, must NOT match the bare "Reply" composer
                    # button — pattern requires "view"/"show"/"voir" prefix
                    # and a number or "all"/"more"/"toutes".
                    regex_patterns=[
                        r"\bview (all |more )?\d+ repl(y|ies)\b",
                        r"\bview (all |more) repl(y|ies)\b",
                        r"\bshow (all |more )?\d+ repl(y|ies)\b",
                        r"\bshow (all |more) repl(y|ies)\b",
                        r"\bvoir (les |toutes les )?\d+ reponses?\b",
                        r"\bafficher (les |toutes les )?\d+ reponses?\b",
                        r"\bver (las |todas las )?\d+ respuestas?\b",
                        r"\bver (mais |todas as )?\d+ respostas?\b",
                    ],
                )
                if clicked_replies == -1:
                    break
            except WebDriverException as e:
                logging.warning(
                    f"  · round {round_idx + 1}: WebDriver error: {type(e).__name__}"
                )
                break

            current = _count_comment_containers(driver, scope_selector)
            logging.info(
                f"  · round {round_idx + 1}: {current} comment containers "
                f"(prev {prev_count}, +more={clicked_more}, +replies={clicked_replies})"
            )
            if current <= prev_count and clicked_more == 0 and clicked_replies == 0:
                stable_rounds += 1
                if stable_rounds >= 2:
                    break
            else:
                stable_rounds = 0
            prev_count = current

        # 3. Click "See more" on truncated long comments (scoped, multilingual).
        try:
            _click_buttons_by_text_keywords(
                driver,
                _KW_SEE_MORE_TEXT,
                max_clicks=200,
                label="see-more-in-comment",
                exclude_keywords=[
                    "comment", "commentaire", "respuesta", "respuestas",
                    "reply", "replies", "reponse", "antwort",
                ],
                scope_selector=scope_selector,
            )
            time.sleep(0.8)
        except WebDriverException:
            pass

        # 4. Parse the fully-loaded page using existing BS4 selectors.
        # We use the FULL page_source rather than the scope's outerHTML
        # because (a) FB's selector ancestry sometimes breaks when the
        # subtree is re-serialized, and (b) while a modal is open, the
        # underlying feed's comments are not actually re-rendered, so
        # there's no leakage. All EXPANSIONS were scoped, which is what
        # protected us from misclicks and feed-scrolling.
        page_html = driver.page_source
        soup = BeautifulSoup(page_html, "html.parser")
        comment_elements = soup.select(COMMENT_CONTAINER_BS)
        logging.info(
            f"  · parsed {len(comment_elements)} comment containers from permalink"
        )

        comments: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for el in comment_elements:
            cd: dict[str, Any] = {
                "commenterProfilePic": None,
                "commenterName": None,
                "commentText": "N/A",
                "commentFacebookId": None,
                "comment_timestamp": None,
            }
            # --- profile pic ---
            pic = el.select_one(COMMENTER_PROFILE_PIC_BS)
            if pic:
                if pic.name == "image" and pic.has_attr("xlink:href"):
                    cd["commenterProfilePic"] = pic["xlink:href"]
                elif pic.name == "img" and pic.has_attr("src"):
                    cd["commenterProfilePic"] = pic["src"]
            # --- name ---
            n = el.select_one(COMMENTER_NAME_BS)
            if n:
                cd["commenterName"] = n.get_text(strip=True)
            # --- text ---
            t = el.select_one(COMMENT_TEXT_PRIMARY_BS)
            if t:
                cd["commentText"] = t.get_text(strip=True)
            else:
                cont = el.select_one(COMMENT_TEXT_CONTAINER_FALLBACK_BS)
                if cont:
                    actual = cont.select_one(COMMENT_ACTUAL_TEXT_FALLBACK_BS)
                    cd["commentText"] = (
                        actual.get_text(strip=True) if actual
                        else cont.get_text(strip=True, separator=" ")
                    )
            # --- comment id ---
            cid_link = el.select_one(COMMENT_ID_LINK_BS)
            if cid_link and cid_link.has_attr("href"):
                qs = parse_qs(urlparse(cid_link["href"]).query)
                if "comment_id" in qs:
                    cd["commentFacebookId"] = qs["comment_id"][0]
            if not cd["commentFacebookId"] and el.has_attr("data-commentid"):
                cd["commentFacebookId"] = el["data-commentid"]
            # --- timestamp ---
            ts_abbr = el.select_one(COMMENT_TIMESTAMP_ABBR_BS)
            if ts_abbr and ts_abbr.get("title"):
                parsed = parse_fb_timestamp(ts_abbr["title"])
                if parsed:
                    cd["comment_timestamp"] = parsed.isoformat()
            else:
                ts_link = el.select_one(COMMENT_TIMESTAMP_LINK_BS)
                if ts_link:
                    raw = ts_link.get("aria-label") or ts_link.get_text(strip=True)
                    parsed = parse_fb_timestamp(raw) if raw else None
                    if parsed:
                        cd["comment_timestamp"] = parsed.isoformat()

            # Dedup: same id, OR same (name, text) combo
            key = cd["commentFacebookId"] or f"{cd['commenterName']}::{cd['commentText'][:200]}"
            if key in seen_keys:
                continue
            if not cd["commenterName"] and (
                not cd["commentText"] or cd["commentText"] == "N/A"
            ):
                continue
            seen_keys.add(key)
            comments.append(cd)

        logging.info(f"  ✓ deep-comments yielded {len(comments)} unique comments")
        return comments

    except Exception as e:
        logging.error(
            f"  deep-comments failed for {post_url}: {type(e).__name__}: {e}"
        )
        return []
    finally:
        # Always close the deep-fetch tab and return to the feed tab
        try:
            if driver.current_window_handle != original_handle:
                driver.close()
            driver.switch_to.window(original_handle)
        except Exception:
            try:
                driver.switch_to.window(original_handles[0])
            except Exception:
                pass
