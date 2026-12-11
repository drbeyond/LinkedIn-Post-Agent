"""LinkedIn Post Agent
Streamlit + Groq + LinkedIn REST API.

End users only connect LinkedIn, type a topic, edit the draft and publish.
All keys live in st.secrets (or environment variables) and are never shown in the UI.
"""

import hashlib
import hmac
import os
import re
import secrets as pysecrets
import time
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
APP_TITLE = "LinkedIn Post Agent"
GROQ_MODEL = "openai/gpt-oss-120b"

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202606"
OAUTH_SCOPES = "openid profile w_member_social"

LINKEDIN_HARD_LIMIT = 3000
CHUNK_MAX_CHARS = 2950
STATE_MAX_AGE_SECONDS = 15 * 60

SYSTEM_PROMPT = """You are an expert LinkedIn SEO strategist and inbound lead-generation copywriter.
Write ONE LinkedIn post about the topic the user gives you.

Rules:
1. Open with a strong 2-line hook that is keyword-rich (use the words people actually search for on LinkedIn) and makes the reader stop scrolling.
2. Follow with scannable, practical insights: short paragraphs (1-2 sentences), blank lines between them, and simple bullet points (use "- ") where a list helps. Be concrete: steps, numbers, examples, mistakes to avoid.
3. Keep a confident, human, conversational tone. No fluff, no corporate jargon, no emojis overload (at most 2-3 where natural).
4. End with a low-friction call to action that invites a comment or a DM (for example, asking a simple question or offering a checklist for those who comment a keyword).
5. Finish with 3-5 relevant hashtags on the last line.
6. You may use **bold** for key phrases sparingly. Do not use code blocks, tables or horizontal rules.
7. Output ONLY the post text. No preface, no explanation, no surrounding quotes."""


# --------------------------------------------------------------------------
# Secrets / configuration
# --------------------------------------------------------------------------
def _ascii_only(value: str) -> str:
    """Drop any non-ASCII characters (e.g. smart quotes, zero-width spaces) and trim."""
    return "".join(ch for ch in str(value) if ord(ch) < 128).strip()


def get_secret(name: str) -> str:
    """Read a secret from st.secrets, falling back to os.environ. Always ASCII-clean."""
    value = None
    try:
        if name in st.secrets:
            value = st.secrets[name]
    except Exception:
        value = None
    if value is None:
        value = os.environ.get(name)
    return _ascii_only(value) if value else ""


# --------------------------------------------------------------------------
# LinkedIn native text formatting
# --------------------------------------------------------------------------
BOLD_UPPER, BOLD_LOWER, BOLD_DIGIT = 0x1D5D4, 0x1D5EE, 0x1D7EC
ITALIC_UPPER, ITALIC_LOWER = 0x1D608, 0x1D622
BOLDITALIC_UPPER, BOLDITALIC_LOWER = 0x1D63C, 0x1D656


def _to_style(text: str, upper: int, lower: int, digit: int | None = None) -> str:
    out = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(chr(upper + ord(ch) - ord("A")))
        elif "a" <= ch <= "z":
            out.append(chr(lower + ord(ch) - ord("a")))
        elif digit is not None and "0" <= ch <= "9":
            out.append(chr(digit + ord(ch) - ord("0")))
        else:
            out.append(ch)
    return "".join(out)


def _bold(text: str) -> str:
    return _to_style(text, BOLD_UPPER, BOLD_LOWER, BOLD_DIGIT)


def _italic(text: str) -> str:
    return _to_style(text, ITALIC_UPPER, ITALIC_LOWER)


def _bold_italic(text: str) -> str:
    return _to_style(text, BOLDITALIC_UPPER, BOLDITALIC_LOWER)


_URL_RE = re.compile(r"https?://[^\s)>\]]+")


def format_for_linkedin(text: str) -> str:
    """Convert Markdown-ish text into plain text with Unicode styling LinkedIn can display."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Protect URLs so '//' inside 'https://' is never treated as highlight markup.
    urls: list[str] = []

    def _protect(match: re.Match) -> str:
        urls.append(match.group(0))
        return chr(0xE000 + len(urls) - 1)  # private-use placeholder (non-ASCII, never styled)

    text = _URL_RE.sub(_protect, text)

    # Code fences / inline code / horizontal rules
    text = re.sub(r"^\s*```[^\n]*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"`([^`\n]*)`", r"\1", text)
    text = re.sub(r"^\s*([-*_])(?:\s*\1){2,}\s*$", "", text, flags=re.MULTILINE)

    # Bullets: '-', '*' or '+' followed by a space -> '• '
    text = re.sub(r"^([ \t]*)[-*+][ \t]+", r"\1• ", text, flags=re.MULTILINE)

    # Headings -> bold
    text = re.sub(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", lambda m: _bold(m.group(1)), text, flags=re.MULTILINE)

    # Bold italic: ***text*** or ___text___
    text = re.sub(r"(\*\*\*|___)(?=\S)(.+?)(?<=\S)\1", lambda m: _bold_italic(m.group(2)), text)
    # Bold: **text** or __text__
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", lambda m: _bold(m.group(1)), text)
    text = re.sub(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", lambda m: _bold(m.group(1)), text)
    # Highlight: //text// -> bold
    text = re.sub(r"//(?=\S)(.+?)(?<=\S)//", lambda m: _bold(m.group(1)), text)
    # Italic: *text* or _text_
    text = re.sub(r"(?<![*\w])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![*\w])", lambda m: _italic(m.group(1)), text)
    text = re.sub(r"(?<![\w_])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_])", lambda m: _italic(m.group(1)), text)

    # Restore URLs
    text = re.sub(r"[\ue000-\uf8ff]", lambda m: urls[ord(m.group(0)) - 0xE000] if ord(m.group(0)) - 0xE000 < len(urls) else m.group(0), text)

    # Tidy whitespace
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# Length handling & chunking
# --------------------------------------------------------------------------
def linkedin_length(text: str) -> int:
    """Length as LinkedIn is safest to assume it counts: UTF-16 code units.

    Unicode math-styled letters sit outside the BMP, so each counts as 2 units.
    """
    return len(text.encode("utf-16-le")) // 2


def _hard_split(piece: str, budget: int) -> list[str]:
    """Last-resort split of an oversize sentence by words, then by characters."""
    parts: list[str] = []
    current = ""
    for word in piece.split(" "):
        candidate = word if not current else current + " " + word
        if linkedin_length(candidate) <= budget:
            current = candidate
            continue
        if current:
            parts.append(current)
            current = ""
        while linkedin_length(word) > budget:
            cut = len(word)
            while cut > 1 and linkedin_length(word[:cut]) > budget:
                cut -= 1
            parts.append(word[:cut])
            word = word[cut:]
        current = word
    if current:
        parts.append(current)
    return parts


def split_into_linkedin_chunks(text: str, max_chars: int = CHUNK_MAX_CHARS) -> list[str]:
    """Split text under LinkedIn's limit along paragraph/sentence boundaries.

    Posts that already fit are returned untouched. Longer ones are packed into chunks and
    each chunk gets a '(i/N)' marker.
    """
    text = text.strip()
    if not text:
        return []
    if linkedin_length(text) <= LINKEDIN_HARD_LIMIT:
        return [text]

    budget = max_chars - 12  # room for "\n\n(10/10)"

    # Break into (separator, piece) units: paragraphs first, then sentences, then words.
    units: list[tuple[str, str]] = []
    for p_index, paragraph in enumerate(re.split(r"\n\s*\n", text)):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        lead_sep = "\n\n" if p_index > 0 else ""
        if linkedin_length(paragraph) <= budget:
            units.append((lead_sep, paragraph))
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        first = True
        for sentence in sentences:
            pieces = [sentence] if linkedin_length(sentence) <= budget else _hard_split(sentence, budget)
            for piece in pieces:
                units.append((lead_sep if first else " ", piece))
                first = False

    chunks: list[str] = []
    current = ""
    for sep, piece in units:
        candidate = piece if not current else current + sep + piece
        if linkedin_length(candidate) <= budget:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)

    total = len(chunks)
    if total == 1:
        return chunks
    return [f"{chunk}\n\n({i}/{total})" for i, chunk in enumerate(chunks, start=1)]


# LinkedIn's Posts API treats these characters as markup in `commentary`; escape them
# so text like "(1/3)" is not silently truncated. '#' is left alone so hashtags work.
_RESERVED_RE = re.compile(r"([\\|{}@\[\]()<>*_~])")


def escape_commentary(text: str) -> str:
    return _RESERVED_RE.sub(r"\\\1", text)


# --------------------------------------------------------------------------
# OAuth helpers
# --------------------------------------------------------------------------
def make_state(client_secret: str) -> str:
    ts = str(int(time.time()))
    nonce = pysecrets.token_hex(8)
    payload = f"{ts}.{nonce}"
    sig = hmac.new(client_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{sig}"


def verify_state(state: str, client_secret: str) -> bool:
    try:
        ts, nonce, sig = state.split(".")
        payload = f"{ts}.{nonce}"
        expected = hmac.new(client_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(sig, expected):
            return False
        return 0 <= time.time() - int(ts) <= STATE_MAX_AGE_SECONDS
    except Exception:
        return False


def build_auth_url(client_id: str, redirect_uri: str, client_secret: str) -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": make_state(client_secret),
        "scope": OAUTH_SCOPES,
    }
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params)}"


def _http_error(prefix: str, resp: requests.Response) -> str:
    return f"{prefix}\n\nHTTP {resp.status_code}\n\n{resp.text}"


def exchange_code_for_profile(code: str, client_id: str, client_secret: str, redirect_uri: str) -> dict:
    token_resp = requests.post(
        LINKEDIN_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    if token_resp.status_code != 200:
        raise RuntimeError(_http_error("Token exchange failed.", token_resp))
    token_data = token_resp.json()
    access_token = _ascii_only(token_data.get("access_token", ""))
    if not access_token:
        raise RuntimeError(f"Token exchange returned no access token: {token_resp.text}")

    info_resp = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=30,
    )
    if info_resp.status_code != 200:
        raise RuntimeError(_http_error("Fetching LinkedIn profile failed.", info_resp))
    info = info_resp.json()
    sub = info.get("sub")
    if not sub:
        raise RuntimeError(f"LinkedIn userinfo had no 'sub': {info_resp.text}")
    name = info.get("name") or " ".join(filter(None, [info.get("given_name"), info.get("family_name")])) or "LinkedIn user"
    return {
        "token": access_token,
        "author_urn": f"urn:li:person:{sub}",
        "name": name,
        "expires_at": time.time() + int(token_data.get("expires_in", 0) or 0),
    }


def handle_oauth_callback(client_id: str, client_secret: str, redirect_uri: str) -> None:
    """Detect ?code=... after LinkedIn redirects back, connect, clear params and rerun."""
    params = st.query_params
    if "error" in params:
        desc = params.get("error_description", params.get("error", "Unknown error"))
        st.session_state["flash_error"] = f"LinkedIn sign-in was cancelled or failed: {desc}"
        st.query_params.clear()
        st.rerun()

    code = params.get("code")
    if not code:
        return
    state = params.get("state", "")
    st.query_params.clear()

    if not verify_state(state, client_secret):
        st.session_state["flash_error"] = "Sign-in session expired or was invalid. Please click Connect again."
        st.rerun()

    try:
        profile = exchange_code_for_profile(code, client_id, client_secret, redirect_uri)
    except Exception as exc:  # noqa: BLE001 - surface everything for easy debugging
        st.session_state["flash_error"] = str(exc)
        st.rerun()

    st.session_state["li_token"] = profile["token"]
    st.session_state["li_author"] = profile["author_urn"]
    st.session_state["li_name"] = profile["name"]
    st.session_state["li_expires_at"] = profile["expires_at"]
    st.rerun()


# --------------------------------------------------------------------------
# Groq generation
# --------------------------------------------------------------------------
def generate_post(topic: str, api_key: str) -> str:
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Topic: {topic}"},
        ],
        temperature=0.7,
        max_completion_tokens=4096,
    )
    return (completion.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------
# LinkedIn publishing
# --------------------------------------------------------------------------
def publish_to_linkedin(token: str, author_urn: str, text: str) -> tuple[bool, int, str, str]:
    """Publish one post. Returns (ok, status_code, response_body, post_id)."""
    headers = {
        "Authorization": f"Bearer {_ascii_only(token)}",
        "LinkedIn-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    payload = {
        "author": author_urn,
        "commentary": escape_commentary(text),
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    resp = requests.post(LINKEDIN_POSTS_URL, headers=headers, json=payload, timeout=45)
    post_id = resp.headers.get("x-restli-id", "")
    return resp.status_code in (200, 201), resp.status_code, resp.text, post_id


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def render_connection_bar(client_id: str, client_secret: str, redirect_uri: str) -> None:
    if st.session_state.get("li_token"):
        col_a, col_b = st.columns([4, 1])
        col_a.success(f"Connected to LinkedIn as {st.session_state.get('li_name', 'LinkedIn user')}")
        if col_b.button("Disconnect", use_container_width=True):
            for key in ("li_token", "li_author", "li_name", "li_expires_at"):
                st.session_state.pop(key, None)
            st.rerun()
        return

    auth_url = build_auth_url(client_id, redirect_uri, client_secret)
    # Plain anchor with target=_self so the OAuth round-trip stays in this tab.
    st.markdown(
        f"""
        <a href="{auth_url}" target="_self" style="
            display:block;width:100%;box-sizing:border-box;text-align:center;
            padding:0.75rem 1rem;border-radius:0.5rem;background:#0A66C2;color:#ffffff;
            font-weight:600;text-decoration:none;">
            Connect LinkedIn (sign in with Google)
        </a>
        """,
        unsafe_allow_html=True,
    )
    st.caption('On LinkedIn\'s login screen, choose "Sign in with Google" to use your Google account.')


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="💼", layout="centered")
    st.title(APP_TITLE)

    groq_key = get_secret("GROQ_API_KEY")
    client_id = get_secret("LINKEDIN_CLIENT_ID")
    client_secret = get_secret("LINKEDIN_CLIENT_SECRET")
    redirect_uri = get_secret("LINKEDIN_REDIRECT_URI")

    missing = [
        name
        for name, val in [
            ("GROQ_API_KEY", groq_key),
            ("LINKEDIN_CLIENT_ID", client_id),
            ("LINKEDIN_CLIENT_SECRET", client_secret),
            ("LINKEDIN_REDIRECT_URI", redirect_uri),
        ]
        if not val
    ]
    if missing:
        st.error("This app is not configured yet. Please contact the app owner.")
        st.caption("Missing configuration: " + ", ".join(missing))
        st.stop()

    handle_oauth_callback(client_id, client_secret, redirect_uri)

    flash = st.session_state.pop("flash_error", None)
    if flash:
        st.error(flash)

    render_connection_bar(client_id, client_secret, redirect_uri)

    expires_at = st.session_state.get("li_expires_at") or 0
    if st.session_state.get("li_token") and expires_at and time.time() > expires_at:
        st.warning("Your LinkedIn connection has expired. Please disconnect and connect again.")

    st.divider()

    # ---- Topic input & generation ----
    topic = st.text_input("Enter your topic", placeholder="e.g. How freelancers can land clients on LinkedIn")
    if st.button("Generate LinkedIn post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Writing your post..."):
                try:
                    raw = generate_post(topic.strip(), groq_key)
                    st.session_state["draft_text"] = format_for_linkedin(raw)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Post generation failed: {exc}")

    # ---- Draft editor & publishing ----
    if "draft_text" in st.session_state:
        draft = st.text_area("Your draft (you can edit it)", key="draft_text", height=380)

        final_text = format_for_linkedin(draft)
        length = linkedin_length(final_text)
        chunks = split_into_linkedin_chunks(final_text, CHUNK_MAX_CHARS)

        st.caption(f"{length:,} characters (LinkedIn counting) • limit per post: {LINKEDIN_HARD_LIMIT:,}")
        if len(chunks) > 1:
            st.info(f"This is longer than one post allows, so it will be published as {len(chunks)} connected posts: (1/{len(chunks)}), (2/{len(chunks)})...")

        connected = bool(st.session_state.get("li_token"))
        if not connected:
            st.caption("Connect LinkedIn above to enable publishing.")

        if st.button("Publish to LinkedIn", type="primary", use_container_width=True, disabled=not (connected and chunks)):
            token = st.session_state["li_token"]
            author = st.session_state["li_author"]
            progress = st.progress(0.0)
            all_ok = True
            for index, chunk in enumerate(chunks, start=1):
                try:
                    ok, status, body, post_id = publish_to_linkedin(token, author, chunk)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Part {index}/{len(chunks)} failed before reaching LinkedIn: {exc}")
                    all_ok = False
                    break
                if not ok:
                    st.error(f"Part {index}/{len(chunks)} failed.\n\nHTTP {status}\n\n{body}")
                    if status == 401:
                        st.warning("Your LinkedIn session is no longer valid. Disconnect and connect again.")
                    all_ok = False
                    break
                progress.progress(index / len(chunks))
                st.write(f"Published part {index}/{len(chunks)} (HTTP {status})" + (f" - {post_id}" if post_id else ""))
                if index < len(chunks):
                    time.sleep(2)
            if all_ok:
                st.success("Done! Your post is live on LinkedIn.")
                st.balloons()


if __name__ == "__main__":
    main()
