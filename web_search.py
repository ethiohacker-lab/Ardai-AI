"""Self-contained multi-source web search, clean HTML extraction, and consensus scoring."""

from __future__ import annotations

import concurrent.futures
import html
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, asdict
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple

from memory import tokenize

try:
    import httpx  # type: ignore
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

try:
    from bs4 import BeautifulSoup  # type: ignore
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
API_USER_AGENT = "WebGroundedRLAgent/1.0 (https://github.com/local/rl-web-agent)"

# Curated domain trust priors in [0.0, 1.0]
DOMAIN_TRUST: Dict[str, float] = {
    "en.wikipedia.org": 0.90,
    "wikipedia.org": 0.88,
    "docs.python.org": 0.96,
    "peps.python.org": 0.94,
    "developer.mozilla.org": 0.95,
    "arxiv.org": 0.93,
    "sqlite.org": 0.95,
    "www.sqlite.org": 0.95,
    "pytorch.org": 0.92,
    "scikit-learn.org": 0.92,
    "numpy.org": 0.92,
    "github.com": 0.86,
    "raw.githubusercontent.com": 0.90,
    "cheat.sh": 0.85,
    "stackoverflow.com": 0.80,
    "stackexchange.com": 0.80,
    "w3.org": 0.92,
    "ietf.org": 0.93,
    "rfc-editor.org": 0.93,
    "nist.gov": 0.95,
    "nasa.gov": 0.95,
    "nih.gov": 0.94,
    "pubmed.ncbi.nlm.nih.gov": 0.94,
    "duckduckgo.com": 0.76,
}


@dataclass
class WebSourceResult:
    title: str
    url: str
    domain: str
    snippet: str
    provider: str
    reliability_score: float
    relevance_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _CleanTextHTMLParser(HTMLParser):
    """Stdlib HTML parser that skips script/style/nav/footer and extracts text & DuckDuckGo links."""

    SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: List[str] = []
        self.text_parts: List[str] = []
        self.ddg_results: List[Tuple[str, str, str]] = []
        self._current_href: Optional[str] = None
        self._in_ddg_link = False
        self._in_ddg_snippet = False
        self._ddg_title: List[str] = []
        self._ddg_snippet: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")

        if tag_l in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag_l == "title":
            self._in_title = True

        if tag_l == "a" and "result__a" in cls:
            self._in_ddg_link = True
            self._current_href = attr_map.get("href", "")
            self._ddg_title = []
        elif "result__snippet" in cls:
            self._in_ddg_snippet = True
            self._ddg_snippet = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag_l == "title":
            self._in_title = False
        if tag_l == "a" and self._in_ddg_link:
            self._in_ddg_link = False
        if self._in_ddg_snippet and tag_l in {"a", "td", "div", "span"}:
            self._in_ddg_snippet = False
            title = " ".join("".join(self._ddg_title).split())
            snippet = " ".join("".join(self._ddg_snippet).split())
            if self._current_href and (title or snippet):
                self.ddg_results.append((title, self._current_href, snippet))
            self._current_href = None
            self._ddg_title = []
            self._ddg_snippet = []
        if tag_l in {"p", "li", "h1", "h2", "h3", "div", "section", "article"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._in_ddg_link:
            self._ddg_title.append(data)
        if self._in_ddg_snippet:
            self._ddg_snippet.append(data)
        text = data.strip()
        if text:
            self.text_parts.append(text + " ")


def _http_get(url: str, timeout: float = 5.0, use_api_ua: bool = False) -> Optional[str]:
    """Perform an HTTP GET with strict timeout and graceful failure handling."""
    headers = {
        "User-Agent": API_USER_AGENT if use_api_ua else USER_AGENT,
        "Accept": "application/json,text/html;q=0.9,*/*;q=0.8" if use_api_ua else "text/html,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        if HAS_HTTPX:
            with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
                resp = client.get(url)
                if resp.status_code >= 400:
                    return None
                return resp.text
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status >= 400:
                return None
            raw = resp.read(1_000_000)
            return raw.decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, Exception):
        return None


def extract_domain(url: str) -> str:
    try:
        parsed = urllib.parse.urlparse(url)
        host = parsed.netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return "unknown"


def score_domain_reliability(url: str, snippet: str) -> float:
    """Compute heuristic reliability score in [0.20, 0.98] from domain trust + text quality."""
    domain = extract_domain(url)
    base = DOMAIN_TRUST.get(domain)
    if base is None:
        if domain.endswith(".edu") or domain.endswith(".gov"):
            base = 0.90
        elif domain.endswith(".org"):
            base = 0.78
        elif url.startswith("https://"):
            base = 0.64
        else:
            base = 0.48

    clean_len = len(snippet.strip())
    length_bonus = 0.05 if clean_len >= 120 else (-0.08 if clean_len < 35 else 0.0)
    return round(max(0.20, min(0.98, base + length_bonus)), 4)


def clean_html_text(raw_html: str, max_chars: int = 2400) -> Tuple[str, str]:
    """Extract (title, clean_body_text) using BeautifulSoup when installed, else stdlib HTMLParser."""
    if HAS_BS4:
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "li", "article"])]
        body = " ".join(p for p in paragraphs if len(p) > 25)
        if not body:
            body = soup.get_text(" ", strip=True)
        body = " ".join(body.split())
        return title[:160], body[:max_chars]

    parser = _CleanTextHTMLParser()
    parser.feed(raw_html)
    title = " ".join("".join(parser.title_parts).split())
    body = " ".join("".join(parser.text_parts).split())
    return title[:160], body[:max_chars]


def _decode_ddg_redirect(href: str) -> str:
    if "uddg=" in href:
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
    if href.startswith("//"):
        return "https:" + href
    return href


def _search_duckduckgo_html(query: str, max_results: int, timeout: float) -> List[WebSourceResult]:
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(query)}"
    raw = _http_get(url, timeout=timeout)
    if not raw or "anomaly-modal" in raw or "challenge" in raw.lower()[:600]:
        return []

    results: List[WebSourceResult] = []
    if HAS_BS4:
        soup = BeautifulSoup(raw, "html.parser")
        for item in soup.select(".result")[:max_results]:
            a = item.select_one("a.result__a")
            snip = item.select_one(".result__snippet")
            if not a:
                continue
            href = _decode_ddg_redirect(str(a.get("href", "")))
            title = a.get_text(" ", strip=True)
            snippet = snip.get_text(" ", strip=True) if snip else ""
            if href.startswith("http") and snippet:
                results.append(
                    WebSourceResult(
                        title=title,
                        url=href,
                        domain=extract_domain(href),
                        snippet=snippet,
                        provider="duckduckgo_html",
                        reliability_score=score_domain_reliability(href, snippet),
                    )
                )
        return results

    parser = _CleanTextHTMLParser()
    parser.feed(raw)
    for title, href, snippet in parser.ddg_results[:max_results]:
        clean_url = _decode_ddg_redirect(href)
        if clean_url.startswith("http") and snippet:
            results.append(
                WebSourceResult(
                    title=title,
                    url=clean_url,
                    domain=extract_domain(clean_url),
                    snippet=snippet,
                    provider="duckduckgo_html",
                    reliability_score=score_domain_reliability(clean_url, snippet),
                )
            )
    return results


def _search_duckduckgo_instant(query: str, max_results: int, timeout: float) -> List[WebSourceResult]:
    def _fetch(q_str: str) -> Dict[str, Any]:
        url = (
            "https://api.duckduckgo.com/?"
            + urllib.parse.urlencode({"q": q_str, "format": "json", "no_html": "1", "skip_disambig": "1"})
        )
        raw = _http_get(url, timeout=timeout, use_api_ua=True)
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    data = _fetch(query)
    if not data.get("AbstractText") and not data.get("RelatedTopics"):
        kw_query = " ".join(tokenize(query)[:3])
        if kw_query and kw_query != query.lower():
            data = _fetch(kw_query)

    results: List[WebSourceResult] = []
    abstract = str(data.get("AbstractText") or "").strip()
    abstract_url = str(data.get("AbstractURL") or "").strip()
    heading = str(data.get("Heading") or query).strip()
    if abstract and abstract_url:
        results.append(
            WebSourceResult(
                title=heading,
                url=abstract_url,
                domain=extract_domain(abstract_url),
                snippet=abstract,
                provider="duckduckgo_instant",
                reliability_score=score_domain_reliability(abstract_url, abstract),
            )
        )

    for topic in data.get("RelatedTopics", []):
        if len(results) >= max_results:
            break
        if isinstance(topic, dict) and "Text" in topic and "FirstURL" in topic:
            text = str(topic["Text"]).strip()
            turl = str(topic["FirstURL"]).strip()
            if text and turl.startswith("http"):
                results.append(
                    WebSourceResult(
                        title=text.split(" - ")[0][:100],
                        url=turl,
                        domain=extract_domain(turl),
                        snippet=text,
                        provider="duckduckgo_related",
                        reliability_score=score_domain_reliability(turl, text),
                    )
                )
    return results[:max_results]


def _search_wikipedia(query: str, max_results: int, timeout: float) -> List[WebSourceResult]:
    cleaned = re.sub(
        r"^(what is|who is|explain|how does|how do|define|tell me about|why is|compare)\s+",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    ).strip(" ?.")
    search_q = cleaned or query

    def _wiki_search(sr: str) -> List[Dict[str, Any]]:
        search_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": sr,
                    "srlimit": str(max_results),
                    "format": "json",
                }
            )
        )
        raw = _http_get(search_url, timeout=timeout, use_api_ua=True)
        if not raw:
            return []
        try:
            return json.loads(raw).get("query", {}).get("search", [])
        except json.JSONDecodeError:
            return []

    hits = _wiki_search(search_q)
    if not hits:
        kw_tokens = tokenize(search_q)
        if kw_tokens:
            hits = _wiki_search(" ".join(kw_tokens[:3]))
    if not hits:
        return []

    aspect_cues = ("command", "commands", "example", "examples", "flag", "flags", "option", "options", "syntax", "usage", "feature", "features")
    wants_deep_extract = any(c in query.lower() for c in aspect_cues)

    titles = [str(h["title"]) for h in hits[:max_results] if "title" in h]
    extract_params: Dict[str, str] = {
        "action": "query",
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": "1",
        "titles": "|".join(titles),
        "format": "json",
    }
    if wants_deep_extract:
        extract_params["exchars"] = "3200"
    else:
        extract_params["exintro"] = "1"
        extract_params["exsentences"] = "5"

    extract_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(extract_params)
    ext_raw = _http_get(extract_url, timeout=timeout, use_api_ua=True)
    pages_by_title: Dict[str, Dict[str, Any]] = {}
    if ext_raw:
        try:
            pages = json.loads(ext_raw).get("query", {}).get("pages", {})
            for page in pages.values():
                if isinstance(page, dict) and "title" in page:
                    pages_by_title[str(page["title"])] = page
        except json.JSONDecodeError:
            pass

    q_toks = set(tokenize(query))
    results: List[WebSourceResult] = []
    for hit in hits[:max_results]:
        title = str(hit.get("title", "")).strip()
        if not title:
            continue
        page = pages_by_title.get(title, {})
        extract = str(page.get("extract") or "").strip()
        if extract and wants_deep_extract:
            # Select paragraphs from the full Wikipedia article most relevant to the aspect query
            paras = [p.strip() for p in extract.split("\n") if len(p.strip()) > 45 and not p.strip().startswith("==")]
            if paras:
                paras.sort(
                    key=lambda p: len(q_toks & set(tokenize(p))) / max(1, len(q_toks)),
                    reverse=True,
                )
                extract = " ".join(paras[:3])
        if not extract:
            extract = html.unescape(re.sub(r"<[^>]+>", "", str(hit.get("snippet", "")))).strip()
        page_url = str(
            page.get("fullurl")
            or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        )
        if extract:
            results.append(
                WebSourceResult(
                    title=f"{title} — Wikipedia",
                    url=page_url,
                    domain="en.wikipedia.org",
                    snippet=extract[:1100],
                    provider="wikipedia_api",
                    reliability_score=score_domain_reliability(page_url, extract),
                )
            )
    return results


def _search_stackexchange(query: str, max_results: int, timeout: float) -> List[WebSourceResult]:
    url = (
        "https://api.stackexchange.com/2.3/search/advanced?"
        + urllib.parse.urlencode(
            {
                "order": "desc",
                "sort": "relevance",
                "q": query,
                "site": "stackoverflow",
                "accepted": "True",
                "pagesize": str(max_results),
                "filter": "withbody",
            }
        )
    )
    raw = _http_get(url, timeout=timeout, use_api_ua=True)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []

    items = data.get("items", [])[:max_results]
    ans_ids = [str(it["accepted_answer_id"]) for it in items if it.get("accepted_answer_id")]
    answers_by_id: Dict[int, str] = {}
    if ans_ids:
        ans_url = (
            f"https://api.stackexchange.com/2.3/answers/{';'.join(ans_ids)}?"
            + urllib.parse.urlencode({"order": "desc", "sort": "votes", "site": "stackoverflow", "filter": "withbody"})
        )
        ans_raw = _http_get(ans_url, timeout=timeout, use_api_ua=True)
        if ans_raw:
            try:
                for a_item in json.loads(ans_raw).get("items", []):
                    aid = int(a_item.get("answer_id", 0))
                    abody = html.unescape(re.sub(r"<[^>]+>", " ", str(a_item.get("body") or "")))
                    answers_by_id[aid] = " ".join(abody.split())[:700]
            except (json.JSONDecodeError, ValueError):
                pass

    results: List[WebSourceResult] = []
    for item in items:
        link = str(item.get("link") or "").strip()
        title = html.unescape(str(item.get("title") or "")).strip()
        acc_id = item.get("accepted_answer_id")
        body = answers_by_id.get(int(acc_id), "") if acc_id else ""
        if not body:
            body = html.unescape(re.sub(r"<[^>]+>", " ", str(item.get("body") or "")))
            body = " ".join(body.split())[:550]
        if link and title and body:
            results.append(
                WebSourceResult(
                    title=title,
                    url=link,
                    domain="stackoverflow.com",
                    snippet=body,
                    provider="stackexchange_api",
                    reliability_score=score_domain_reliability(link, body),
                )
            )
    return results


def _search_arxiv(query: str, max_results: int, timeout: float) -> List[WebSourceResult]:
    terms = tokenize(query)[:4]
    if not terms:
        return []
    arxiv_q = " AND ".join(f"all:{t}" for t in terms)
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode(
            {"search_query": arxiv_q, "start": "0", "max_results": str(max_results)}
        )
    )
    raw = _http_get(url, timeout=timeout, use_api_ua=True)
    if not raw or "<entry>" not in raw:
        return []

    entries = re.findall(r"<entry>(.*?)</entry>", raw, flags=re.DOTALL)
    results: List[WebSourceResult] = []
    for entry in entries[:max_results]:
        title_m = re.search(r"<title>(.*?)</title>", entry, flags=re.DOTALL)
        id_m = re.search(r"<id>(.*?)</id>", entry, flags=re.DOTALL)
        sum_m = re.search(r"<summary>(.*?)</summary>", entry, flags=re.DOTALL)
        if not (title_m and id_m and sum_m):
            continue
        title = " ".join(html.unescape(title_m.group(1)).split())
        link = id_m.group(1).strip()
        summary = " ".join(html.unescape(sum_m.group(1)).split())[:650]
        results.append(
            WebSourceResult(
                title=f"{title} (arXiv)",
                url=link,
                domain="arxiv.org",
                snippet=summary,
                provider="arxiv_api",
                reliability_score=score_domain_reliability(link, summary),
            )
        )
    return results


def _parse_tldr_markdown(md_text: str, max_items: int = 7) -> str:
    """Parse tldr-pages markdown into concise 'Description: `command`' lines."""
    lines = md_text.splitlines()
    summary_parts: List[str] = []
    current_desc = ""
    for raw in lines:
        line = raw.strip()
        if line.startswith("> "):
            note = line[2:].strip()
            if not note.lower().startswith(("more information", "see also")):
                summary_parts.append(note)
        elif line.startswith("- "):
            current_desc = line[2:].rstrip(":").strip()
        elif line.startswith("`") and line.endswith("`") and current_desc:
            cmd = line.strip("`").replace("{{", "<").replace("}}", ">")
            summary_parts.append(f"• {current_desc}: {cmd}")
            current_desc = ""
            if len(summary_parts) >= max_items + 2:
                break
    return "\n".join(summary_parts)


def _parse_cheat_sh(text: str, max_items: int = 7) -> str:
    """Parse cheat.sh plain text into concise 'Description: command' lines."""
    blocks: List[str] = []
    comments: List[str] = []
    cmds: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if comments and cmds:
                desc = " ".join(c.lstrip("# ").strip() for c in comments).rstrip(":")
                blocks.append(f"• {desc}: {cmds[0]}")
                if len(blocks) >= max_items:
                    break
            comments, cmds = [], []
        elif line.startswith("#"):
            if not line.startswith("#["):
                comments.append(line)
        else:
            cmds.append(line)
    if comments and cmds and len(blocks) < max_items:
        desc = " ".join(c.lstrip("# ").strip() for c in comments).rstrip(":")
        blocks.append(f"• {desc}: {cmds[0]}")
    return "\n".join(blocks)


def _search_cli_docs(query: str, timeout: float) -> List[WebSourceResult]:
    """Fetch official/community CLI usage and command references from tldr-pages and cheat.sh."""
    meta_skip = {
        "command", "commands", "example", "examples", "flag", "flags",
        "option", "options", "syntax", "usage", "cli", "tool", "tools",
        "show", "list", "common", "basic", "useful", "cheat", "sheet",
    }
    candidates = [t for t in tokenize(query) if t not in meta_skip and re.match(r"^[a-z0-9][a-z0-9._-]{1,24}$", t)]
    if not candidates:
        return []

    results: List[WebSourceResult] = []
    for tool in candidates[:2]:
        # 1. Try tldr-pages (common, then linux)
        found_tldr = False
        for platform in ("common", "linux"):
            url = f"https://raw.githubusercontent.com/tldr-pages/tldr/main/pages/{platform}/{urllib.parse.quote(tool)}.md"
            raw = _http_get(url, timeout=timeout, use_api_ua=True)
            if raw and raw.startswith("#"):
                formatted = _parse_tldr_markdown(raw, max_items=7)
                if formatted:
                    results.append(
                        WebSourceResult(
                            title=f"{tool} — TLDR CLI Reference",
                            url=f"https://github.com/tldr-pages/tldr/blob/main/pages/{platform}/{tool}.md",
                            domain="github.com",
                            snippet=formatted,
                            provider="tldr_pages",
                            reliability_score=0.92,
                        )
                    )
                    found_tldr = True
                    break

        # 2. Also try cheat.sh for complementary command examples
        cheat_url = f"https://cheat.sh/{urllib.parse.quote(tool)}?T"
        cheat_raw = _http_get(cheat_url, timeout=timeout, use_api_ua=True)
        if cheat_raw and "Unknown topic" not in cheat_raw[:120]:
            parsed_cheat = _parse_cheat_sh(cheat_raw, max_items=6)
            if parsed_cheat:
                results.append(
                    WebSourceResult(
                        title=f"{tool} — cheat.sh Command Sheet",
                        url=f"https://cheat.sh/{urllib.parse.quote(tool)}",
                        domain="cheat.sh",
                        snippet=parsed_cheat,
                        provider="cheat_sh",
                        reliability_score=0.86,
                    )
                )
        if found_tldr and len(results) >= 2:
            break
    return results


def fetch_page_extract(url: str, timeout: float = 4.0) -> Optional[str]:
    """Fetch an external URL and extract clean prose paragraphs."""
    raw = _http_get(url, timeout=timeout)
    if not raw:
        return None
    _, body = clean_html_text(raw, max_chars=1600)
    return body if len(body) > 80 else None


def _score_relevance(query: str, result: WebSourceResult) -> float:
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.5
    doc_tokens = tokenize(f"{result.title} {result.snippet}")
    if not doc_tokens:
        return 0.0
    tf = Counter(doc_tokens)
    hits = sum(1 for t in q_tokens if tf.get(t, 0) > 0)
    coverage = hits / len(q_tokens)
    title_hits = sum(1 for t in q_tokens if t in set(tokenize(result.title)))
    title_bonus = 0.25 * (title_hits / len(q_tokens))
    return round(min(1.0, 0.75 * coverage + title_bonus), 4)


def search_web(
    query: str,
    max_results: int = 5,
    timeout: float = 5.0,
    deep_verify: bool = False,
) -> List[WebSourceResult]:
    """Run concurrent web search across multiple open endpoints and rank by relevance & trust."""
    q_lower = query.lower()
    is_code_query = any(
        kw in q_lower
        for kw in (
            "python", "sql", "sqlite", "javascript", "typescript", "api", "http",
            "rust", "linux", "algorithm", "function", "ranking", "bm25", "async",
            "thread", "command", "commands", "cli", "flags", "syntax", "nmap",
            "git", "docker", "bash", "regex",
        )
    )
    is_science_query = any(
        kw in q_lower
        for kw in ("bandit", "reinforcement", "ucb", "thompson", "quantum", "neural", "theorem", "transformer", "bayes", "entropy", "retrieval")
    )

    is_cli_query = any(
        kw in q_lower
        for kw in ("command", "commands", "cli", "flag", "flags", "syntax", "usage", "example", "examples", "cheat", "tool", "tools")
    )

    tasks = [
        ("ddg_html", lambda: _search_duckduckgo_html(query, max_results, timeout)),
        ("ddg_instant", lambda: _search_duckduckgo_instant(query, max_results, timeout)),
        ("wikipedia", lambda: _search_wikipedia(query, max_results, timeout)),
    ]
    if is_cli_query:
        tasks.append(("cli_docs", lambda: _search_cli_docs(query, timeout)))
    if is_code_query or deep_verify:
        tasks.append(("stackexchange", lambda: _search_stackexchange(query, 3, timeout)))
    if is_science_query or deep_verify:
        tasks.append(("arxiv", lambda: _search_arxiv(query, 3, timeout)))

    collected: List[WebSourceResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(fn) for _, fn in tasks]
        for fut in concurrent.futures.as_completed(futures, timeout=timeout + 1.5):
            try:
                collected.extend(fut.result())
            except Exception:
                continue

    # Deduplicate by URL and filter out off-topic noise below minimum relevance
    seen_urls: set[str] = set()
    unique: List[WebSourceResult] = []
    for res in collected:
        norm_url = res.url.rstrip("/")
        if norm_url in seen_urls or not res.snippet:
            continue
        seen_urls.add(norm_url)
        res.relevance_score = _score_relevance(query, res)
        if res.provider in {"tldr_pages", "cheat_sh"} and is_cli_query:
            res.relevance_score = max(res.relevance_score, 0.92)
        if res.relevance_score < 0.25:
            continue
        unique.append(res)

    unique.sort(
        key=lambda r: (0.60 * r.relevance_score + 0.40 * r.reliability_score),
        reverse=True,
    )
    top = unique[:max_results]

    # When verifying across sources, fetch full page snippet for non-API HTML links if needed
    if deep_verify and top:
        to_enrich = [r for r in top[:3] if r.provider == "duckduckgo_html" and len(r.snippet) < 220]
        if to_enrich:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_enrich)) as pool:
                fmap = {pool.submit(fetch_page_extract, r.url, min(3.5, timeout)): r for r in to_enrich}
                for fut, res in fmap.items():
                    try:
                        ext = fut.result()
                        if ext:
                            res.snippet = ext[:900]
                            res.relevance_score = _score_relevance(query, res)
                    except Exception:
                        continue

    return top


def compute_consensus(query: str, results: List[WebSourceResult]) -> float:
    """Measure cross-source semantic overlap and domain diversity in [0.0, 1.0]."""
    if not results:
        return 0.0
    if len(results) == 1:
        return round(min(0.68, 0.50 * results[0].reliability_score + 0.25 * results[0].relevance_score), 4)

    domains = {r.domain for r in results}
    domain_diversity = min(1.0, len(domains) / 3.0)

    token_sets = [set(tokenize(r.snippet)) for r in results[:4]]
    pair_sims: List[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            a, b = token_sets[i], token_sets[j]
            if not a or not b:
                continue
            overlap = len(a & b) / math.sqrt(len(a) * len(b))
            pair_sims.append(overlap)

    mean_overlap = sum(pair_sims) / len(pair_sims) if pair_sims else 0.25
    avg_trust = sum(r.reliability_score for r in results[:4]) / min(4, len(results))
    avg_rel = sum(r.relevance_score for r in results[:4]) / min(4, len(results))

    score = 0.35 * min(1.0, mean_overlap * 2.2) + 0.30 * domain_diversity + 0.20 * avg_trust + 0.15 * avg_rel
    return round(max(0.0, min(1.0, score)), 4)


def synthesize_answer(query: str, results: List[WebSourceResult], max_sentences: int = 3) -> str:
    """Extractive multi-document ranker: select the sharpest non-redundant sentences without any LLM."""
    if not results:
        return "No verifiable web evidence was returned within the request timeout."

    # Preserve structured CLI command reference directly when a CLI doc source matched at top rank
    cli_hits = [r for r in results if r.provider in {"tldr_pages", "cheat_sh"}]
    if cli_hits:
        top_cli = cli_hits[0]
        return top_cli.snippet[:1400]

    q_tokens = set(tokenize(query))
    candidates: List[Tuple[float, str, set[str]]] = []

    for rank_idx, res in enumerate(results):
        raw_sents = re.split(r"(?<=[.!?])\s+", res.snippet.strip())
        source_weight = 0.55 * res.relevance_score + 0.45 * res.reliability_score - (0.04 * rank_idx)
        for sent_idx, sent in enumerate(raw_sents):
            clean = " ".join(sent.split())
            if len(clean) < 35 or len(clean) > 420:
                continue
            s_tokens = set(tokenize(clean))
            if not s_tokens:
                continue
            q_overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            lead_bonus = 0.12 if sent_idx == 0 else 0.0
            lower_c = clean.lower()
            is_first_person_q = bool(
                re.search(r"\b(i|i've|i'm|i am|my)\b", lower_c)
                and (res.domain == "stackoverflow.com" or clean.endswith("?"))
            )
            question_penalty = -0.45 if (clean.endswith("?") or is_first_person_q) else 0.0
            list_penalty = -0.30 if ("portal" in lower_c or lower_c.startswith("list of ")) else 0.0
            score = source_weight + 0.55 * q_overlap + lead_bonus + question_penalty + list_penalty
            candidates.append((score, clean, s_tokens))

    if not candidates:
        return results[0].snippet[:360]

    candidates.sort(key=lambda c: c[0], reverse=True)
    chosen: List[str] = []
    chosen_token_sets: List[set[str]] = []

    for _, sent, stoks in candidates:
        # MMR-style redundancy filter
        too_similar = any(
            (len(stoks & prev) / max(1, len(stoks | prev))) > 0.62
            for prev in chosen_token_sets
        )
        if too_similar:
            continue
        chosen.append(sent)
        chosen_token_sets.append(stoks)
        if len(chosen) >= max_sentences:
            break

    return " ".join(chosen) if chosen else results[0].snippet[:360]
