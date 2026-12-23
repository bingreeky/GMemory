from collections import Counter
from typing import Optional, Union
try:
    from langchain.docstore.document import Document
except ImportError:
    from dataclasses import dataclass, field

    @dataclass
    class Document:  # type: ignore[no-redef]
        page_content: str
        metadata: dict = field(default_factory=dict)
import string
import re
import time
import requests

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"


class LangChainWiki:

    def __init__(self) -> None:
        self.document: Optional[Document] = None
        self.lookup_str = ""
        self.lookup_index = 0
        self._session = requests.Session()
        self._session.headers.update(
            {"User-Agent": "GMemory/1.0 (https://github.com/bingreeky/GMemory)"}
        )
        self._cache: dict[str, Union[str, Document]] = {}

    def _request_json(self, params: dict) -> dict:
        for attempt in range(3):
            resp = self._session.get(WIKIPEDIA_API_URL, params=params, timeout=15)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        return {}

    def _suggest(self, query: str, limit: int = 5, exclude: str = "") -> list[str]:
        exclude_lower = exclude.strip().lower()
        try:
            data = self._request_json(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": limit + 2,
                    "srnamespace": 0,
                    "format": "json",
                }
            )
            hits = data.get("query", {}).get("search", [])
            titles = [
                str(item["title"])
                for item in hits
                if item.get("title") and str(item["title"]).strip().lower() != exclude_lower
            ]
            if titles:
                return titles[:limit]
        except Exception:
            pass
        try:
            data = self._request_json(
                {
                    "action": "opensearch",
                    "search": query,
                    "limit": limit + 2,
                    "namespace": 0,
                    "format": "json",
                }
            )
            if isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list):
                titles = [
                    str(title)
                    for title in data[1]
                    if str(title).strip().lower() != exclude_lower
                ]
                return titles[:limit]
        except Exception:
            pass
        return []

    def search(self, search: str) -> Union[str, Document]:
        key = search.strip()
        if key in self._cache:
            result = self._cache[key]
        else:
            try:
                data = self._request_json(
                    {
                        "action": "query",
                        "prop": "extracts|info|pageprops",
                        "explaintext": 1,
                        "inprop": "url",
                        "ppprop": "disambiguation",
                        "titles": key,
                        "redirects": 1,
                        "format": "json",
                    }
                )
                pages = data.get("query", {}).get("pages", {})
                page = next(iter(pages.values())) if pages else {}
                extract = (page.get("extract") or "").strip()
                is_disambig = "disambiguation" in (page.get("pageprops") or {})
                if "missing" in page or not extract or is_disambig:
                    similar = self._suggest(key, exclude=key if is_disambig else "")
                    result = f"Could not find [{search}]. Similar: {similar}"
                else:
                    result = Document(
                        page_content=extract,
                        metadata={"page": page.get("fullurl", "")},
                    )
            except Exception:
                similar = self._suggest(key)
                result = f"Could not find [{search}]. Similar: {similar}"
            self._cache[key] = result

        if isinstance(result, Document):
            self.document = result
            self.lookup_str = ""
            self.lookup_index = 0
            return self._sumary
        else:
            self.document = None
            return result

    def lookup(self, term: str):

        if self.document is None:
            raise ValueError("Cannot lookup without a successful search first")
        if term.lower() != self.lookup_str:
            self.lookup_str = term.lower()
            self.lookup_index = 0
        else:
            self.lookup_index += 1
        lookups = [p for p in self._paragraphs if self.lookup_str in p.lower()]
        if len(lookups) == 0:
            return "No Results"
        elif self.lookup_index >= len(lookups):
            return "No More Results"
        else:
            result_prefix = f"(Result {self.lookup_index + 1}/{len(lookups)})"
            return f"{result_prefix} {lookups[self.lookup_index]}"

    @property
    def _sumary(self) -> str:
        if self.document is None:
            raise ValueError("Cannot get summary without a document")
        return self.document.page_content.split("\n\n")[0].strip()

    @property
    def _paragraphs(self) -> list[str]:
        if self.document is None:
            raise ValueError("Cannot get paragraphs without a document")
        return [p.strip() for p in self.document.page_content.split("\n") if p.strip()]
    


def normalize_answer(s: str):

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    
    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def match_exactly(answer, key) -> bool:

    n_answer = normalize_answer(answer)
    n_key = normalize_answer(key)
    return n_answer == n_key


def f1_score(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score following the official HotpotQA evaluation."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    if normalized_prediction in ("yes", "no", "noanswer") and normalized_prediction != normalized_ground_truth:
        return 0.0
    if normalized_ground_truth in ("yes", "no", "noanswer") and normalized_prediction != normalized_ground_truth:
        return 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    if not prediction_tokens and not ground_truth_tokens:
        return 1.0
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)
