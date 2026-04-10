from __future__ import annotations

import re

from .models import QueryOption, QueryRewrite

STOPWORDS = {"a", "an", "and", "for", "here", "i", "is", "should", "the", "to", "use", "we", "what", "which"}


def tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9_]+", text.lower()) if token and token not in STOPWORDS]


def rewrite_query(question: str, options: list[QueryOption]) -> QueryRewrite:
    explicit_terms: list[str] = []
    seen: set[str] = set()
    for option in options:
        for token in tokenize(option.label):
            if token not in seen:
                explicit_terms.append(token)
                seen.add(token)
        for feature in option.features:
            token = feature.lower()
            if token not in seen:
                explicit_terms.append(token)
                seen.add(token)
    inferred_terms = [token for token in tokenize(question) if token not in seen]
    return QueryRewrite(question=question, explicit_terms=explicit_terms, inferred_terms=inferred_terms)
