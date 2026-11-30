"""Internet search (Tavily) with caching.

- query cache: one question -> Tavily's answer, kept SEARCH_CACHE_TTL_SEC (default 24h)
- link cache: one URL -> page content, kept just as long, so the same link is never fetched twice
- semantic cache: a *paraphrased* repeat is answered without calling the LLM at all (see semantic.py)
"""
