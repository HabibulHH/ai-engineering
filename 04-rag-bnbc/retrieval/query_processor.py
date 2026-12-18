"""
Step 1: Query processing.

The user's raw text is not trusted input. Before we spend an embedding call
on it, clean it and reject obviously bad queries.
(Rewriting/expanding the query is "query transformation" - that's class 15.)
"""
import re


class QueryError(ValueError):
    pass


def process_query(raw_query: str, max_chars: int = 500) -> str:
    if raw_query is None:
        raise QueryError("Query is missing.")

    query = raw_query.replace(" ", " ")
    query = re.sub(r"\s+", " ", query).strip()

    if not query:
        raise QueryError("Query is empty.")
    if len(query) < 3:
        raise QueryError("Query is too short to search meaningfully.")
    if len(query) > max_chars:
        raise QueryError(f"Query is longer than {max_chars} characters.")

    return query
