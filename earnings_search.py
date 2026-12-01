"""Read existing Alphabet earnings passages from the Pinecone Documents API."""


import json
from urllib.parse import quote


def debug_event(label, details):
    """Write one readable event to the terminal running Streamlit."""
    print(f"[AGENT_DEBUG] {label} {json.dumps(details, ensure_ascii=False)}", flush=True)


def retrieve(index, namespace, query, top_k, min_score=None, filename=None, *, debug=False):
    """Search one namespace and return the passage and citation fields per match."""
    # Pinecone embeds query text with the model configured on chunk_text.
    # score_by can also do text matching or accept a precomputed vector using
    # different clause types. This agent uses one integrated embedding clause.
    request = dict(
        namespace=namespace,
        score_by=[{"type": "embed", "field": "chunk_text", "query": query}],
        top_k=top_k,
        # Request these fields explicitly. With no include_fields, the SDK
        # returns IDs and scores. ["*"] returns all available fields.
        include_fields=["chunk_text", "file", "page"],
        # file is metadata from the standalone indexer. None searches all reports.
        filter={"file": {"$eq": filename}} if filename else None,
        # timeout is optional. Set it to bound one Pinecone request in seconds.
        timeout=30,
    )

    # Log the search query the model supplied to this tool. The chat message
    # and authentication headers are separate and are not passed to this logger.
    if debug:
        # Depending on how the SDK resolved the host, it can already include
        # https://. Add a scheme only for a bare host in the display URL.
        host = index.host
        base_url = host if host.startswith("https://") else f"https://{host}"
        debug_event("Pinecone request", {
            "method": "POST",
            "url": f"{base_url.rstrip('/')}/namespaces/{quote(namespace, safe='')}/documents/search",
            "namespace": namespace,
            "score_by": request["score_by"],
            "top_k": top_k,
            "include_fields": request["include_fields"],
            "filename_filter_set": filename is not None,
            "timeout": request["timeout"],
        })
    try:
        result = index.documents.search(**request)
    except Exception as error:
        if debug:
            debug_event("Pinecone search failed", {"error_type": type(error).__name__})
        raise

    # The SDK returns matches ordered by relevance. Higher scores rank first.
    # Keep the returned ID unchanged so a citation identifies one stored record.
    hits = [
        {"id": hit.id, "score": hit.score, "text": hit.get("chunk_text"),
         "file": hit.get("file"), "page": hit.get("page")}
        for hit in result.matches
        if hit.score is not None and hit.get("chunk_text")
        and hit.get("file") and hit.get("page") is not None
        and (min_score is None or hit.score >= min_score)
    ]

    # Summarize the response and the effect of the local score filter.
    # Returned passage text stays in the UI trace and the tool's model context.
    if debug:
        debug_event("Pinecone response", {
            "match_count": len(result.matches),
            "returned_to_model": len(hits),
            "min_score": min_score,
            "matches": [
                {"id": match.id, "score": match.score,
                 "file": match.get("file"), "page": match.get("page")}
                for match in result.matches
            ],
        })
    return hits
