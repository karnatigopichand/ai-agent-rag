# Alphabet Earnings Analyst

A Streamlit chat app with one LangChain agent and one read-only Pinecone search tool. Prepare and upload reports with the separate `embed-earnings-reports` application.

## Run locally

Use Python 3.12 and the project virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Set `PINECONE_API_KEY`, `CHAT_MODEL`, and the selected chat provider's API key in the chat app's `.env`. See `.env.example`. The default destination is the existing index `earnings-reports` and namespace `alphabet-earnings-d537c27ecad7fc6f`.

## Follow the agent turn in the code

1. **Start in app.py.** Streamlit runs the file from top to bottom. When you submit a question, the app opens the Pinecone index by name, builds the agent, and invokes it with chat history plus your question. Opening the index by name lets the SDK resolve the host. The configured namespace is passed to the search tool.
2. **Build the graph in earnings_agent.py.** `build_chat_model` selects Claude, OpenAI, or Nebius. `create_agent` registers the model, system prompt, and `search_earnings` Python function. The function's name, type hints, and docstring become its tool definition for the model.
3. **The model chooses a search.** It can send a structured call such as `search_earnings(query="Google Cloud revenue by quarter")`. LangChain dispatches the function and adds its result to the conversation as a tool message. If Nebius prints a tool request as prose, the existing middleware asks once for a structured call. It does not execute the printed JSON.
4. **Pinecone retrieves evidence in earnings_search.py.** `score_by` uses an `embed` clause with the schema field `chunk_text`. Pinecone embeds the query using the field's configured model and ranks it against the existing vectors. The request asks for the top passages plus their stored file and page fields. An optional exact filename filter limits the search to one report.
5. **The model reads the results and decides what to do next.** If the first search only gives Q3, it can search again for Q2. The same Python function runs for each structured call. Middleware caps searches per question, and the graph step limit bounds the overall loop. When the model returns a final answer, Streamlit displays it with passage IDs.
6. **Inspect Retrieval details.** Compare the queries and their matched passages. Match each answer citation to its file and page. A higher score means Pinecone ranked a passage closer to the query. It does not establish that the passage answers the question or that the model interpreted a financial table correctly.

## Trace a turn in the terminal

Set `AGENT_DEBUG=true` in this app's `.env` and restart Streamlit from your terminal. Ask a question and read the `[AGENT_DEBUG]` lines in order. The model request shows roles only, followed by a count of structured tool calls. The Pinecone request shows the exact search query the model supplied, its namespace, scoring field, result limit, and whether a filename filter was applied. The response lists match IDs, scores, citation metadata, and how many matches passed the local filter. The trace omits chat message bodies, passage text, authentication headers, and credentials. A model can reuse wording from the chat in its search query.

A standard tool exchange looks like `system → user → assistant → tool`. If Nebius rejects that sequence with the role-alternation error after a search, the agent retries once with the retrieved evidence in an alternating transcript. The retry can produce an answer from that evidence and has no search tool attached. The original tool result stays in the graph and the UI retrieval trace.

## Experiment with the settings

| Setting | Default | What to observe |
|---|---|---|
| `CHAT_MODEL` | Set in `.env` | Compare how different models formulate searches and cite the same evidence. |
| `CHAT_TEMPERATURE` | Provider default | Where supported, compare how much wording and tool choices vary. |
| `CHAT_TIMEOUT_SECONDS` | 45 | Bounds a provider request. A turn can include multiple requests and retries. |
| `CHAT_MAX_RETRIES` | 2 | More retries can recover from temporary model errors and increase latency. |
| `PINECONE_INDEX_NAME` | `earnings-reports` | Select the existing index. It must have the expected `chunk_text` field. |
| `PINECONE_NAMESPACE` | `alphabet-earnings-d537c27ecad7fc6f` | Select which indexed corpus to search. |
| `TOP_K` | 4 | Compare how many distinct quarters reach the model in each search. |
| `MIN_SCORE` | Unset | Optional cosine similarity floor. Test how many useful passages survive as you increase it. |
| `MAX_SEARCHES` | 4 | Compare 1 versus 4 searches on a cross-quarter question. The agent may use fewer than the limit. |

Try asking “How did Google Cloud revenue change across the four quarters? Cite each quarter's PDF page.” Expand the trace and identify which gaps, if any, caused another search. The selected chat provider receives the conversation and the passages returned by search.
