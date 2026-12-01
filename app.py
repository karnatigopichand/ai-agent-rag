"""Streamlit entry point for the Alphabet earnings agent."""

from dataclasses import replace
import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from pinecone import Pinecone
import streamlit as st

from earnings_agent import Settings, build_agent

# START HERE after the imports. Streamlit runs this script from top to bottom
# when the page loads and reruns it when the user interacts with the widgets.
# __file__ is this script's path, so we look for .env beside it.
env_file = Path(__file__).with_name(".env")
load_dotenv(env_file)
st.set_page_config(page_title="Alphabet Earnings Analyst", page_icon="📄")
st.title("Alphabet Earnings Analyst")
st.caption("Ask about indexed Alphabet earnings and inspect the source passages.")

try:
    # Read the local model selection on each Streamlit rerun. load_dotenv
    # preserves existing process variables, including previously loaded values.
    settings = Settings.from_env()
    local_model = dotenv_values(env_file).get("CHAT_MODEL")
    if local_model is not None:
        settings = replace(settings, chat_model=local_model.strip())
except ValueError as error:
    st.error(str(error))
    st.stop()

# The standalone indexer has already written the reports. This app only reads.
with st.sidebar:
    st.header("Search configuration")
    st.caption(f"Index · {settings.pinecone_index}")
    st.caption(f"Namespace · {settings.pinecone_namespace}")
    st.caption(f"Chat model · {settings.chat_model or 'Set CHAT_MODEL in .env'}")
    st.caption(f"Retrieval · {settings.top_k} passages per search, "
               f"up to {settings.max_searches} searches per question")

if not (pinecone_key := os.getenv("PINECONE_API_KEY")):
    st.info("Set PINECONE_API_KEY in the chat app's .env to search the indexed reports.")
    st.stop()

if "earnings_chat_turns" not in st.session_state:
    st.session_state.earnings_chat_turns = []


# This function is defined here and runs later when the UI renders a chat answer.
def show_evidence(trace):
    if not trace:
        return
    with st.expander(f"Retrieval details · {len(trace)} searches"):
        for search in trace:
            st.text(search["query"])
            if search["filename"]:
                st.caption(search["filename"])
            for hit in search["hits"]:
                st.text(f"{hit['id']} · {hit['file']} · p. {hit['page']} "
                        f"· relevance {hit['score']:.3f}")
                st.code(hit["text"], language=None)


# Rebuild the conversation messages from earlier turns in the current session.
history = []
for question, answer, trace in st.session_state.earnings_chat_turns:
    history.extend([("user", question), ("assistant", answer)])
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.markdown(answer)
        show_evidence(trace)

# := assigns the chat input to question and enters this block only on a submission.
if question := st.chat_input("How did Google Cloud revenue change across the quarters?"):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        trace = []
        try:
            with st.spinner("Searching earnings reports…"):
                # Look up the index host by name once per question. Keep the
                # client open until the model has finished all its searches.
                with Pinecone(api_key=pinecone_key) as client, client.index(settings.pinecone_index) as index:
                    agent = build_agent(settings, index, trace)
                    # invoke starts the graph with input messages. config sets
                    # runtime controls such as recursion_limit, the graph step cap.
                    # Optional context carries typed turn data, stream_mode changes
                    # output events, output_keys selects state fields, interrupts
                    # pause at named nodes, and durability controls checkpoint writes.
                    result = agent.invoke(
                        {"messages": [*history, ("user", question)]},
                        config={"recursion_limit": 2 * settings.max_searches + 8},
                    )
                # [-1] selects the last message in the completed turn.
                answer = result["messages"][-1].text
                if not answer:
                    raise ValueError("The model returned no final answer.")
            st.markdown(answer)
            show_evidence(trace)
            st.session_state.earnings_chat_turns.append((question, answer, trace))
        except Exception as error:
            st.error(f"Chat failed: {error}")
            show_evidence(trace)
