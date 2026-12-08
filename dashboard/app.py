"""
dashboard/app.py
----------------
Streamlit frontend for Telegram Intelligence AI.
Communicates exclusively with the FastAPI backend.
"""

import os
import httpx
import streamlit as st

API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Telegram Intelligence AI",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Telegram Intelligence AI")

# ── Sidebar: Backend Health ───────────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")
    try:
        health = httpx.get(f"{API_URL}/health", timeout=5.0).json()
        st.success(f"API: {health['status'].upper()}")
        st.caption(f"Postgres: {health['postgres']} | Qdrant: {health['qdrant']}")
    except Exception as e:
        st.error(f"API Offline: {e}")

tab_config, tab_ask, tab_search, tab_digest = st.tabs(
    ["⚙️ Configure & Sync", "🤖 Ask AI (RAG)", "🔍 Semantic Search", "📰 Digest & Feed"]
)

# ── Tab 1: Dynamic Configuration & Triggers ──────────────────────────────────
with tab_config:
    st.subheader("Configure Telegram Channels & WhatsApp Recipients")
    try:
        cfg = httpx.get(f"{API_URL}/api/config", timeout=5.0).json()
    except Exception as e:
        cfg = {"telegram_sources": [], "whatsapp_recipients": [], "min_importance": 0.0}
        st.warning(f"Could not load config: {e}")

    with st.form("config_form"):
        sources_text = st.text_area(
            "Telegram Channels (one per line, e.g. @IPAPKORN)",
            value="\n".join(cfg.get("telegram_sources", [])),
        )
        recipients_text = st.text_area(
            "WhatsApp Recipients (one per line with country code, e.g. +919876543210)",
            value="\n".join(cfg.get("whatsapp_recipients", [])),
        )
        min_imp = st.slider(
            "Minimum Importance Score",
            min_value=0.0,
            max_value=5.0,
            value=float(cfg.get("min_importance", 0.0)),
            step=0.5,
        )
        submitted = st.form_submit_button("💾 Save Configuration")

        if submitted:
            payload = {
                "telegram_sources": [s.strip() for s in sources_text.splitlines() if s.strip()],
                "whatsapp_recipients": [r.strip() for r in recipients_text.splitlines() if r.strip()],
                "min_importance": min_imp,
            }
            resp = httpx.put(f"{API_URL}/api/config", json=payload, timeout=10.0)
            if resp.status_code == 200:
                st.success("Configuration saved to PostgreSQL!")
            else:
                st.error(f"Failed to save: {resp.text}")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Run AI Pipeline Sync Now", use_container_width=True):
            resp = httpx.post(f"{API_URL}/api/jobs/sync", timeout=10.0)
            if resp.status_code == 200:
                res = resp.json()
                st.info(f"Queued Task `{res['task_id']}`: {res['message']}")
            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
    with col2:
        if st.button("📱 Compile & Send WhatsApp Digest Now", use_container_width=True):
            resp = httpx.post(f"{API_URL}/api/digest/send", timeout=10.0)
            if resp.status_code == 200:
                res = resp.json()
                st.info(f"Queued Task `{res['task_id']}`: {res['message']}")
            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")

# ── Tab 2: RAG Q&A ────────────────────────────────────────────────────────────
with tab_ask:
    st.subheader("Ask Questions Over Your Telegram Archive")
    question = st.text_input("Your question", placeholder="e.g. When will The Rescue be released?")
    col_k, col_sim = st.columns(2)
    top_k = col_k.slider("Sources to retrieve", 1, 10, 4)
    min_sim = col_sim.slider("Minimum similarity threshold", 0.0, 1.0, 0.35, 0.05)

    if st.button("Ask AI") and question.strip():
        with st.spinner("Retrieving context & generating answer..."):
            resp = httpx.post(
                f"{API_URL}/api/ask",
                json={"query": question, "top_k": top_k, "min_similarity": min_sim},
                timeout=30.0,
            )
        if resp.status_code != 200:
            st.error(f"API Error ({resp.status_code}): {resp.text}")
        else:
            res = resp.json()
            st.markdown("### Answer")
            st.write(res["answer"])
            if res["sources"]:
                with st.expander(f"📚 Sources Used ({res['sources_count']})"):
                    for i, src in enumerate(res["sources"], 1):
                        p = src["payload"]
                        st.markdown(f"**[{i}] Sim: `{src['score']:.4f}` | Score: `{p.get('score')}`** — {p.get('summary')}")

# ── Tab 3: Semantic Search ────────────────────────────────────────────────────
with tab_search:
    st.subheader("Semantic Vector Search (Qdrant)")
    query = st.text_input("Search by meaning", placeholder="e.g. movie theatrical release dates")
    limit = st.slider("Max results", 1, 20, 5)
    if st.button("Search") and query.strip():
        resp = httpx.post(
            f"{API_URL}/api/search",
            json={"query": query, "limit": limit},
            timeout=15.0,
        )
        if resp.status_code != 200:
            st.error(f"API Error ({resp.status_code}): {resp.text}")
        else:
            res = resp.json()
            for hit in res["results"]:
                badge = "✅ Verified" if hit["guardrail_passed"] else "⚠️ Unverified"
                st.markdown(f"**Sim `{hit['similarity']}` | Score `{hit['score']}/5` | {badge}**")
                st.write(hit["summary"])
                st.caption(f"{hit['source']} • {hit['date']}")
                st.divider()

# ── Tab 4: Digest & Recent Feed ───────────────────────────────────────────────
with tab_digest:
    st.subheader("Latest WhatsApp Digest")
    source_filter = st.text_input("Channel", value="@IPAPKORN")
    if st.button("Refresh Feed"):
        pass

    d_resp = httpx.get(f"{API_URL}/api/digest/latest", params={"source": source_filter}, timeout=10.0)
    if d_resp.status_code == 200:
        d = d_resp.json()
        st.caption(f"Digest #{d['id']} | Items: {len(d['message_ids'])} | Sent at: {d['sent_at'] or 'Pending'}")
        st.text_area("Briefing Content", value=d["body"], height=250)
    else:
        st.info("No digests compiled yet for this channel.")

    st.subheader("Top Ranked Messages")
    m_resp = httpx.get(f"{API_URL}/api/messages/recent", params={"source": source_filter, "limit": 10}, timeout=10.0)
    if m_resp.status_code != 200:
        st.error(f"API Error ({m_resp.status_code}): {m_resp.text}")
    else:
        for m in m_resp.json():
            badge = "✅" if m["guardrail_passed"] else "⚠️"
            st.markdown(f"{badge} **Score {m['score']}/5** — {m['summary']}")