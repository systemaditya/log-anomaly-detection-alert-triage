"""The live triage page: Sysmon process starts from an uploaded file or a SIEM, ranked by the
severity rule, the triage detector and (optionally) the LLM. Connection details and keys come
only from Streamlit secrets (``.streamlit/secrets.toml`` locally, the app's Secrets box on
Streamlit Community Cloud), never from the page. See dashboard/DEPLOY.md."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from logtriage.ingest import ChatEndpoint, ElasticSource, SplunkSource, live_rankings, rank, read_file, score_live, wazuh_source

NAMES = {"llm": "LLM severity", "llm+detector": "LLM + detector", "detector": "Detector (TF-IDF + LR)",
         "severity_rule": "Severity rule"}

SECRETS_HELP = {
    "Elasticsearch": '''[elastic]
url = "https://my-cluster.es.example.com:9243"
api_key = "base64-encoded-api-key"      # or username = "..." and password = "..."
index = "winlogbeat-*,logs-windows.sysmon_operational-*"''',
    "Wazuh indexer": '''[wazuh]
url = "https://my-wazuh-indexer:9200"
username = "readonly-user"
password = "..."
verify = true                            # false only for a self-signed lab certificate''',
    "Splunk": '''[splunk]
url = "https://my-splunk:8089"
token = "splunk-authentication-token"
# search = 'search index=sysmon EventCode=1 | fields _time host EventCode Image CommandLine ParentImage ParentCommandLine User ProcessId'
''',
}

CAVEAT = ("**Not an evaluated result.** Live items have no labels, and the ATLASv2 cutoffs do not carry over "
          "to another network. On ATLASv2 no ranking kept 95% of test attacks while cutting the workload "
          "(the best, `llm+detector`, found 21 of 38 attacks while reviewing 1.3% of items), so use this order "
          "to decide what to look at first, not to drop what ranks low.")


def _secret(section: str):
    try:
        return dict(st.secrets[section]) if section in st.secrets else None
    except Exception:   # no secrets file at all
        return None


def _source(kind: str, cfg: dict):
    auth = (cfg["username"], cfg["password"]) if cfg.get("username") else None
    verify = bool(cfg.get("verify", True))
    if kind == "Elasticsearch":
        kw = {"index": cfg["index"]} if cfg.get("index") else {}
        return ElasticSource(url=cfg["url"], api_key=cfg.get("api_key"), auth=auth, verify=verify, **kw)
    if kind == "Wazuh indexer":
        kw = {"index": cfg["index"]} if cfg.get("index") else {}
        return wazuh_source(cfg["url"], auth=auth, verify=verify, **kw)
    kw = {"search": cfg["search"]} if cfg.get("search") else {}
    return SplunkSource(url=cfg["url"], token=cfg["token"], verify=verify, **kw)


def page_live(detector):
    st.title("Live triage")
    st.caption("Sysmon process starts (EventID 1) from a file or a SIEM, ranked for review.")
    st.info(CAVEAT)

    kind = st.radio("Source", ["Upload a file", "Elasticsearch", "Wazuh indexer", "Splunk"], horizontal=True)
    llm_cfg = _secret("llm")
    use_llm = False
    if llm_cfg:
        use_llm = st.toggle(f"Ask the LLM (`{llm_cfg.get('model')}` at {llm_cfg.get('base_url')})", value=False,
                            help="Each item's process, command line, parent and user are sent to this endpoint.")
    else:
        st.caption("No LLM endpoint is configured (secret `[llm]`), so items are ranked by the severity rule"
                   + (" and the detector." if detector is not None else ".") + " See dashboard/DEPLOY.md.")
    if detector is None:
        st.caption("The triage detector is not loaded (it comes with the private results bundle), so the "
                   "`detector` ranking is not available.")
    chat = ChatEndpoint(llm_cfg["base_url"], llm_cfg["model"], llm_cfg.get("api_key")) if use_llm else None

    if kind == "Upload a file":
        st.caption("Event XML (Event Viewer export, `wevtutil qe ... /f:xml`), Elastic or Wazuh JSON/NDJSON, "
                   "or a Splunk JSON/CSV export. On a hosted app the file is sent to the host.")
        f = st.file_uploader("Sysmon events", type=["xml", "json", "jsonl", "ndjson", "csv"])
        if f is None:
            return
        try:
            items = read_file(f.name, f.getvalue())
        except Exception as e:   # malformed upload
            st.error(f"Could not read `{f.name}`: {e}")
            return
        _show(items, detector, chat)
        return

    section = {"Elasticsearch": "elastic", "Wazuh indexer": "wazuh", "Splunk": "splunk"}[kind]
    cfg = _secret(section)
    if not cfg:
        st.warning(f"{kind} is not configured. Add this to the app's secrets "
                   "(Streamlit Cloud: *Settings → Secrets*; locally: `.streamlit/secrets.toml`), "
                   "with a read-only account:")
        st.code(SECRETS_HELP[kind], language="toml")
        return
    c1, c2, c3 = st.columns(3)
    minutes = c1.number_input("Last minutes", 1, 7 * 24 * 60, 60)
    size = c2.number_input("At most events", 10, 2000, 200, step=10,
                           help="With the LLM on, each event is one LLM call.")
    every = c3.selectbox("Refresh", [None, 30, 60, 300], format_func=lambda s: "manual" if s is None else f"every {s} s")
    src = _source(kind, cfg)

    @st.fragment(run_every=every)
    def _pull():
        try:
            items = src.fetch(minutes=int(minutes), size=int(size))
        except Exception as e:   # network, auth or query error from the SIEM
            st.error(f"{kind} request failed: `{type(e).__name__}: {e}`")
            return
        st.caption(f"Fetched {len(items):,} process starts at {pd.Timestamp.now(tz='UTC'):%H:%M:%S} UTC.")
        _show(items, detector, chat)

    key = f"live_started_{section}"
    if st.button("Fetch now", type="primary"):
        st.session_state[key] = True
    if every is None and not st.session_state.get(key):
        return
    _pull()


def _show(items: pd.DataFrame, detector, chat):
    if items.empty:
        st.warning("No Sysmon process starts (EventID 1) found.")
        return
    with st.spinner(f"Scoring {len(items):,} items" + (" with the LLM" if chat else "") + "..."):
        scored = score_live(items, detector=detector, chat=chat)
    options = live_rankings(scored)
    ranking = st.selectbox("Rank by", options, format_func=NAMES.get)
    q = rank(scored, ranking)
    cols = ["position", ranking, "time", "host", "Image", "CommandLine", "ParentImage", "User"]
    if "explanation" in q:
        cols[2:2] = ["explanation", "technique"]
    disp = q[[c for c in dict.fromkeys(cols) if c in q]].copy()
    for c in ("Image", "ParentImage"):
        disp[c] = disp[c].astype(str).str.split("\\").str[-1]
    ev = st.dataframe(disp, hide_index=True, width="stretch", height=420, on_select="rerun",
                      selection_mode="single-row")
    rows = ev.selection.rows if ev and ev.selection else []
    if rows:
        item = q.iloc[rows[0]]
        st.divider()
        left, right = st.columns(2)
        with left:
            for col in ("item_id", "time", "host", "Image", "CommandLine", "ParentImage", "ParentCommandLine", "User"):
                st.markdown(f"*{col}*")
                st.code(str(item.get(col, "")), language=None)
        with right:
            st.metric("Severity rule points", f"{item['severity_rule']:.0f}")
            if "detector" in item:
                st.metric("Detector P(attack)", f"{item['detector']:.3f}")
            if "explanation" in item:
                st.metric("LLM severity", f"{int(item['severity'])} / 100")
                st.write(item["explanation"] or "_(the LLM's answer could not be parsed)_")
                for e in item["evidence"] or []:
                    st.code(e, language=None)
                if item.get("hallucinated"):
                    st.warning("The answer quotes evidence that is not in the item.")
    st.download_button("Download the ranked items (CSV)", q.to_csv(index=False), "live_triage.csv", "text/csv")
