# Hosting the dashboard and feeding it live Sysmon logs

Two separate things:

1. **A live URL** for the dashboard, so anyone with the link can open it without Colab.
2. **Live Sysmon logs** from a SIEM or log pipeline (Elastic, Wazuh, Splunk) or a file, triaged on the *Live triage* page.

## Recommendation

Host on **Streamlit Community Cloud** (free, deploys this GitHub repository directly, redeploys on every push to `main`, has a Secrets box for keys). Use it in one of two modes:

| Mode | Shows | Who can see it | Needs |
| --- | --- | --- | --- |
| **Public** | *Final results* (the committed tables and figures in `results/`, aggregate numbers only) and *Live triage* | Anyone with the link | Nothing beyond the deploy |
| **Private, with the results bundle** | Everything above, plus the review queue, workload, answer quality and detected-anomaly pages | Only people you invite by email | A private Hugging Face dataset with the bundle, and a read token |

The item-level pages need the ATLASv2 test items with their command lines and user names. ATLASv2 has no licence and records real user activity (protocol §6, *Data use*), so **only the private mode may show them**. In public mode the app shows ATLASv2 results as aggregate numbers only.

Whatever the mode, the RQ3 verdict is computed from the results and says the target was not met. The best workload-cutting ranking (`llm+detector`) finds 21 of 38 test attacks (recall 0.553) while reviewing 1.3% of items.

Hugging Face Spaces (Streamlit or Docker SDK) also works with the same files if you prefer it. The steps below are for Streamlit Community Cloud.

## 1. Deploy (public mode)

1. Go to <https://share.streamlit.io> and sign in with GitHub (Hillary's account, which owns the repository). Allow access to private repositories when asked.
2. **Create app → Deploy a public app from GitHub**:
   - Repository: `systemaditya/log-anomaly-detection-alert-triage`
   - Branch: `main`
   - Main file path: `dashboard/app.py`
   - App URL: pick a name, for example `g6-log-triage`
3. **Advanced settings**: Python version **3.12**. In *Secrets*, paste:

   ```toml
   [app]
   hosted = true   # hides the "Data folder" box, so viewers cannot point the app at server paths
   ```

4. **Deploy**. Streamlit installs `dashboard/requirements.txt` (not the root one, so no torch). The first start takes a few minutes. You then have `https://<name>.streamlit.app`.

The app's visibility follows the repository: an app from a private repository starts **private**, so only you can open it. Under *Share* (top right of the app) → *Who can view this app*, choose *This app is public and searchable* for the public mode, or invite viewers by email for the private one.

## 2. Add the results bundle (private mode)

The hosted app cannot read Google Drive. Notebook 17 has a cell that copies what the dashboard shows into a small bundle and uploads it to a **private** Hugging Face dataset.

1. Create a Hugging Face account. Under *Settings → Access Tokens* create two tokens:
   - a **write** token, which goes in Colab only;
   - a **read** token for the app, preferably fine-grained, with read access to that one dataset only.
2. In Colab, add the secret `HF_TOKEN` (the write token). Open `notebooks/17_dashboard.ipynb`, set `HF_DATASET = "<your-hf-username>/g6-dashboard-bundle"` in the last cell, keep `INCLUDE_ITEMS = True`, and run all. The cell creates the dataset as private, refuses to continue if it is not private, and prints the scikit-learn version it used.
3. In the app's *Settings → Secrets*, add:

   ```toml
   [bundle]
   repo_id = "<your-hf-username>/g6-dashboard-bundle"
   token = "hf_...read token..."
   ```

4. Set the app to **private** and invite the viewers (*Share → Invite viewers*). Remove `hosted = true` only if you want the Data folder box back. It is harmless to keep it.
5. The *Live triage* page uses the triage detector only if the app's scikit-learn version matches the bundle's. If the page says the detector is not loaded, pin the printed version in `dashboard/requirements.txt` (for example `scikit-learn==1.6.1`) and push.

The bundle leaves out the ATLASv2 training items and the multi-gigabyte HDFS and BGL line files. The hosted *Detected anomalies* page therefore shows the flagged sessions and windows but not their raw log lines (the Colab dashboard still does). After rerunning notebook 15, rerun the upload cell. The app reloads the bundle within an hour, or immediately after *Reboot app*.

With `INCLUDE_ITEMS = False` the bundle holds only aggregate results and the detectors' test predictions. A public app may use that bundle.

## 3. Feed live Sysmon logs

### How the data flows

```
Windows host: Sysmon (EventID 1, process creation)
      │  forwarder: Winlogbeat / Elastic Agent │ Wazuh agent │ Splunk Universal Forwarder
      ▼
SIEM: Elasticsearch │ Wazuh indexer │ Splunk
      │  read-only API query, every 30 s to 5 min, or on "Fetch now"
      ▼
Live triage page: normalise each event to a triage item (process, command line, parent, user, time)
      → severity rule, detector (with the bundle), LLM (with an endpoint) → ranked queue + explanations
```

The dashboard **pulls** from the SIEM. It never receives pushes and never writes to the SIEM. Code: `src/logtriage/ingest.py`; page: `dashboard/live.py`.

**Can the hosted app reach your SIEM?** Streamlit Community Cloud runs on the public internet, so it can query only a SIEM with an internet-reachable API: Elastic Cloud, Splunk Cloud, or a Wazuh indexer you expose. For a SIEM in a lab or on a private network, run the dashboard on a machine inside that network instead (`streamlit run dashboard/app.py`, with the same secrets in `.streamlit/secrets.toml`). Do not open a SIEM port to the internet just for the demo.

### Getting Sysmon events into each SIEM

Install Sysmon on the Windows hosts with a config that logs process creation, for example SwiftOnSecurity's `sysmonconfig-export.xml` or Olaf Hartong's `sysmon-modular`: `sysmon64 -accepteula -i sysmonconfig.xml`. Then:

- **Elastic**: add the *Windows* integration to an Elastic Agent policy (it collects the Sysmon Operational channel into `logs-windows.sysmon_operational-*`), or use Winlogbeat with the `Microsoft-Windows-Sysmon/Operational` event log (index `winlogbeat-*`). Create an API key that can only read those indices.
- **Wazuh**: in the agent's `ossec.conf`, add
  `<localfile><location>Microsoft-Windows-Sysmon/Operational</location><log_format>eventchannel</log_format></localfile>`.
  Wazuh's indexer stores an event only when a rule fires. Either make sure your rules alert on Sysmon EventID 1, or turn on `logall_json` and point the app at `index = "wazuh-archives-*"`. Use an indexer user with read-only access.
- **Splunk**: Universal Forwarder with `[WinEventLog://Microsoft-Windows-Sysmon/Operational]` and `renderXml = true`, plus the *Splunk Add-on for Sysmon* so the fields are named `Image`, `CommandLine` and so on. Create an authentication token (*Settings → Tokens*) for a role that can only search that index. The app calls the REST export endpoint on port 8089.

### App secrets for each source

Add only the sections you use, in the app's *Secrets* (hosted) or `.streamlit/secrets.toml` (local; it is git-ignored, never commit it):

```toml
[elastic]
url = "https://my-deployment.es.us-east-1.aws.elastic.cloud:443"
api_key = "base64-encoded-api-key"        # or username = "..." and password = "..."
index = "winlogbeat-*,logs-windows.sysmon_operational-*"

[wazuh]
url = "https://wazuh-indexer.example.org:9200"
username = "dashboard-readonly"
password = "..."
verify = true                              # false only for a lab's self-signed certificate
# index = "wazuh-archives-*"

[splunk]
url = "https://my-stack.splunkcloud.com:8089"
token = "..."
# search = 'search index=sysmon EventCode=1 | fields _time host EventCode Image CommandLine ParentImage ParentCommandLine User ProcessId'
```

The *Live triage* page then offers each configured source, with a time window, a maximum number of events, and an optional refresh every 30 s, 60 s or 5 min.

### Without a SIEM: upload a file

The page also takes a file:

- PowerShell on the host: `wevtutil qe Microsoft-Windows-Sysmon/Operational /q:"*[System[(EventID=1)]]" /c:500 /rd:true /f:xml > sysmon.xml`
- Event Viewer: *Applications and Services Logs → Microsoft → Windows → Sysmon → Operational → Save All Events As… → XML*
- An NDJSON or JSON export from Elastic or Wazuh, or a JSON or CSV export from Splunk.

On the hosted app the file is uploaded to Streamlit's servers. Use the local dashboard for logs that must not leave your network.

### The LLM on live logs (optional)

Without an LLM the page ranks by the severity rule, and by the detector when the bundle is loaded. To get the LLM's severity and explanation, point the app at an **OpenAI-compatible** chat endpoint serving the protocol's model, Qwen3-4B-Instruct-2507:

- on a GPU machine: `vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000`, which gives `http://<host>:8000/v1`;
- or with Ollama: `ollama run qwen3:4b-instruct` gives `http://<host>:11434/v1`. That is a quantised build, so its answers can differ from notebook 15's.

```toml
[llm]
base_url = "http://my-gpu-box:8000/v1"
model = "Qwen/Qwen3-4B-Instruct-2507"
# api_key = "..."      # if the endpoint needs one
```

The page uses notebook 15's exact prompt, greedy decoding and one retry, and flags answers that quote evidence not in the item. The LLM is off until the viewer switches it on, and each event is one call. Free Colab cannot host the endpoint, because sessions end.

Sending your own organisation's logs to a third-party API is that organisation's decision. **ATLASv2 data is never sent to an external LLM** (protocol §6). The live page sends only the logs you feed it.

### What live results mean

Live items have no labels, so the page shows a ranking, not a recall. The ATLASv2 val cutoffs are not applied, because they were set on a lab dataset and did not even hold on ATLASv2's own test split. Treat the order as *what to look at first*, never as permission to skip what ranks low. The page says this in a banner.
