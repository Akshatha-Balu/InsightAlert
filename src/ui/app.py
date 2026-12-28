"""InsightAlert – Interactive Streamlit Fraud Analyst Workspace.

Run backend first:
    uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

Then run this UI:
    streamlit run src/ui/app.py
"""

from __future__ import annotations

import json
import math
from typing import Any

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from src.config import API_BASE_URL, DEFAULT_ANALYST

# ---------------------------------------------------------------------------
# Page Config & Minimal Clean Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="InsightAlert – Fraud Investigation Workspace",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-right: 6px;
    }
    .b-critical { background:#fee2e2; color:#991b1b; border:1px solid #fca5a5; }
    .b-high     { background:#ffedd5; color:#9a3412; border:1px solid #fdba74; }
    .b-medium   { background:#fef3c7; color:#92400e; border:1px solid #fcd34d; }
    .b-low      { background:#dcfce7; color:#166534; border:1px solid #86efac; }
    .b-open     { background:#dbeafe; color:#1e40af; border:1px solid #93c5fd; }
    .b-review   { background:#ede9fe; color:#5b21b6; border:1px solid #c4b5fd; }
    .b-neutral  { background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; }
    .evidence-card {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .risk-card {
        background: #fef2f2;
        border-left: 4px solid #dc2626;
        padding: 9px 12px;
        border-radius: 6px;
        margin-bottom: 6px;
    }
    .mit-card {
        background: #f0fdf4;
        border-left: 4px solid #16a34a;
        padding: 9px 12px;
        border-radius: 6px;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API Helpers
# ---------------------------------------------------------------------------
def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _api_post(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.post(f"{API_BASE_URL}{path}", json=payload or {}, timeout=90)
    resp.raise_for_status()
    return resp.json()


def _badge_html(label: str, kind: str = "neutral") -> str:
    cls = {
        "critical": "b-critical",
        "escalated": "b-critical",
        "high": "b-high",
        "medium": "b-medium",
        "low": "b-low",
        "approved": "b-low",
        "open": "b-open",
        "in_review": "b-review",
        "closed": "b-neutral",
    }.get(kind.lower(), "b-neutral")
    return f'<span class="badge {cls}">{label.upper()}</span>'


# ---------------------------------------------------------------------------
# Plotly Visualizations
# ---------------------------------------------------------------------------
def render_shap_chart(shap_exp: dict[str, Any]) -> go.Figure:
    contribs = shap_exp.get("top_contributions", [])[:12]
    df = pd.DataFrame(contribs).iloc[::-1]
    colors = ["#dc2626" if v > 0 else "#0d9488" for v in df["shap_value"]]

    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=df["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f} ({dv})" for v, dv in zip(df["shap_value"], df["display_value"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Value: %{customdata}<br>SHAP: %{x:+.4f} log-odds<extra></extra>",
            customdata=df["display_value"],
        )
    )
    fig.update_layout(
        title="Top SHAP Feature Contributions (Log-Odds Impact on Fraud Risk)",
        xaxis_title="SHAP Value (negative = lowers risk, positive = raises risk)",
        yaxis_title="",
        height=420,
        margin=dict(l=20, r=120, t=50, b=40),
        template="plotly_white",
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#64748b")
    return fig


def render_entity_graph(subgraph: dict[str, Any]) -> go.Figure:
    nodes = subgraph.get("nodes", [])
    edges = subgraph.get("edges", [])
    g = nx.Graph()
    for n in nodes:
        g.add_node(n["id"], **n)
    for e in edges:
        if g.has_node(e["source"]) and g.has_node(e["target"]):
            g.add_edge(e["source"], e["target"], **e)

    if g.number_of_nodes() == 0:
        return go.Figure()

    pos = nx.spring_layout(g, seed=42, k=1.15 / math.sqrt(max(1, g.number_of_nodes())))

    # Edges grouped into single neutral trace with hover annotations
    edge_x, edge_y = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.4, color="#94a3b8"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    color_map = {
        "customer": "#2563eb",
        "account": "#6366f1",
        "device": "#dc2626",
        "ip": "#ea580c",
        "beneficiary": "#9333ea",
    }
    symbol_map = {
        "customer": "circle",
        "account": "square",
        "device": "diamond",
        "ip": "triangle-up",
        "beneficiary": "star",
    }

    traces: list[go.BaseTraceType] = [edge_trace]
    for ntype in ("customer", "account", "device", "ip", "beneficiary"):
        sub_nodes = [n for n, d in g.nodes(data=True) if d.get("node_type") == ntype]
        if not sub_nodes:
            continue
        xs = [pos[n][0] for n in sub_nodes]
        ys = [pos[n][1] for n in sub_nodes]
        sizes = [24 if g.nodes[n].get("is_focal") else 15 for n in sub_nodes]
        labels = [g.nodes[n].get("entity_id", n) for n in sub_nodes]
        hovers = [
            f"<b>{ntype.upper()}: {g.nodes[n].get('entity_id')}</b><br>"
            f"Focal: {'Yes' if g.nodes[n].get('is_focal') else 'No'}<br>"
            f"Risk Flag: {g.nodes[n].get('risk_flag') or 'none'}"
            for n in sub_nodes
        ]
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=ntype.capitalize(),
                text=labels,
                textposition="top center",
                textfont=dict(size=10),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hovers,
                marker=dict(
                    color=color_map.get(ntype, "#475569"),
                    symbol=symbol_map.get(ntype, "circle"),
                    size=sizes,
                    line=dict(
                        width=[3 if g.nodes[n].get("is_focal") else 1 for n in sub_nodes],
                        color="#0f172a",
                    ),
                ),
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="2-Hop NetworkX Entity-Linkage Subgraph (Bold outline = focal entities)",
        showlegend=True,
        hovermode="closest",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=470,
        margin=dict(l=10, r=10, t=45, b=10),
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Connection Health, Mode Switch, Queue Filters & Alert Selector
# ---------------------------------------------------------------------------
st.sidebar.title("🛡️ InsightAlert")
st.sidebar.caption("Grounded Fraud Alert Investigation Assistant")

try:
    health = _api_get("/health")
    metrics = _api_get("/metrics")
except Exception as exc:
    st.error(
        f"Cannot connect to InsightAlert FastAPI backend at `{API_BASE_URL}`.\n\n"
        f"Start it first with:\n```bash\nuvicorn src.api.main:app --host 127.0.0.1 --port 8000\n```\n"
        f"Error: `{exc}`"
    )
    st.stop()

st.sidebar.success(
    f"API Online · Model `{health['model_version']}` · {health['faiss_policies']} FAISS policies"
)

page_mode = st.sidebar.radio(
    "Workspace View",
    ["Alert Investigation", "Global Audit Trail", "Policy Library (RAG)"],
    horizontal=False,
)

analyst_id = st.sidebar.selectbox(
    "Active Analyst",
    [DEFAULT_ANALYST, "analyst:m.chen", "analyst:r.davis", "analyst:s.nair"],
)

# ---------------------------------------------------------------------------
# View 2: Global Audit Trail
# ---------------------------------------------------------------------------
if page_mode == "Global Audit Trail":
    st.title("📜 Append-Only Audit Trail")
    st.caption("Database-enforced immutable log of alert creation, ML scoring, AI summaries, faithfulness checks, and analyst dispositions.")

    c1, c2 = st.columns([1, 2])
    action_filter = c1.selectbox(
        "Filter by Action",
        [
            "all", "ALERT_CREATED", "MODEL_SCORED", "SUMMARY_GENERATED",
            "FAITHFULNESS_CHECK", "ALERT_APPROVED", "ALERT_ESCALATED",
            "ALERT_CLOSED", "ALERT_IN_REVIEW", "NOTE_ADDED",
        ],
    )
    aid_filter = c2.text_input("Filter by Alert ID (optional)", placeholder="e.g., ALT-0002").strip() or None

    audit_resp = _api_get("/audit-logs", {"alert_id": aid_filter, "action": action_filter, "limit": 250})
    logs = audit_resp.get("audit_logs", [])
    st.metric("Matching Audit Events", len(logs))
    if logs:
        df_logs = pd.DataFrame([
            {
                "Log ID": l["log_id"],
                "Timestamp": l["created_at"],
                "Alert ID": l["alert_id"],
                "Actor": l["actor"],
                "Action": l["action"],
                "Transition": f"{l['previous_status'] or '-'} → {l['new_status'] or '-'}",
                "Details": json.dumps(l["details"]),
            }
            for l in logs
        ])
        st.dataframe(df_logs, use_container_width=True, hide_index=True)
    else:
        st.info("No audit events match the selected filters.")
    st.stop()

# ---------------------------------------------------------------------------
# View 3: Policy Library (RAG Corpus)
# ---------------------------------------------------------------------------
if page_mode == "Policy Library (RAG)":
    st.title("📚 Investigation Policies (FAISS RAG Corpus)")
    st.caption("Verified policies indexed in `data/faiss_index/policies.faiss` and cited by the controlled LLM pipeline.")
    pol_resp = _api_get("/policies")
    for p in pol_resp.get("policies", []):
        with st.expander(f"[{p['policy_id']}] {p['title']} — `{p['category']}`", expanded=False):
            st.write(p["content"])
            st.markdown("**Risk Indicators:**")
            for ind in p["risk_indicators"]:
                st.markdown(f"- {ind}")
            st.markdown("**Recommended Actions:**")
            for act in p["recommended_actions"]:
                st.markdown(f"- {act}")
    st.stop()

# ---------------------------------------------------------------------------
# View 1: Alert Investigation Workspace
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Queue Filters")
status_filter = st.sidebar.selectbox("Status", ["all", "open", "in_review", "escalated", "approved", "closed"])
severity_filter = st.sidebar.selectbox("Severity", ["all", "critical", "high", "medium", "low"])
rule_filter = st.sidebar.selectbox(
    "Trigger Rule",
    [
        "all", "UNUSUAL_AMOUNT", "HIGH_VELOCITY", "SHARED_DEVICE_CLUSTER",
        "IMPOSSIBLE_TRAVEL", "GEO_ANOMALY_REVIEW", "STRUCTURING_PATTERN", "MULE_BENEFICIARY",
    ],
)
search_q = st.sidebar.text_input("Search ID / Name", placeholder="ALT-0002 or CUST-0045")
sort_by = st.sidebar.selectbox("Sort By", ["model_risk_score", "rule_score", "amount", "created_at"])

queue_resp = _api_get(
    "/alerts",
    {
        "status": status_filter,
        "severity": severity_filter,
        "trigger_rule": rule_filter,
        "search": search_q or None,
        "sort_by": sort_by,
        "limit": 100,
    },
)
alerts_list = queue_resp.get("alerts", [])

# Top KPI bar
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Alerts", metrics["total_alerts"])
k2.metric("Open", metrics["by_status"].get("open", 0))
k3.metric("Escalated", metrics["by_status"].get("escalated", 0))
k4.metric("AI Summarized", metrics["summarized_count"])
avg_f = metrics.get("avg_faithfulness_score")
k5.metric("Avg Faithfulness", f"{avg_f:.2f}" if avg_f is not None else "—")

if not alerts_list:
    st.warning("No alerts match your current filters.")
    st.stop()

alert_options = {
    a["alert_id"]: (
        f"{a['alert_id']} · {a['status'].upper()} · "
        f"ML {a['model_risk_score']:.2f} · ${a['amount']:,.0f} · {a['trigger_rule']}"
        if a["model_risk_score"] is not None
        else f"{a['alert_id']} · {a['status'].upper()} · ${a['amount']:,.0f} · {a['trigger_rule']}"
    )
    for a in alerts_list
}
selected_alert_id = st.sidebar.selectbox(
    f"Alerts ({len(alerts_list)})",
    options=list(alert_options.keys()),
    format_func=lambda aid: alert_options[aid],
)

# Fetch full alert detail
detail = _api_get(f"/alerts/{selected_alert_id}")
alert_row = detail["alert"]
ctx = detail["context"]
tx = ctx["transaction"]
cust = ctx["customer_profile"]
vel = ctx["velocity_and_history"]
dev = ctx["device_context"]
ip = ctx["ip_context"]
graph = ctx["graph_context"]
shap_exp = detail["shap_explanation"]
ai_inv = detail["ai_investigation"]
audit_logs = detail["audit_logs"]

# Header banner
st.markdown(
    f"## Alert `{selected_alert_id}` — {tx['currency']} **${tx['amount']:,.2f}** at "
    f"{tx.get('merchant_name') or 'Internal P2P Transfer'}  \n"
    + _badge_html(alert_row["status"], alert_row["status"])
    + _badge_html(f"Severity: {alert_row['severity']}", alert_row["severity"])
    + _badge_html(f"Rule: {alert_row['trigger_rule']}", "neutral"),
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("XGBoost Risk Score", f"{shap_exp['risk_score']:.4f}", delta=shap_exp["risk_band"].upper(), delta_color="inverse")
m2.metric("Rule Engine Score", f"{alert_row['rule_score']:.1f} / 100")
m3.metric("Amount vs Baseline", f"{vel['amount_vs_profile_mean_ratio']:.1f}×", f"avg ${cust['typical_tx_amount_mean']:,.2f}")
faith_score = alert_row.get("faithfulness_score")
m4.metric("Faithfulness Score", f"{faith_score:.2f} / 1.00" if faith_score is not None else "Not generated yet")

tab_summary, tab_shap, tab_graph, tab_audit = st.tabs(
    ["🧠 Investigation Summary", "📊 Risk Factors & SHAP", "🕸️ Linked Entity Graph", "✅ Decision & Audit Trail"]
)

# ---------------------------------------------------------------------------
# Tab 1: Grounded Mini-SAR Investigation Summary
# ---------------------------------------------------------------------------
with tab_summary:
    col_btn, col_info = st.columns([1.4, 3])
    with col_btn:
        if st.button("⚡ Run Grounded AI Investigation", type="primary", use_container_width=True):
            with st.spinner("Aggregating context, computing SHAP, retrieving FAISS policies, and verifying faithfulness..."):
                ai_inv = _api_post(
                    f"/alerts/{selected_alert_id}/investigate",
                    {"analyst": analyst_id},
                )
            st.success("Investigation summary generated and verified!")
            st.rerun()
    with col_info:
        if ai_inv:
            mode = ai_inv.get("generation_mode", "unknown")
            f_passed = ai_inv.get("faithfulness", {}).get("passed", False)
            st.caption(
                f"Mode: `{mode}` · Faithfulness: **{'PASSED' if f_passed else 'FAILED'}** "
                f"(`{ai_inv['faithfulness']['score']:.2f}`)"
                + (f" · Note: `{ai_inv['fallback_reason']}`" if ai_inv.get("fallback_reason") else "")
            )
        else:
            st.info("Click **Run Grounded AI Investigation** to generate a strictly verified mini-SAR summary.")

    if ai_inv:
        summ = ai_inv["summary"]
        faith = ai_inv["faithfulness"]

        st.markdown(
            f'<div class="evidence-card"><b>Executive Summary</b><br>{summ["executive_summary"]}</div>',
            unsafe_allow_html=True,
        )

        rec_col, pol_col = st.columns([1, 2])
        rec_col.markdown(f"**Recommended Action:** {_badge_html(summ['recommended_action'], summ['risk_assessment'])}", unsafe_allow_html=True)
        rec_col.markdown("**Recommended Next Steps:**")
        for step in summ["recommended_next_steps"]:
            rec_col.markdown(f"- {step}")

        pol_col.markdown("**Cited FAISS Policies:**")
        for pc in summ.get("policy_citations", []):
            pol_col.markdown(f"- **`{pc['policy_id']}`** — {pc['title']} *({pc['relevance_note']})*")

        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("#### Key Risk Factors (Evidence-Cited)")
            for item in summ.get("key_risk_factors", []):
                st.markdown(
                    f'<div class="risk-card"><b>[{item["impact"].upper()}]</b> {item["factor"]}'
                    f'<br><small>Ref: <code>{item["evidence_ref"]}</code></small></div>',
                    unsafe_allow_html=True,
                )
        with rc2:
            st.markdown("#### Mitigating Factors")
            if summ.get("mitigating_factors"):
                for item in summ["mitigating_factors"]:
                    st.markdown(
                        f'<div class="mit-card"><b>[{item["impact"].upper()}]</b> {item["factor"]}'
                        f'<br><small>Ref: <code>{item["evidence_ref"]}</code></small></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No mitigating factors identified.")

        st.markdown("**Linked Entity Summary:**")
        st.write(summ["linked_entity_summary"])

        if summ.get("data_limitations"):
            st.markdown("**Data Limitations:**")
            for lim in summ["data_limitations"]:
                st.markdown(f"- {lim}")

        with st.expander("🔍 Faithfulness & Anti-Hallucination Verification Report"):
            st.json(faith)
    else:
        st.markdown("#### Source-Verified Facts (Ready for LLM Synthesis)")
        for fact in ctx.get("evidence_facts", []):
            st.markdown(f"- **`[{fact['source']}]`** {fact['text']}")

# ---------------------------------------------------------------------------
# Tab 2: Risk Factors, SHAP & Multi-Source Context
# ---------------------------------------------------------------------------
with tab_shap:
    st.plotly_chart(render_shap_chart(shap_exp), use_container_width=True)

    c_tx, c_dev, c_ip = st.columns(3)
    with c_tx:
        st.markdown("#### Transaction & Velocity")
        st.write(
            {
                "transaction_id": tx["transaction_id"],
                "timestamp": tx["timestamp"],
                "type / channel": f"{tx['tx_type']} / {tx['channel']}",
                "location": f"{tx['tx_city']}, {tx['tx_country']}",
                "tx_count_1h": vel["tx_count_1h"],
                "tx_count_24h": vel["tx_count_24h"],
                "small_probe_1h": vel["small_probe_tx_count_1h"],
                "structuring_7d": vel["structuring_near_ctr_count_7d"],
                "inbound_p2p_senders_48h": vel["inbound_p2p_unique_senders_48h"],
                "distance_prev_km": vel["distance_from_prev_tx_km"],
                "implied_speed_kmh": vel["implied_speed_kmh"],
                "impossible_travel": bool(vel["is_impossible_travel"]),
            }
        )
    with c_dev:
        st.markdown("#### Device Context")
        st.write(
            {
                "device_id": dev["device_id"],
                "type / os": f"{dev['device_type']} / {dev['os']}",
                "risk_flag": dev["device_risk_flag"],
                "is_emulator": bool(dev["is_emulator"]),
                "is_rooted": bool(dev["is_rooted_or_jailbroken"]),
                "is_primary": bool(dev["is_primary_for_customer"]),
                "prior_tx_by_customer": dev["customer_prior_tx_on_device"],
                "distinct_customers_pit": dev["distinct_customers_on_device"],
            }
        )
    with c_ip:
        st.markdown("#### IP & Customer Context")
        st.write(
            {
                "ip_address": ip["ip_address"],
                "isp": ip["isp"],
                "location": f"{ip['city']}, {ip['country']}",
                "reputation_score": ip["ip_reputation_score"],
                "vpn / tor / datacenter": f"{ip['is_vpn_or_proxy']} / {ip['is_tor']} / {ip['is_datacenter']}",
                "customer": f"{cust['customer_id']} ({cust['full_name']})",
                "segment / kyc": f"{cust['segment']} / {cust['kyc_risk_tier']}",
                "monthly_income": f"${cust['declared_monthly_income']:,.2f}",
            }
        )

    with st.expander("Recent Prior Customer Transactions (Point-in-Time)"):
        recent = vel.get("recent_transactions", [])
        if recent:
            st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
        else:
            st.info("No prior transactions in the trailing 30-day window.")

# ---------------------------------------------------------------------------
# Tab 3: Linked Entity Graph (NetworkX)
# ---------------------------------------------------------------------------
with tab_graph:
    g_m1, g_m2, g_m3, g_m4 = st.columns(4)
    g_m1.metric("Linked Customers", graph["linked_customer_count"])
    g_m2.metric("Shared Devices", graph["shared_device_count"])
    g_m3.metric("Suspicious Share Flag", "YES" if graph["suspicious_shared_device_flag"] else "NO")
    g_m4.metric("Household-Only Share", "YES" if graph["benign_household_only_flag"] else "NO")

    st.plotly_chart(render_entity_graph(graph["subgraph"]), use_container_width=True)

    st.markdown("#### Verified Graph Facts")
    if graph.get("graph_facts"):
        for gf in graph["graph_facts"]:
            st.markdown(f"- {gf}")
    else:
        st.info("No cross-customer device, IP, transfer, or beneficiary linkages detected.")

    gt1, gt2 = st.columns(2)
    with gt1:
        if graph.get("shared_devices"):
            st.markdown("**Shared Devices**")
            st.dataframe(pd.DataFrame(graph["shared_devices"]), use_container_width=True, hide_index=True)
        if graph.get("shared_beneficiaries"):
            st.markdown("**External Beneficiaries**")
            st.dataframe(pd.DataFrame(graph["shared_beneficiaries"]), use_container_width=True, hide_index=True)
    with gt2:
        if graph.get("shared_ips"):
            st.markdown("**Shared IPs**")
            st.dataframe(pd.DataFrame(graph["shared_ips"]), use_container_width=True, hide_index=True)
        if graph.get("inbound_p2p_transfers"):
            st.markdown("**Inbound P2P Transfers**")
            st.dataframe(pd.DataFrame(graph["inbound_p2p_transfers"]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: Analyst Decision & Append-Only Audit Trail
# ---------------------------------------------------------------------------
with tab_audit:
    st.markdown("#### Record Analyst Decision")
    with st.form(f"disposition_form_{selected_alert_id}"):
        note_text = st.text_area(
            "Analyst Notes (required for audit trail)",
            placeholder="Document specific verified evidence reviewed and rationale for disposition...",
            height=110,
        )
        reason = st.selectbox(
            "Resolution Reason (for Approve / Escalate / Close)",
            [
                "suspicious_activity",
                "false_positive_verified",
                "household_share_verified",
                "customer_confirmed_legit",
                "resolved_no_loss",
                "pending_callback",
            ],
        )
        b1, b2, b3, b4 = st.columns(4)
        approve_btn = b1.form_submit_button("✅ Approve (Legit)", use_container_width=True)
        escalate_btn = b2.form_submit_button("🚨 Escalate (SAR/AML)", use_container_width=True)
        close_btn = b3.form_submit_button("🔒 Close Alert", use_container_width=True)
        review_btn = b4.form_submit_button("📝 Mark In Review", use_container_width=True)

        chosen_status = None
        if approve_btn:
            chosen_status = "approved"
        elif escalate_btn:
            chosen_status = "escalated"
        elif close_btn:
            chosen_status = "closed"
        elif review_btn:
            chosen_status = "in_review"

        if chosen_status:
            if len(note_text.strip()) < 3:
                st.error("Please enter at least 3 characters of analyst notes before submitting a decision.")
            else:
                _api_post(
                    f"/alerts/{selected_alert_id}/disposition",
                    {
                        "status": chosen_status,
                        "analyst": analyst_id,
                        "notes": note_text.strip(),
                        "resolution_reason": reason if chosen_status != "in_review" else None,
                    },
                )
                st.success(f"Alert {selected_alert_id} updated to **{chosen_status.upper()}** and logged to audit trail.")
                st.rerun()

    if alert_row.get("analyst_notes"):
        st.markdown("#### Accumulated Analyst Notes")
        st.code(alert_row["analyst_notes"], language=None)

    st.markdown("#### Alert Audit Trail (Immutable)")
    if audit_logs:
        df_audit = pd.DataFrame([
            {
                "Log ID": l["log_id"],
                "Timestamp": l["created_at"],
                "Actor": l["actor"],
                "Action": l["action"],
                "Status Change": f"{l['previous_status'] or '-'} → {l['new_status'] or '-'}",
                "Details": json.dumps(l["details"]),
            }
            for l in audit_logs
        ])
        st.dataframe(df_audit, use_container_width=True, hide_index=True)
    else:
        st.info("No audit records found for this alert.")
