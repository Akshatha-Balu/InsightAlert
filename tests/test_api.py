"""Integration tests for the InsightAlert FastAPI backend and audit trail."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_metrics_and_policies() -> None:
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["alerts"] >= 50
        assert h_json["faiss_policies"] == 8

        m = client.get("/metrics")
        assert m.status_code == 200
        assert m.json()["total_alerts"] == h_json["alerts"]

        p = client.get("/policies")
        assert p.status_code == 200
        assert p.json()["count"] == 8


def test_alert_listing_detail_and_graph() -> None:
    with TestClient(app) as client:
        res = client.get("/alerts", params={"limit": 5})
        assert res.status_code == 200
        alerts = res.json()["alerts"]
        assert len(alerts) == 5

        aid = alerts[0]["alert_id"]
        det = client.get(f"/alerts/{aid}")
        assert det.status_code == 200
        body = det.json()
        assert body["alert"]["alert_id"] == aid
        assert body["shap_explanation"] is not None
        assert "graph_context" in body["context"]

        grp = client.get(f"/alerts/{aid}/graph")
        assert grp.status_code == 200
        assert "subgraph" in grp.json()["graph_context"]

        missing = client.get("/alerts/ALT-999999")
        assert missing.status_code == 404


def test_investigate_and_disposition_audit_logging() -> None:
    with TestClient(app) as client:
        # Pick an open alert to avoid mutating pre-seeded states unnecessarily
        alerts = client.get("/alerts", params={"status": "open", "limit": 1}).json()["alerts"]
        assert len(alerts) == 1
        aid = alerts[0]["alert_id"]

        inv = client.post(f"/alerts/{aid}/investigate", json={"analyst": "analyst:pytest"})
        assert inv.status_code == 200
        inv_json = inv.json()
        assert inv_json["faithfulness"]["passed"] is True

        note_res = client.post(
            f"/alerts/{aid}/notes",
            json={"analyst": "analyst:pytest", "note": "Verified device ID during automated API test."},
        )
        assert note_res.status_code == 200

        disp_res = client.post(
            f"/alerts/{aid}/disposition",
            json={
                "status": "in_review",
                "analyst": "analyst:pytest",
                "notes": "Moving to in_review via API integration test.",
            },
        )
        assert disp_res.status_code == 200
        assert disp_res.json()["new_status"] == "in_review"

        logs = client.get("/audit-logs", params={"alert_id": aid}).json()["audit_logs"]
        actions = {l["action"] for l in logs}
        assert "SUMMARY_GENERATED" in actions
        assert "FAITHFULNESS_CHECK" in actions
        assert "NOTE_ADDED" in actions
        assert "ALERT_IN_REVIEW" in actions
