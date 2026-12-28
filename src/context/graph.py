"""NetworkX entity-linkage graph builder and ego-subgraph analyzer.

Builds a heterogeneous, leak-free graph directly from SQLite tables:
  Nodes: customer, account, device, ip, beneficiary
  Edges: owns_account, used_device, used_ip, shared_address,
         sent_funds_to, sent_to_beneficiary

Never reads or attaches ground-truth labels (`is_fraud`, `fraud_pattern`).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from src.data.db import get_connection


def _nid(node_type: str, raw_id: str) -> str:
    return f"{node_type}:{raw_id}"


class EntityGraphBuilder:
    """Constructs and queries the InsightAlert heterogeneous entity graph."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = db_path
        self.graph: nx.MultiGraph = nx.MultiGraph()
        self.household_pairs: set[tuple[str, str]] = set()
        self._load()

    def _add_node(self, node_type: str, raw_id: str, **attrs: Any) -> str:
        node_key = _nid(node_type, raw_id)
        if not self.graph.has_node(node_key):
            attrs.setdefault("label", raw_id)
            self.graph.add_node(
                node_key,
                node_type=node_type,
                entity_id=raw_id,
                **attrs,
            )
        return node_key

    def _load(self) -> None:
        conn = get_connection(self.db_path)
        try:
            # 1. Customers
            for r in conn.execute(
                """
                SELECT customer_id, full_name, segment, home_city, home_state,
                       home_country, kyc_risk_tier, account_status
                FROM customers
                """
            ).fetchall():
                self._add_node(
                    "customer",
                    r["customer_id"],
                    label=f"{r['customer_id']} ({r['full_name']})",
                    full_name=r["full_name"],
                    segment=r["segment"],
                    home_city=r["home_city"],
                    home_state=r["home_state"],
                    home_country=r["home_country"],
                    kyc_risk_tier=r["kyc_risk_tier"],
                    account_status=r["account_status"],
                )

            # 2. Accounts + owns_account edges
            for r in conn.execute(
                "SELECT account_id, customer_id, account_type, status, balance FROM accounts"
            ).fetchall():
                c_key = _nid("customer", r["customer_id"])
                a_key = self._add_node(
                    "account",
                    r["account_id"],
                    account_type=r["account_type"],
                    status=r["status"],
                    owner_customer_id=r["customer_id"],
                )
                self.graph.add_edge(
                    c_key,
                    a_key,
                    edge_type="owns_account",
                    weight=1.0,
                )

            # 3. Devices + used_device edges (from reconciled customer_devices)
            for r in conn.execute(
                """
                SELECT device_id, device_type, os, is_emulator,
                       is_rooted_or_jailbroken, device_risk_flag
                FROM devices
                """
            ).fetchall():
                self._add_node(
                    "device",
                    r["device_id"],
                    device_type=r["device_type"],
                    os=r["os"],
                    is_emulator=int(r["is_emulator"]),
                    is_rooted_or_jailbroken=int(r["is_rooted_or_jailbroken"]),
                    device_risk_flag=r["device_risk_flag"],
                )

            for r in conn.execute(
                """
                SELECT customer_id, device_id, tx_count, is_primary, first_used_at, last_used_at
                FROM customer_devices
                """
            ).fetchall():
                self.graph.add_edge(
                    _nid("customer", r["customer_id"]),
                    _nid("device", r["device_id"]),
                    edge_type="used_device",
                    weight=float(r["tx_count"]),
                    tx_count=int(r["tx_count"]),
                    is_primary=int(r["is_primary"]),
                    first_used_at=r["first_used_at"],
                    last_used_at=r["last_used_at"],
                )

            # 4. IP addresses + used_ip edges (aggregated from transactions, no labels!)
            for r in conn.execute(
                """
                SELECT ip_address, isp, city, country, is_vpn_or_proxy,
                       is_tor, is_datacenter, ip_reputation_score
                FROM ip_addresses
                """
            ).fetchall():
                self._add_node(
                    "ip",
                    r["ip_address"],
                    isp=r["isp"],
                    city=r["city"],
                    country=r["country"],
                    is_vpn_or_proxy=int(r["is_vpn_or_proxy"]),
                    is_tor=int(r["is_tor"]),
                    is_datacenter=int(r["is_datacenter"]),
                    ip_reputation_score=float(r["ip_reputation_score"]),
                )

            for r in conn.execute(
                """
                SELECT customer_id, ip_address, COUNT(*) AS tx_count,
                       MIN(timestamp) AS first_used_at, MAX(timestamp) AS last_used_at
                FROM transactions
                GROUP BY customer_id, ip_address
                """
            ).fetchall():
                self.graph.add_edge(
                    _nid("customer", r["customer_id"]),
                    _nid("ip", r["ip_address"]),
                    edge_type="used_ip",
                    weight=float(r["tx_count"]),
                    tx_count=int(r["tx_count"]),
                    first_used_at=r["first_used_at"],
                    last_used_at=r["last_used_at"],
                )

            # 5. Internal P2P transfers (account -> account)
            for r in conn.execute(
                """
                SELECT account_id, counterparty_account_id,
                       COUNT(*) AS tx_count, SUM(amount) AS total_amount,
                       MIN(timestamp) AS first_seen_at, MAX(timestamp) AS last_seen_at
                FROM transactions
                WHERE counterparty_account_id IS NOT NULL
                GROUP BY account_id, counterparty_account_id
                """
            ).fetchall():
                self.graph.add_edge(
                    _nid("account", r["account_id"]),
                    _nid("account", r["counterparty_account_id"]),
                    edge_type="sent_funds_to",
                    direction="outbound_from_source",
                    source_account_id=r["account_id"],
                    target_account_id=r["counterparty_account_id"],
                    weight=float(r["tx_count"]),
                    tx_count=int(r["tx_count"]),
                    total_amount=round(float(r["total_amount"]), 2),
                    first_seen_at=r["first_seen_at"],
                    last_seen_at=r["last_seen_at"],
                )

            # 6. External beneficiaries (account -> beneficiary)
            for r in conn.execute(
                """
                SELECT account_id, counterparty_external_id,
                       COUNT(*) AS tx_count, SUM(amount) AS total_amount,
                       MIN(timestamp) AS first_seen_at, MAX(timestamp) AS last_seen_at
                FROM transactions
                WHERE counterparty_external_id IS NOT NULL
                GROUP BY account_id, counterparty_external_id
                """
            ).fetchall():
                b_key = self._add_node("beneficiary", r["counterparty_external_id"])
                self.graph.add_edge(
                    _nid("account", r["account_id"]),
                    b_key,
                    edge_type="sent_to_beneficiary",
                    weight=float(r["tx_count"]),
                    tx_count=int(r["tx_count"]),
                    total_amount=round(float(r["total_amount"]), 2),
                    first_seen_at=r["first_seen_at"],
                    last_seen_at=r["last_seen_at"],
                )

            # 7. Verified household links (from account_links)
            for r in conn.execute(
                """
                SELECT source_id, target_id, evidence_note
                FROM account_links
                WHERE link_type = 'shared_address'
                """
            ).fetchall():
                c1, c2 = r["source_id"], r["target_id"]
                pair = (min(c1, c2), max(c1, c2))
                self.household_pairs.add(pair)
                self.graph.add_edge(
                    _nid("customer", c1),
                    _nid("customer", c2),
                    edge_type="shared_address",
                    weight=1.0,
                    evidence_note=r["evidence_note"],
                )
        finally:
            conn.close()

    def is_household_pair(self, cust_a: str, cust_b: str) -> bool:
        return (min(cust_a, cust_b), max(cust_a, cust_b)) in self.household_pairs

    def _neighbors_by_type(self, node_key: str, target_type: str) -> list[str]:
        if not self.graph.has_node(node_key):
            return []
        return sorted(
            n for n in self.graph.neighbors(node_key)
            if self.graph.nodes[n].get("node_type") == target_type
        )

    def get_ego_context(
        self,
        customer_id: str,
        *,
        account_id: str | None = None,
        alert_device_id: str | None = None,
        alert_ip: str | None = None,
        alert_beneficiary: str | None = None,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        """Compute verified graph-linkage signals and UI-ready subgraph JSON."""
        c_key = _nid("customer", customer_id)
        if not self.graph.has_node(c_key):
            return {"error": f"Customer {customer_id} not found in entity graph."}

        # Seed ego subgraph from the focal customer (and explicit alert entities)
        seed_nodes = {c_key}
        for ntype, raw_id in (
            ("account", account_id),
            ("device", alert_device_id),
            ("ip", alert_ip),
            ("beneficiary", alert_beneficiary),
        ):
            if raw_id:
                k = _nid(ntype, raw_id)
                if self.graph.has_node(k):
                    seed_nodes.add(k)

        # Keep subgraph bounded & interpretable (exclude pure hub bloat? Our dataset is crisp,
        # so 2 hops around the customer + entities stays very compact!)
        visited = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(max_hops):
            next_frontier: set[str] = set()
            for node in frontier:
                for nbr in self.graph.neighbors(node):
                    if nbr not in visited:
                        visited.add(nbr)
                        next_frontier.add(nbr)
            frontier = next_frontier

        subgraph = self.graph.subgraph(visited)

        # 1. Shared devices (all devices used by this customer)
        shared_devices: list[dict[str, Any]] = []
        suspicious_shared_device = False
        benign_household_device = False
        for d_key in self._neighbors_by_type(c_key, "device"):
            d_data = self.graph.nodes[d_key]
            other_customers = [
                self.graph.nodes[n]["entity_id"]
                for n in self._neighbors_by_type(d_key, "customer")
                if n != c_key
            ]
            if not other_customers:
                continue
            household_matches = [oc for oc in other_customers if self.is_household_pair(customer_id, oc)]
            unrelated_matches = [oc for oc in other_customers if not self.is_household_pair(customer_id, oc)]
            if unrelated_matches or d_data.get("device_risk_flag") != "none" or d_data.get("is_rooted_or_jailbroken") or d_data.get("is_emulator"):
                suspicious_shared_device = True
            elif household_matches:
                benign_household_device = True
            shared_devices.append({
                "device_id": d_data["entity_id"],
                "is_alert_device": d_data["entity_id"] == alert_device_id,
                "device_type": d_data.get("device_type"),
                "os": d_data.get("os"),
                "is_emulator": d_data.get("is_emulator", 0),
                "is_rooted_or_jailbroken": d_data.get("is_rooted_or_jailbroken", 0),
                "device_risk_flag": d_data.get("device_risk_flag", "none"),
                "linked_customers": other_customers,
                "household_matched_customers": household_matches,
                "unrelated_customers": unrelated_matches,
                "linked_customer_count": len(other_customers) + 1,
            })

        # 2. Shared IPs
        shared_ips: list[dict[str, Any]] = []
        suspicious_shared_ip = False
        for ip_key in self._neighbors_by_type(c_key, "ip"):
            ip_data = self.graph.nodes[ip_key]
            other_customers = [
                self.graph.nodes[n]["entity_id"]
                for n in self._neighbors_by_type(ip_key, "customer")
                if n != c_key
            ]
            if not other_customers:
                continue
            household_matches = [oc for oc in other_customers if self.is_household_pair(customer_id, oc)]
            unrelated_matches = [oc for oc in other_customers if not self.is_household_pair(customer_id, oc)]
            if unrelated_matches or ip_data.get("is_vpn_or_proxy") or ip_data.get("is_tor") or ip_data.get("is_datacenter"):
                suspicious_shared_ip = True
            shared_ips.append({
                "ip_address": ip_data["entity_id"],
                "is_alert_ip": ip_data["entity_id"] == alert_ip,
                "isp": ip_data.get("isp"),
                "city": ip_data.get("city"),
                "country": ip_data.get("country"),
                "is_vpn_or_proxy": ip_data.get("is_vpn_or_proxy", 0),
                "is_tor": ip_data.get("is_tor", 0),
                "is_datacenter": ip_data.get("is_datacenter", 0),
                "ip_reputation_score": ip_data.get("ip_reputation_score", 0.0),
                "linked_customers": other_customers,
                "household_matched_customers": household_matches,
                "unrelated_customers": unrelated_matches,
            })

        # 3. Account-level P2P transfers & external beneficiaries
        acct_keys = self._neighbors_by_type(c_key, "account")
        inbound_transfers: list[dict[str, Any]] = []
        outbound_transfers: list[dict[str, Any]] = []
        shared_beneficiaries: list[dict[str, Any]] = []
        seen_beneficiaries: set[str] = set()

        for a_key in acct_keys:
            a_id = self.graph.nodes[a_key]["entity_id"]
            for nbr, edge_dict in self.graph[a_key].items():
                nbr_data = self.graph.nodes[nbr]
                for edata in edge_dict.values():
                    etype = edata.get("edge_type")
                    if etype == "sent_funds_to":
                        src_acct = edata["source_account_id"]
                        dst_acct = edata["target_account_id"]
                        if dst_acct == a_id:
                            sender_cid = self.graph.nodes[_nid("account", src_acct)].get("owner_customer_id")
                            inbound_transfers.append({
                                "from_account_id": src_acct,
                                "from_customer_id": sender_cid,
                                "to_account_id": dst_acct,
                                "tx_count": edata["tx_count"],
                                "total_amount": edata["total_amount"],
                                "first_seen_at": edata["first_seen_at"],
                                "last_seen_at": edata["last_seen_at"],
                            })
                        elif src_acct == a_id:
                            recv_cid = self.graph.nodes[_nid("account", dst_acct)].get("owner_customer_id")
                            outbound_transfers.append({
                                "from_account_id": src_acct,
                                "to_account_id": dst_acct,
                                "to_customer_id": recv_cid,
                                "tx_count": edata["tx_count"],
                                "total_amount": edata["total_amount"],
                                "first_seen_at": edata["first_seen_at"],
                                "last_seen_at": edata["last_seen_at"],
                            })
                    elif etype == "sent_to_beneficiary" and nbr_data["entity_id"] not in seen_beneficiaries:
                        ben_id = nbr_data["entity_id"]
                        seen_beneficiaries.add(ben_id)
                        other_accts = [
                            n for n in self._neighbors_by_type(nbr, "account")
                            if n != a_key
                        ]
                        other_custs = sorted({
                            self.graph.nodes[oa]["owner_customer_id"]
                            for oa in other_accts
                            if self.graph.nodes[oa].get("owner_customer_id") not in (None, customer_id)
                        })
                        shared_beneficiaries.append({
                            "beneficiary_id": ben_id,
                            "is_alert_beneficiary": ben_id == alert_beneficiary,
                            "customer_tx_count": edata["tx_count"],
                            "customer_total_amount": edata["total_amount"],
                            "other_linked_customers": other_custs,
                            "linked_customer_count": len(other_custs) + 1,
                        })

        # 4. Aggregate linked customer set (direct + 2-hop via shared dev/ip/beneficiary/transfer)
        linked_cust_ids = sorted({
            self.graph.nodes[n]["entity_id"]
            for n in subgraph.nodes
            if self.graph.nodes[n].get("node_type") == "customer" and n != c_key
        })

        # Verified human-readable facts for UI & LLM grounding
        facts: list[str] = []
        for sd in shared_devices:
            if sd["unrelated_customers"]:
                facts.append(
                    f"Device {sd['device_id']} (risk_flag={sd['device_risk_flag']}, "
                    f"rooted={sd['is_rooted_or_jailbroken']}, emulator={sd['is_emulator']}) "
                    f"is shared across {sd['linked_customer_count']} unrelated customers: "
                    f"{customer_id}, {', '.join(sd['unrelated_customers'])}."
                )
            elif sd["household_matched_customers"]:
                facts.append(
                    f"Device {sd['device_id']} (risk_flag={sd['device_risk_flag']}) is shared "
                    f"with verified household member(s): {', '.join(sd['household_matched_customers'])} "
                    f"(matching residential address link)."
                )
        for si in shared_ips:
            if si["unrelated_customers"]:
                facts.append(
                    f"IP {si['ip_address']} (vpn={si['is_vpn_or_proxy']}, tor={si['is_tor']}, "
                    f"datacenter={si['is_datacenter']}, rep={si['ip_reputation_score']}) is shared "
                    f"with unrelated customer(s): {', '.join(si['unrelated_customers'])}."
                )
        for sb in shared_beneficiaries:
            if sb["other_linked_customers"]:
                facts.append(
                    f"External beneficiary {sb['beneficiary_id']} received funds from "
                    f"{sb['linked_customer_count']} distinct customers: {customer_id}, "
                    f"{', '.join(sb['other_linked_customers'])}."
                )
        if inbound_transfers:
            total_in = sum(t["total_amount"] for t in inbound_transfers)
            senders = sorted({t["from_customer_id"] for t in inbound_transfers if t["from_customer_id"]})
            facts.append(
                f"Account received {len(inbound_transfers)} internal P2P transfer stream(s) "
                f"totaling ${total_in:,.2f} from: {', '.join(senders)}."
            )
        if outbound_transfers:
            total_out = sum(t["total_amount"] for t in outbound_transfers)
            receivers = sorted({t["to_customer_id"] for t in outbound_transfers if t["to_customer_id"]})
            facts.append(
                f"Account sent {len(outbound_transfers)} internal P2P transfer stream(s) "
                f"totaling ${total_out:,.2f} to: {', '.join(receivers)}."
            )

        # Build compact, JSON-serializable subgraph payload for Streamlit visualization
        # Cap at 60 nodes max for crisp interactive rendering
        export_nodes = list(subgraph.nodes)[:60]
        export_sub = subgraph.subgraph(export_nodes)
        nodes_payload = [
            {
                "id": n,
                "entity_id": export_sub.nodes[n].get("entity_id"),
                "node_type": export_sub.nodes[n].get("node_type"),
                "label": export_sub.nodes[n].get("label", n),
                "is_focal": n in seed_nodes,
                "risk_flag": (
                    export_sub.nodes[n].get("device_risk_flag")
                    if export_sub.nodes[n].get("node_type") == "device"
                    else export_sub.nodes[n].get("kyc_risk_tier")
                ),
            }
            for n in export_sub.nodes
        ]
        edges_payload = []
        for u, v, edata in export_sub.edges(data=True):
            edges_payload.append({
                "source": u,
                "target": v,
                "edge_type": edata.get("edge_type"),
                "weight": edata.get("weight", 1.0),
                "total_amount": edata.get("total_amount"),
            })

        return {
            "focal_customer_id": customer_id,
            "connected_component_size": int(subgraph.number_of_nodes()),
            "linked_customer_ids": linked_cust_ids,
            "linked_customer_count": len(linked_cust_ids),
            "shared_device_count": len(shared_devices),
            "shared_ip_count": len(shared_ips),
            "shared_beneficiary_count": sum(1 for b in shared_beneficiaries if b["other_linked_customers"]),
            "unrelated_shared_device_customers": sorted({
                c for sd in shared_devices for c in sd["unrelated_customers"]
            }),
            "household_linked_customers": sorted({
                c for sd in shared_devices for c in sd["household_matched_customers"]
            } | {
                c for si in shared_ips for c in si["household_matched_customers"]
            }),
            "suspicious_shared_device_flag": int(suspicious_shared_device),
            "benign_household_only_flag": int(benign_household_device and not suspicious_shared_device),
            "suspicious_shared_ip_flag": int(suspicious_shared_ip),
            "shared_devices": shared_devices,
            "shared_ips": shared_ips,
            "shared_beneficiaries": shared_beneficiaries,
            "inbound_p2p_transfers": inbound_transfers,
            "outbound_p2p_transfers": outbound_transfers,
            "graph_facts": facts,
            "subgraph": {
                "nodes": nodes_payload,
                "edges": edges_payload,
            },
        }
