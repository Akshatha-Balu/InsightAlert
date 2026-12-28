-- =============================================================================
-- InsightAlert – SQLite Database Schema
-- Normalized, foreign-key-enforced schema supporting:
--   1. Multi-source transaction, device, IP, and merchant context
--   2. NetworkX entity-linkage graph construction (accounts, devices, IPs, beneficiaries)
--   3. Explainable ML scoring (XGBoost + SHAP) with leak-free ground truth separation
--   4. Grounded RAG policy retrieval & structured investigation summaries
--   5. Append-only, tamper-evident analyst audit trail
-- =============================================================================

PRAGMA foreign_keys = ON;

-- -----------------------------------------------------------------------------
-- 1. Customers
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS customers (
    customer_id              TEXT PRIMARY KEY,
    full_name                TEXT NOT NULL,
    email                    TEXT NOT NULL UNIQUE,
    phone                    TEXT NOT NULL,
    date_of_birth            TEXT NOT NULL,
    segment                  TEXT NOT NULL
                             CHECK (segment IN ('retail', 'affluent', 'small_business', 'student')),
    home_city                TEXT NOT NULL,
    home_state               TEXT NOT NULL,
    home_country             TEXT NOT NULL DEFAULT 'US',
    home_lat                 REAL NOT NULL,
    home_lon                 REAL NOT NULL,
    account_opened_at        TEXT NOT NULL,
    declared_monthly_income  REAL NOT NULL CHECK (declared_monthly_income > 0),
    kyc_risk_tier            TEXT NOT NULL CHECK (kyc_risk_tier IN ('low', 'medium', 'high')),
    account_status           TEXT NOT NULL DEFAULT 'active'
                             CHECK (account_status IN ('active', 'restricted', 'closed')),
    typical_tx_amount_mean   REAL NOT NULL CHECK (typical_tx_amount_mean > 0),
    typical_tx_amount_std    REAL NOT NULL CHECK (typical_tx_amount_std > 0)
);

-- -----------------------------------------------------------------------------
-- 2. Accounts (1-to-many from customers; supports transfer graph edges)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS accounts (
    account_id               TEXT PRIMARY KEY,
    customer_id              TEXT NOT NULL,
    account_type             TEXT NOT NULL
                             CHECK (account_type IN ('checking', 'savings', 'credit_card', 'business_checking')),
    opened_at                TEXT NOT NULL,
    currency                 TEXT NOT NULL DEFAULT 'USD',
    balance                  REAL NOT NULL CHECK (balance >= 0),
    status                   TEXT NOT NULL DEFAULT 'active'
                             CHECK (status IN ('active', 'frozen', 'closed')),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

-- -----------------------------------------------------------------------------
-- 3. Devices
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS devices (
    device_id                TEXT PRIMARY KEY,
    device_fingerprint       TEXT NOT NULL UNIQUE,
    device_type              TEXT NOT NULL CHECK (device_type IN ('mobile', 'desktop', 'tablet')),
    os                       TEXT NOT NULL,
    browser_or_app           TEXT NOT NULL,
    first_seen_at            TEXT NOT NULL,
    last_seen_at             TEXT NOT NULL,
    is_emulator              INTEGER NOT NULL DEFAULT 0 CHECK (is_emulator IN (0, 1)),
    is_rooted_or_jailbroken  INTEGER NOT NULL DEFAULT 0 CHECK (is_rooted_or_jailbroken IN (0, 1)),
    device_risk_flag         TEXT NOT NULL DEFAULT 'none'
                             CHECK (device_risk_flag IN ('none', 'suspicious', 'compromised'))
);

-- -----------------------------------------------------------------------------
-- 4. Customer <-> Device Mapping (supports primary vs new/shared device checks)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS customer_devices (
    customer_id              TEXT NOT NULL,
    device_id                TEXT NOT NULL,
    first_used_at            TEXT NOT NULL,
    last_used_at             TEXT NOT NULL,
    tx_count                 INTEGER NOT NULL DEFAULT 0 CHECK (tx_count >= 0),
    is_primary               INTEGER NOT NULL DEFAULT 0 CHECK (is_primary IN (0, 1)),
    PRIMARY KEY (customer_id, device_id),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE,
    FOREIGN KEY (device_id)   REFERENCES devices(device_id) ON DELETE CASCADE
);

-- -----------------------------------------------------------------------------
-- 5. IP Addresses
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ip_addresses (
    ip_address               TEXT PRIMARY KEY,
    asn                      TEXT NOT NULL,
    isp                      TEXT NOT NULL,
    city                     TEXT NOT NULL,
    state                    TEXT NOT NULL,
    country                  TEXT NOT NULL,
    lat                      REAL NOT NULL,
    lon                      REAL NOT NULL,
    is_vpn_or_proxy          INTEGER NOT NULL DEFAULT 0 CHECK (is_vpn_or_proxy IN (0, 1)),
    is_tor                   INTEGER NOT NULL DEFAULT 0 CHECK (is_tor IN (0, 1)),
    is_datacenter            INTEGER NOT NULL DEFAULT 0 CHECK (is_datacenter IN (0, 1)),
    ip_reputation_score      REAL NOT NULL CHECK (ip_reputation_score BETWEEN 0.0 AND 1.0),
    first_seen_at            TEXT NOT NULL,
    last_seen_at             TEXT NOT NULL
);

-- -----------------------------------------------------------------------------
-- 6. Merchants
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS merchants (
    merchant_id              TEXT PRIMARY KEY,
    merchant_name            TEXT NOT NULL,
    category                 TEXT NOT NULL,
    mcc_code                 TEXT NOT NULL,
    city                     TEXT NOT NULL,
    country                  TEXT NOT NULL,
    risk_tier                TEXT NOT NULL CHECK (risk_tier IN ('low', 'medium', 'high'))
);

-- -----------------------------------------------------------------------------
-- 7. Transactions
-- Note: `is_fraud` and `fraud_pattern` are strictly ground-truth labels for ML
-- training/evaluation. They MUST NOT be exposed as inference features or LLM input.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id           TEXT PRIMARY KEY,
    account_id               TEXT NOT NULL,
    customer_id              TEXT NOT NULL,
    merchant_id              TEXT,
    device_id                TEXT NOT NULL,
    ip_address               TEXT NOT NULL,
    timestamp                TEXT NOT NULL,
    amount                   REAL NOT NULL CHECK (amount > 0),
    currency                 TEXT NOT NULL DEFAULT 'USD',
    tx_type                  TEXT NOT NULL
                             CHECK (tx_type IN ('card_present', 'card_not_present', 'wire_transfer',
                                                'ach', 'p2p_transfer', 'atm_withdrawal')),
    channel                  TEXT NOT NULL
                             CHECK (channel IN ('mobile_app', 'web', 'pos', 'atm', 'api')),
    tx_city                  TEXT NOT NULL,
    tx_state                 TEXT NOT NULL,
    tx_country               TEXT NOT NULL,
    tx_lat                   REAL NOT NULL,
    tx_lon                   REAL NOT NULL,
    card_entry_mode          TEXT NOT NULL
                             CHECK (card_entry_mode IN ('chip', 'contactless', 'manual_online',
                                                        'saved_token', 'bank_rail')),
    is_international         INTEGER NOT NULL DEFAULT 0 CHECK (is_international IN (0, 1)),
    status                   TEXT NOT NULL DEFAULT 'completed'
                             CHECK (status IN ('completed', 'pending', 'declined', 'reversed')),
    counterparty_account_id  TEXT,
    counterparty_external_id TEXT,
    is_fraud                 INTEGER NOT NULL DEFAULT 0 CHECK (is_fraud IN (0, 1)),
    fraud_pattern            TEXT,
    FOREIGN KEY (account_id)              REFERENCES accounts(account_id),
    FOREIGN KEY (customer_id)             REFERENCES customers(customer_id),
    FOREIGN KEY (merchant_id)             REFERENCES merchants(merchant_id),
    FOREIGN KEY (device_id)               REFERENCES devices(device_id),
    FOREIGN KEY (ip_address)              REFERENCES ip_addresses(ip_address),
    FOREIGN KEY (counterparty_account_id) REFERENCES accounts(account_id)
);

-- -----------------------------------------------------------------------------
-- 8. Explicit Account / Entity Links (materialized edges for NetworkX graph)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS account_links (
    link_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type              TEXT NOT NULL
                             CHECK (source_type IN ('customer', 'account', 'device', 'ip', 'beneficiary')),
    source_id                TEXT NOT NULL,
    target_type              TEXT NOT NULL
                             CHECK (target_type IN ('customer', 'account', 'device', 'ip', 'beneficiary')),
    target_id                TEXT NOT NULL,
    link_type                TEXT NOT NULL
                             CHECK (link_type IN ('owns_account', 'used_device', 'used_ip',
                                                  'shared_device', 'shared_ip', 'shared_phone',
                                                  'shared_address', 'sent_funds_to',
                                                  'shared_beneficiary')),
    weight                   REAL NOT NULL DEFAULT 1.0 CHECK (weight > 0),
    first_observed_at        TEXT NOT NULL,
    last_observed_at         TEXT NOT NULL,
    evidence_note            TEXT,
    UNIQUE (source_type, source_id, target_type, target_id, link_type)
);

-- -----------------------------------------------------------------------------
-- 9. Alerts
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS alerts (
    alert_id                 TEXT PRIMARY KEY,
    transaction_id           TEXT NOT NULL UNIQUE,
    customer_id              TEXT NOT NULL,
    account_id               TEXT NOT NULL,
    created_at               TEXT NOT NULL,
    trigger_rule             TEXT NOT NULL,
    secondary_triggers       TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    severity                 TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    rule_score               REAL NOT NULL CHECK (rule_score BETWEEN 0 AND 100),
    model_risk_score         REAL CHECK (model_risk_score IS NULL OR model_risk_score BETWEEN 0.0 AND 1.0),
    model_version            TEXT,
    status                   TEXT NOT NULL DEFAULT 'open'
                             CHECK (status IN ('open', 'in_review', 'approved', 'escalated', 'closed')),
    assigned_analyst         TEXT,
    analyst_notes            TEXT,
    resolution_reason        TEXT,
    resolved_at              TEXT,
    ai_summary_json          TEXT,                         -- Structured mini-SAR JSON (Phase 5)
    faithfulness_score       REAL CHECK (faithfulness_score IS NULL OR faithfulness_score BETWEEN 0.0 AND 1.0),
    FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id),
    FOREIGN KEY (customer_id)    REFERENCES customers(customer_id),
    FOREIGN KEY (account_id)     REFERENCES accounts(account_id)
);

-- -----------------------------------------------------------------------------
-- 10. Append-Only Audit Logs
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_logs (
    log_id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id                 TEXT,
    actor                    TEXT NOT NULL,
    action                   TEXT NOT NULL,
    previous_status          TEXT,
    new_status               TEXT,
    details_json             TEXT NOT NULL DEFAULT '{}',
    created_at               TEXT NOT NULL,
    FOREIGN KEY (alert_id) REFERENCES alerts(alert_id)
);

-- Enforce immutability of audit trail at the database level
CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update
BEFORE UPDATE ON audit_logs
BEGIN
    SELECT RAISE(ABORT, 'audit_logs is append-only: updates are prohibited');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete
BEFORE DELETE ON audit_logs
BEGIN
    SELECT RAISE(ABORT, 'audit_logs is append-only: deletes are prohibited');
END;

-- -----------------------------------------------------------------------------
-- 11. Investigation Policies & Typology Reference (source corpus for FAISS RAG)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS investigation_policies (
    policy_id                TEXT PRIMARY KEY,
    title                    TEXT NOT NULL,
    category                 TEXT NOT NULL,
    content                  TEXT NOT NULL,
    risk_indicators_json     TEXT NOT NULL DEFAULT '[]',
    recommended_actions_json TEXT NOT NULL DEFAULT '[]',
    updated_at               TEXT NOT NULL
);

-- -----------------------------------------------------------------------------
-- Performance Indexes
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_accounts_customer
    ON accounts(customer_id);

CREATE INDEX IF NOT EXISTS idx_customer_devices_device
    ON customer_devices(device_id);

CREATE INDEX IF NOT EXISTS idx_tx_customer_time
    ON transactions(customer_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_tx_account_time
    ON transactions(account_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_tx_device_time
    ON transactions(device_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_tx_ip_time
    ON transactions(ip_address, timestamp);

CREATE INDEX IF NOT EXISTS idx_tx_counterparty_acct
    ON transactions(counterparty_account_id)
    WHERE counterparty_account_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_tx_counterparty_ext
    ON transactions(counterparty_external_id)
    WHERE counterparty_external_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_tx_merchant
    ON transactions(merchant_id);

CREATE INDEX IF NOT EXISTS idx_links_source
    ON account_links(source_type, source_id);

CREATE INDEX IF NOT EXISTS idx_links_target
    ON account_links(target_type, target_id);

CREATE INDEX IF NOT EXISTS idx_alerts_status_severity
    ON alerts(status, severity, created_at);

CREATE INDEX IF NOT EXISTS idx_alerts_customer
    ON alerts(customer_id);

CREATE INDEX IF NOT EXISTS idx_audit_alert_time
    ON audit_logs(alert_id, created_at);

-- -----------------------------------------------------------------------------
-- Analytical Views
-- -----------------------------------------------------------------------------
CREATE VIEW IF NOT EXISTS v_alert_overview AS
SELECT
    a.alert_id,
    a.status,
    a.severity,
    a.trigger_rule,
    a.secondary_triggers,
    a.rule_score,
    a.model_risk_score,
    a.faithfulness_score,
    a.assigned_analyst,
    a.created_at AS alert_created_at,
    t.transaction_id,
    t.timestamp AS tx_timestamp,
    t.amount,
    t.currency,
    t.tx_type,
    t.channel,
    t.tx_city,
    t.tx_country,
    t.is_international,
    t.counterparty_account_id,
    t.counterparty_external_id,
    c.customer_id,
    c.full_name AS customer_name,
    c.segment AS customer_segment,
    c.kyc_risk_tier,
    c.home_city,
    c.home_country,
    c.declared_monthly_income,
    c.typical_tx_amount_mean,
    ac.account_id,
    ac.account_type,
    d.device_id,
    d.device_type,
    d.os,
    d.is_emulator,
    d.is_rooted_or_jailbroken,
    d.device_risk_flag,
    ip.ip_address,
    ip.isp,
    ip.city AS ip_city,
    ip.country AS ip_country,
    ip.is_vpn_or_proxy,
    ip.is_tor,
    ip.is_datacenter,
    ip.ip_reputation_score,
    m.merchant_name,
    m.category AS merchant_category,
    m.risk_tier AS merchant_risk_tier
FROM alerts a
JOIN transactions t  ON t.transaction_id = a.transaction_id
JOIN customers c     ON c.customer_id = a.customer_id
JOIN accounts ac     ON ac.account_id = a.account_id
JOIN devices d       ON d.device_id = t.device_id
JOIN ip_addresses ip ON ip.ip_address = t.ip_address
LEFT JOIN merchants m ON m.merchant_id = t.merchant_id;

CREATE VIEW IF NOT EXISTS v_shared_devices AS
SELECT
    cd.device_id,
    d.device_type,
    d.os,
    d.is_emulator,
    d.is_rooted_or_jailbroken,
    d.device_risk_flag,
    COUNT(DISTINCT cd.customer_id) AS linked_customer_count,
    GROUP_CONCAT(DISTINCT cd.customer_id) AS customer_ids,
    SUM(cd.tx_count) AS total_tx_count
FROM customer_devices cd
JOIN devices d ON d.device_id = cd.device_id
GROUP BY cd.device_id
HAVING COUNT(DISTINCT cd.customer_id) > 1;

CREATE VIEW IF NOT EXISTS v_shared_ips AS
SELECT
    t.ip_address,
    ip.isp,
    ip.city,
    ip.country,
    ip.is_vpn_or_proxy,
    ip.is_tor,
    ip.is_datacenter,
    ip.ip_reputation_score,
    COUNT(DISTINCT t.customer_id) AS linked_customer_count,
    GROUP_CONCAT(DISTINCT t.customer_id) AS customer_ids,
    COUNT(t.transaction_id) AS total_tx_count
FROM transactions t
JOIN ip_addresses ip ON ip.ip_address = t.ip_address
GROUP BY t.ip_address
HAVING COUNT(DISTINCT t.customer_id) > 1;
