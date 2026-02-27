-- ============================================================
--  CUSTOMER CHURN ANALYSIS — SQL QUERIES
--  Compatible with: PostgreSQL / MySQL / SQLite / BigQuery
--  Dataset table name: customer_churn
--  Notes: For BigQuery replace ROUND() with ROUND(x,2)
--         For MySQL replace FILTER (WHERE ...) with CASE WHEN
-- ============================================================


-- ============================================================
-- SECTION 0: TABLE SETUP & DATA IMPORT (Optional)
-- ============================================================

-- Create table (PostgreSQL syntax)
CREATE TABLE IF NOT EXISTS customer_churn (
    customer_id          VARCHAR(20)    PRIMARY KEY,
    gender               VARCHAR(10),
    senior_citizen       SMALLINT,        -- 0 or 1
    partner              VARCHAR(5),
    dependents           VARCHAR(5),
    tenure               SMALLINT,
    phone_service        VARCHAR(5),
    multiple_lines       VARCHAR(20),
    internet_service     VARCHAR(20),
    online_security      VARCHAR(20),
    online_backup        VARCHAR(20),
    device_protection    VARCHAR(20),
    tech_support         VARCHAR(20),
    streaming_tv         VARCHAR(20),
    streaming_movies     VARCHAR(20),
    contract             VARCHAR(20),
    paperless_billing    VARCHAR(5),
    payment_method       VARCHAR(40),
    monthly_charges      DECIMAL(8,2),
    total_charges        DECIMAL(12,2),
    clv                  DECIMAL(12,2),
    csat_score           SMALLINT,
    support_tickets      SMALLINT,
    monthly_gb_download  DECIMAL(8,1),
    churn                VARCHAR(5)
);

-- Bulk load from CSV (PostgreSQL)
-- COPY customer_churn FROM '/path/to/customer_churn_dataset.csv'
-- DELIMITER ',' CSV HEADER;


-- ============================================================
-- SECTION 1: DATA QUALITY CHECKS
-- ============================================================

-- 1.1 Row count and basic stats
SELECT
    COUNT(*)                          AS total_rows,
    COUNT(DISTINCT customer_id)       AS unique_customers,
    COUNT(*)  FILTER (WHERE churn = 'Yes') AS churned_count,
    COUNT(*)  FILTER (WHERE churn = 'No')  AS retained_count,
    ROUND(100.0 * COUNT(*) FILTER (WHERE churn = 'Yes') / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn;


-- 1.2 Check for NULLs in every column
SELECT
    COUNT(*) - COUNT(customer_id)         AS null_customer_id,
    COUNT(*) - COUNT(gender)              AS null_gender,
    COUNT(*) - COUNT(senior_citizen)      AS null_senior_citizen,
    COUNT(*) - COUNT(tenure)              AS null_tenure,
    COUNT(*) - COUNT(monthly_charges)     AS null_monthly_charges,
    COUNT(*) - COUNT(total_charges)       AS null_total_charges,
    COUNT(*) - COUNT(churn)               AS null_churn,
    COUNT(*) - COUNT(clv)                 AS null_clv,
    COUNT(*) - COUNT(csat_score)          AS null_csat,
    COUNT(*) - COUNT(support_tickets)     AS null_support_tickets
FROM customer_churn;


-- 1.3 Duplicate check
SELECT customer_id, COUNT(*) AS occurrences
FROM customer_churn
GROUP BY customer_id
HAVING COUNT(*) > 1;


-- 1.4 Value range sanity checks
SELECT
    MIN(tenure)              AS min_tenure,
    MAX(tenure)              AS max_tenure,
    MIN(monthly_charges)     AS min_monthly,
    MAX(monthly_charges)     AS max_monthly,
    MIN(csat_score)          AS min_csat,
    MAX(csat_score)          AS max_csat,
    MIN(support_tickets)     AS min_tickets,
    MAX(support_tickets)     AS max_tickets
FROM customer_churn;


-- 1.5 Unexpected categorical values
SELECT DISTINCT contract       FROM customer_churn ORDER BY 1;
SELECT DISTINCT internet_service FROM customer_churn ORDER BY 1;
SELECT DISTINCT payment_method FROM customer_churn ORDER BY 1;


-- ============================================================
-- SECTION 2: CHURN DISTRIBUTION & OVERVIEW
-- ============================================================

-- 2.1 Overall churn rate
SELECT
    churn,
    COUNT(*)                                    AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER(), 2) AS pct
FROM customer_churn
GROUP BY churn
ORDER BY churn;


-- 2.2 Churn by gender
SELECT
    gender,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY gender
ORDER BY churn_rate_pct DESC;


-- 2.3 Churn by senior citizen status
SELECT
    CASE WHEN senior_citizen = 1 THEN 'Senior' ELSE 'Non-Senior' END AS citizen_type,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY senior_citizen
ORDER BY churn_rate_pct DESC;


-- 2.4 Churn by contract type (key driver)
SELECT
    contract,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_charges), 2)        AS avg_monthly_charges,
    ROUND(AVG(tenure), 1)                 AS avg_tenure_months
FROM customer_churn
GROUP BY contract
ORDER BY churn_rate_pct DESC;


-- 2.5 Churn by internet service type
SELECT
    internet_service,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY internet_service
ORDER BY churn_rate_pct DESC;


-- 2.6 Churn by payment method
SELECT
    payment_method,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY payment_method
ORDER BY churn_rate_pct DESC;


-- ============================================================
-- SECTION 3: TENURE COHORT ANALYSIS
-- ============================================================

-- 3.1 Churn rate by tenure band
SELECT
    CASE
        WHEN tenure BETWEEN 0  AND 6  THEN '0–6 months'
        WHEN tenure BETWEEN 7  AND 12 THEN '7–12 months'
        WHEN tenure BETWEEN 13 AND 24 THEN '13–24 months'
        WHEN tenure BETWEEN 25 AND 36 THEN '25–36 months'
        WHEN tenure BETWEEN 37 AND 48 THEN '37–48 months'
        WHEN tenure BETWEEN 49 AND 60 THEN '49–60 months'
        ELSE '61–72 months'
    END AS tenure_band,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_charges), 2)        AS avg_monthly_charges
FROM customer_churn
GROUP BY tenure_band
ORDER BY MIN(tenure);


-- 3.2 Monthly Revenue per Cohort
SELECT
    CASE
        WHEN tenure <= 12  THEN 'New (≤1yr)'
        WHEN tenure <= 36  THEN 'Growing (1–3yr)'
        ELSE 'Loyal (>3yr)'
    END AS cohort,
    COUNT(*) AS customers,
    ROUND(SUM(monthly_charges), 2)   AS total_mrr,
    ROUND(AVG(monthly_charges), 2)   AS avg_mrr,
    ROUND(AVG(clv), 2)               AS avg_clv
FROM customer_churn
GROUP BY cohort;


-- ============================================================
-- SECTION 4: REVENUE & CLV ANALYSIS
-- ============================================================

-- 4.1 MRR impact of churn
SELECT
    churn,
    COUNT(*)                              AS customers,
    ROUND(SUM(monthly_charges), 2)        AS total_mrr,
    ROUND(AVG(monthly_charges), 2)        AS avg_monthly_charges,
    ROUND(SUM(total_charges), 2)          AS total_billed,
    ROUND(AVG(clv), 2)                    AS avg_clv,
    ROUND(SUM(clv), 2)                    AS total_clv
FROM customer_churn
GROUP BY churn;


-- 4.2 CLV percentiles
SELECT
    churn,
    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY clv) AS clv_p25,
    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY clv) AS clv_median,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY clv) AS clv_p75,
    PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY clv) AS clv_p90
FROM customer_churn
GROUP BY churn;


-- 4.3 Top 10 highest-CLV churned customers (winback targets)
SELECT
    customer_id, gender, tenure, contract,
    monthly_charges, clv, csat_score, support_tickets
FROM customer_churn
WHERE churn = 'Yes'
ORDER BY clv DESC
LIMIT 10;


-- 4.4 Revenue leakage by contract type
SELECT
    contract,
    SUM(CASE WHEN churn='Yes' THEN monthly_charges ELSE 0 END)  AS mrr_lost,
    SUM(CASE WHEN churn='No'  THEN monthly_charges ELSE 0 END)  AS mrr_retained,
    ROUND(
        100.0 * SUM(CASE WHEN churn='Yes' THEN monthly_charges ELSE 0 END)
        / SUM(monthly_charges), 2
    ) AS pct_mrr_at_risk
FROM customer_churn
GROUP BY contract
ORDER BY mrr_lost DESC;


-- ============================================================
-- SECTION 5: SERVICE ADOPTION ANALYSIS
-- ============================================================

-- 5.1 Churn by tech support status (among internet users)
SELECT
    tech_support,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
WHERE internet_service != 'No'
GROUP BY tech_support
ORDER BY churn_rate_pct DESC;


-- 5.2 Churn by online security status
SELECT
    online_security,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
WHERE internet_service != 'No'
GROUP BY online_security
ORDER BY churn_rate_pct DESC;


-- 5.3 Count of add-on services and churn
SELECT
    (
        CASE WHEN online_security  = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN online_backup    = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN device_protection= 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN tech_support     = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN streaming_tv     = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN streaming_movies = 'Yes' THEN 1 ELSE 0 END
    ) AS services_count,
    COUNT(*) AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY services_count
ORDER BY services_count;


-- ============================================================
-- SECTION 6: CSAT & SUPPORT ANALYSIS
-- ============================================================

-- 6.1 Churn by CSAT score
SELECT
    csat_score,
    COUNT(*) AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY csat_score
ORDER BY csat_score;


-- 6.2 Churn by support tickets filed
SELECT
    support_tickets,
    COUNT(*) AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY support_tickets
ORDER BY support_tickets;


-- 6.3 Combined CSAT + support risk matrix
SELECT
    csat_score,
    support_tickets,
    COUNT(*)                              AS total,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY csat_score, support_tickets
HAVING COUNT(*) >= 5
ORDER BY churn_rate_pct DESC
LIMIT 20;


-- ============================================================
-- SECTION 7: ADVANCED ANALYTICS — WINDOW FUNCTIONS
-- ============================================================

-- 7.1 Running churn rate as tenure increases
SELECT
    tenure,
    COUNT(*) AS customers,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) AS churned_at_tenure,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)) OVER (ORDER BY tenure), 0)
        AS cumulative_churned
FROM customer_churn
GROUP BY tenure
ORDER BY tenure;


-- 7.2 Rank customers within each contract type by CLV (high-value at-risk)
SELECT
    customer_id, contract, monthly_charges, tenure, clv, churn,
    RANK() OVER (PARTITION BY contract ORDER BY clv DESC) AS clv_rank_in_contract
FROM customer_churn
WHERE churn = 'Yes'
QUALIFY clv_rank_in_contract <= 5   -- top 5 per contract type (BigQuery syntax)
ORDER BY contract, clv_rank_in_contract;

-- PostgreSQL / MySQL equivalent (no QUALIFY):
-- SELECT * FROM (above query as subquery) sub WHERE clv_rank_in_contract <= 5;


-- 7.3 Percentile rank of monthly charges within churned customers
SELECT
    customer_id,
    monthly_charges,
    PERCENT_RANK() OVER (ORDER BY monthly_charges) AS charges_pct_rank,
    NTILE(4) OVER (ORDER BY monthly_charges) AS charges_quartile
FROM customer_churn
WHERE churn = 'Yes'
ORDER BY monthly_charges DESC
LIMIT 20;


-- 7.4 Month-over-month change in avg charges by tenure
SELECT
    tenure,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly,
    ROUND(AVG(monthly_charges) - LAG(AVG(monthly_charges)) OVER (ORDER BY tenure), 2)
        AS mom_change
FROM customer_churn
GROUP BY tenure
ORDER BY tenure;


-- ============================================================
-- SECTION 8: CUSTOMER RISK SCORING (RULE-BASED)
-- ============================================================

-- 8.1 Assign risk score (0–100) and risk tier to every customer
WITH risk_scores AS (
    SELECT
        customer_id,
        gender, senior_citizen, tenure, contract,
        internet_service, monthly_charges, clv,
        csat_score, support_tickets, payment_method, churn,
        -- Scoring rules (higher = higher churn risk)
        (
            CASE contract
                WHEN 'Month-to-month' THEN 35
                WHEN 'One year'       THEN 10
                ELSE 0 END
            +
            CASE
                WHEN tenure < 6   THEN 25
                WHEN tenure < 12  THEN 15
                WHEN tenure < 24  THEN 5
                ELSE 0 END
            +
            CASE internet_service
                WHEN 'Fiber optic' THEN 12
                WHEN 'DSL'         THEN 5
                ELSE 0 END
            +
            CASE
                WHEN monthly_charges > 80 THEN 10
                WHEN monthly_charges > 60 THEN 5
                ELSE 0 END
            +
            CASE payment_method
                WHEN 'Electronic check' THEN 10
                ELSE 0 END
            +
            CASE
                WHEN csat_score = 1 THEN 10
                WHEN csat_score = 2 THEN 6
                WHEN csat_score = 3 THEN 2
                ELSE 0 END
            +
            CASE
                WHEN support_tickets >= 4 THEN 8
                WHEN support_tickets >= 2 THEN 4
                ELSE 0 END
        ) AS risk_score
    FROM customer_churn
)
SELECT
    customer_id, gender, senior_citizen, tenure, contract,
    internet_service, monthly_charges, clv, csat_score,
    support_tickets, risk_score, churn,
    CASE
        WHEN risk_score >= 75 THEN 'Critical'
        WHEN risk_score >= 50 THEN 'High'
        WHEN risk_score >= 25 THEN 'Medium'
        ELSE 'Low'
    END AS risk_tier
FROM risk_scores
ORDER BY risk_score DESC;


-- 8.2 Summary of risk tiers
WITH risk_scores AS (
    SELECT
        customer_id, churn, monthly_charges, clv,
        (
            CASE contract WHEN 'Month-to-month' THEN 35 WHEN 'One year' THEN 10 ELSE 0 END
            + CASE WHEN tenure < 6 THEN 25 WHEN tenure < 12 THEN 15 WHEN tenure < 24 THEN 5 ELSE 0 END
            + CASE internet_service WHEN 'Fiber optic' THEN 12 WHEN 'DSL' THEN 5 ELSE 0 END
            + CASE WHEN monthly_charges > 80 THEN 10 WHEN monthly_charges > 60 THEN 5 ELSE 0 END
            + CASE payment_method WHEN 'Electronic check' THEN 10 ELSE 0 END
            + CASE WHEN csat_score = 1 THEN 10 WHEN csat_score = 2 THEN 6 WHEN csat_score = 3 THEN 2 ELSE 0 END
            + CASE WHEN support_tickets >= 4 THEN 8 WHEN support_tickets >= 2 THEN 4 ELSE 0 END
        ) AS risk_score
    FROM customer_churn
),
tiered AS (
    SELECT *,
        CASE WHEN risk_score >= 75 THEN 'Critical'
             WHEN risk_score >= 50 THEN 'High'
             WHEN risk_score >= 25 THEN 'Medium'
             ELSE 'Low' END AS risk_tier
    FROM risk_scores
)
SELECT
    risk_tier,
    COUNT(*)                              AS customers,
    ROUND(AVG(risk_score), 1)             AS avg_risk_score,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) AS actual_churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 1) AS actual_churn_pct,
    ROUND(SUM(monthly_charges), 2)        AS total_mrr_at_risk,
    ROUND(AVG(clv), 2)                    AS avg_clv
FROM tiered
GROUP BY risk_tier
ORDER BY avg_risk_score DESC;


-- ============================================================
-- SECTION 9: RETENTION INTERVENTION QUERIES
-- ============================================================

-- 9.1 High-priority retention list (Critical risk, high CLV, not yet churned)
WITH risk_scores AS (
    SELECT
        customer_id, gender, tenure, contract, internet_service,
        monthly_charges, clv, csat_score, support_tickets,
        payment_method, churn,
        (
            CASE contract WHEN 'Month-to-month' THEN 35 WHEN 'One year' THEN 10 ELSE 0 END
            + CASE WHEN tenure < 6 THEN 25 WHEN tenure < 12 THEN 15 WHEN tenure < 24 THEN 5 ELSE 0 END
            + CASE internet_service WHEN 'Fiber optic' THEN 12 WHEN 'DSL' THEN 5 ELSE 0 END
            + CASE WHEN monthly_charges > 80 THEN 10 WHEN monthly_charges > 60 THEN 5 ELSE 0 END
            + CASE payment_method WHEN 'Electronic check' THEN 10 ELSE 0 END
            + CASE WHEN csat_score = 1 THEN 10 WHEN csat_score = 2 THEN 6 WHEN csat_score = 3 THEN 2 ELSE 0 END
            + CASE WHEN support_tickets >= 4 THEN 8 WHEN support_tickets >= 2 THEN 4 ELSE 0 END
        ) AS risk_score
    FROM customer_churn
)
SELECT
    customer_id, gender, tenure, contract, monthly_charges, clv,
    csat_score, support_tickets, risk_score,
    'Offer contract upgrade + 15% discount + dedicated CSM' AS recommended_action
FROM risk_scores
WHERE risk_score >= 75
  AND churn = 'No'
  AND clv > (SELECT PERCENTILE_CONT(0.60) WITHIN GROUP (ORDER BY clv) FROM customer_churn)
ORDER BY clv DESC
LIMIT 50;


-- 9.2 Auto-pay migration candidates (electronic check users who haven't churned)
SELECT
    customer_id, tenure, monthly_charges, clv,
    csat_score, support_tickets, contract,
    'Migrate to auto-pay: offer $5/month credit for 6 months' AS action
FROM customer_churn
WHERE payment_method = 'Electronic check'
  AND churn = 'No'
  AND tenure < 24
ORDER BY monthly_charges DESC
LIMIT 30;


-- 9.3 Bundle upsell targets (no tech support, internet users, not churned)
SELECT
    customer_id, tenure, internet_service, monthly_charges, clv, contract,
    'Offer tech support + online security bundle at $5/month' AS upsell_action
FROM customer_churn
WHERE tech_support     = 'No'
  AND online_security  = 'No'
  AND internet_service != 'No'
  AND churn = 'No'
  AND csat_score >= 3
ORDER BY clv DESC
LIMIT 30;


-- ============================================================
-- SECTION 10: SUMMARY KPI DASHBOARD QUERIES
-- ============================================================

-- 10.1 Core KPIs
SELECT
    COUNT(*)                                   AS total_customers,
    SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)              AS total_churned,
    ROUND(100.0 * SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2)
                                               AS overall_churn_rate_pct,
    ROUND(AVG(monthly_charges), 2)             AS avg_monthly_charges,
    ROUND(SUM(monthly_charges), 2)             AS total_mrr,
    ROUND(SUM(CASE WHEN churn='Yes' THEN monthly_charges ELSE 0 END), 2)
                                               AS mrr_lost_to_churn,
    ROUND(AVG(tenure), 1)                      AS avg_tenure_months,
    ROUND(AVG(clv), 2)                         AS avg_clv,
    ROUND(AVG(csat_score), 2)                  AS avg_csat,
    ROUND(AVG(support_tickets), 2)             AS avg_support_tickets
FROM customer_churn;


-- 10.2 Churn rate by top-level segments (quick view)
SELECT segment, total, churned,
       ROUND(100.0 * churned / total, 2) AS churn_rate_pct
FROM (
    SELECT 'Month-to-month Contract' AS segment,
           COUNT(*) AS total,
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) AS churned
    FROM customer_churn WHERE contract='Month-to-month'
    UNION ALL
    SELECT 'Fiber Optic Internet',
           COUNT(*),
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)
    FROM customer_churn WHERE internet_service='Fiber optic'
    UNION ALL
    SELECT 'New Customer (≤6m)',
           COUNT(*),
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)
    FROM customer_churn WHERE tenure <= 6
    UNION ALL
    SELECT 'Senior Citizens',
           COUNT(*),
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)
    FROM customer_churn WHERE senior_citizen=1
    UNION ALL
    SELECT 'Electronic Check Payers',
           COUNT(*),
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)
    FROM customer_churn WHERE payment_method='Electronic check'
    UNION ALL
    SELECT 'Low CSAT (1–2)',
           COUNT(*),
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)
    FROM customer_churn WHERE csat_score <= 2
    UNION ALL
    SELECT 'No Tech Support',
           COUNT(*),
           SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)
    FROM customer_churn WHERE tech_support='No' AND internet_service != 'No'
) segments
ORDER BY churn_rate_pct DESC;

-- ============================================================
-- END OF SQL QUERY FILE
-- ============================================================
