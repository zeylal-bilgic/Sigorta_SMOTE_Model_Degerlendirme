USE sigorta_smote_dogrulama;

-- 1. Validate the imported row count and the derived target distribution.
SELECT COUNT(*) AS record_count,
       SUM(charges > 20000) AS high_cost_count,
       ROUND(100 * AVG(charges > 20000), 2) AS high_cost_percent
FROM insurance_prepared;

-- 2. Compare the two target classes.
SELECT high_cost, COUNT(*) AS records,
       ROUND(100 * COUNT(*) / (SELECT COUNT(*) FROM insurance_prepared), 2) AS share_percent,
       ROUND(AVG(charges), 2) AS average_charges_usd
FROM insurance_prepared
GROUP BY high_cost
ORDER BY high_cost;

-- 3. Compare descriptive group rates. This is association, not causation.
SELECT smoker, COUNT(*) AS records,
       SUM(high_cost) AS high_cost_records,
       ROUND(100 * AVG(high_cost), 2) AS high_cost_rate_percent,
       ROUND(AVG(charges), 2) AS average_charges_usd
FROM insurance_prepared
GROUP BY smoker
ORDER BY high_cost_rate_percent DESC;

-- 4. Review the distribution by region.
SELECT region, COUNT(*) AS records, SUM(high_cost) AS high_cost_records,
       ROUND(100 * AVG(high_cost), 2) AS high_cost_rate_percent
FROM insurance_prepared
GROUP BY region
ORDER BY high_cost_rate_percent DESC;

-- 5. Confirm duplicates in the source fields.
SELECT age, sex, bmi, children, smoker, region, charges, COUNT(*) AS occurrences
FROM insurance_raw
GROUP BY age, sex, bmi, children, smoker, region, charges
HAVING COUNT(*) > 1;
