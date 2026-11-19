CREATE DATABASE IF NOT EXISTS sigorta_smote_dogrulama;
USE sigorta_smote_dogrulama;

CREATE TABLE IF NOT EXISTS insurance_raw (
    age INT NOT NULL,
    sex VARCHAR(12) NOT NULL,
    bmi DECIMAL(7,3) NOT NULL,
    children INT NOT NULL,
    smoker VARCHAR(5) NOT NULL,
    region VARCHAR(20) NOT NULL,
    charges DECIMAL(14,6) NOT NULL
);

-- Import data/insurance.csv into insurance_raw with MySQL Workbench's Table Data Import Wizard.
-- CSV has a header row. Keep the source file unchanged.

CREATE OR REPLACE VIEW insurance_prepared AS
SELECT DISTINCT age, sex, bmi, children, smoker, region, charges,
       CASE WHEN charges > 20000 THEN 1 ELSE 0 END AS high_cost
FROM insurance_raw;
