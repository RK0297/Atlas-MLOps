CREATE SCHEMA IF NOT EXISTS credit;

DROP TABLE IF EXISTS credit.card_defaults;

CREATE TABLE credit.card_defaults (
    id                  INTEGER PRIMARY KEY,
    limit_bal           NUMERIC(12,2),
    sex                 SMALLINT,       -- 1=male, 2=female
    education           SMALLINT,       -- 1=grad, 2=university, 3=high school, 4=other
    marriage            SMALLINT,       -- 1=married, 2=single, 3=other
    age                 SMALLINT,
    pay_0               SMALLINT,       -- repayment status Sept
    pay_2               SMALLINT,       -- repayment status Aug
    pay_3               SMALLINT,
    pay_4               SMALLINT,
    pay_5               SMALLINT,
    pay_6               SMALLINT,       -- repayment status April
    bill_amt1           NUMERIC(12,2),  -- bill statement Sept
    bill_amt2           NUMERIC(12,2),
    bill_amt3           NUMERIC(12,2),
    bill_amt4           NUMERIC(12,2),
    bill_amt5           NUMERIC(12,2),
    bill_amt6           NUMERIC(12,2),
    pay_amt1            NUMERIC(12,2),  -- previous payment Sept
    pay_amt2            NUMERIC(12,2),
    pay_amt3            NUMERIC(12,2),
    pay_amt4            NUMERIC(12,2),
    pay_amt5            NUMERIC(12,2),
    pay_amt6            NUMERIC(12,2),
    default_payment     SMALLINT        -- target: 1=default, 0=no default
);