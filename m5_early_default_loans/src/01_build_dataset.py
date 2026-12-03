"""Build the modeling table from the raw Lending Club accepted-loans CSV.

Population: loans issued 2012-01 to 2017-09 (so every loan has >= 12 months of
seasoning and the 6-month early-default flag is fully observable).
Target: early_default = charged off AND last payment made within 6 months of issue
(includes loans that never made a payment).
Features: origination-time fields only. No post-origination fields (no payment
history, no last_fico, no recoveries) to avoid leakage.
"""
import sys, duckdb
raw, out = sys.argv[1], sys.argv[2]
c = duckdb.connect()
c.execute(f"""create view a as select * from read_csv_auto('{raw}', sample_size=300000,
            ignore_errors=true, types={{'zip_code':'VARCHAR'}})""")
c.execute(f"""
copy (
  select
    id,
    strptime(issue_d,'%b-%Y')::date as issue_dt,
    extract(year from strptime(issue_d,'%b-%Y')::date) as issue_year,
    loan_amnt, term, int_rate, installment, grade, sub_grade,
    emp_length, home_ownership, annual_inc, verification_status, purpose, addr_state,
    dti, delinq_2yrs, inq_last_6mths, open_acc, pub_rec, revol_bal, revol_util, total_acc,
    fico_range_low, application_type, initial_list_status,
    date_diff('month', strptime(earliest_cr_line,'%b-%Y')::date, strptime(issue_d,'%b-%Y')::date) as credit_hist_months,
    loan_amnt / nullif(annual_inc,0) as loan_to_income,
    installment * 12 / nullif(annual_inc,0) as pmt_to_income,
    -- outcome fields (never used as features)
    loan_status, total_pymnt, total_rec_prncp, recoveries,
    greatest(loan_amnt - total_pymnt, 0) as net_loss_if_bad,
    (loan_status like '%Charged Off'
       and coalesce(date_diff('month', strptime(issue_d,'%b-%Y')::date,
                              try_strptime(last_pymnt_d,'%b-%Y')::date), 0) <= 6)::int as early_default
  from a
  where loan_status is not null
    and strptime(issue_d,'%b-%Y')::date between date '2012-01-01' and date '2017-09-01'
    and annual_inc > 0 and application_type = 'Individual'
) to '{out}' (format parquet)""")
print(c.execute(f"select count(*), sum(early_default), avg(early_default) from read_parquet('{out}')").fetchall())
