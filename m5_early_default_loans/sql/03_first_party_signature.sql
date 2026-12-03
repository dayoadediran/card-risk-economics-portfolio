-- Hypothesis: first-party / never-pay risk concentrates in thin-file, high-leverage,
-- inquiry-heavy applicants with unverified income. Test the signature, not one field.
with flagged as (
  select *,
    (credit_hist_months < 84)::int  as thin_file,
    (loan_to_income > 0.35)::int    as high_leverage,
    (inq_last_6mths >= 2)::int      as inquiry_heavy,
    (verification_status = 'Not Verified')::int as unverified
  from loans)
select thin_file + high_leverage + inquiry_heavy + unverified as signals_hit,
       count(*) as loans,
       round(100.0*count(*)/sum(count(*)) over (),1) as pct_of_book,
       sum(early_default) as early_defaults,
       round(100.0*avg(early_default),2) as epd_rate_pct,
       round(100.0*sum(early_default)/sum(sum(early_default)) over (),1) as pct_of_all_epd
from flagged group by 1 order by 1;
