-- Is early default rising? Rate by issue quarter, with dollar loss.
select date_trunc('quarter', issue_dt) as vintage,
       count(*) as loans,
       sum(early_default) as early_defaults,
       round(100.0*avg(early_default),2) as epd_rate_pct,
       round(sum(case when early_default=1 then net_loss_if_bad end)/1e6,1) as epd_loss_usd_m
from loans group by 1 order by 1;
