-- Window functions: rank state/purpose cells by EPD loss, with running share of total.
with cell as (
  select purpose, verification_status,
         count(*) n, sum(early_default) bad,
         sum(case when early_default=1 then net_loss_if_bad else 0 end) loss
  from loans group by 1,2 having count(*) >= 5000),
ranked as (
  select *, round(100.0*bad/n,2) as epd_rate_pct,
         rank() over (order by loss desc) as loss_rank,
         sum(loss) over (order by loss desc rows between unbounded preceding and current row)
           / sum(loss) over () as cum_share
  from cell)
select purpose, verification_status, n, bad, epd_rate_pct,
       round(loss/1e6,2) as loss_usd_m, loss_rank, round(100*cum_share,1) as cum_pct_of_loss
from ranked order by loss_rank limit 10;
