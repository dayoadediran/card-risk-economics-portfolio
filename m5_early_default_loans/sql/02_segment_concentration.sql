-- Where is it concentrated? Rate and share of losses by segment, with lift vs portfolio.
with base as (select avg(early_default) as p from loans),
seg as (
  select 'verification' as dim, verification_status as val, count(*) n, sum(early_default) bad,
         sum(case when early_default=1 then net_loss_if_bad end) loss from loans group by 2
  union all
  select 'grade', grade, count(*), sum(early_default), sum(case when early_default=1 then net_loss_if_bad end) from loans group by 2
  union all
  select 'purpose', purpose, count(*), sum(early_default), sum(case when early_default=1 then net_loss_if_bad end) from loans group by 2
  union all
  select 'term', term, count(*), sum(early_default), sum(case when early_default=1 then net_loss_if_bad end) from loans group by 2
)
select dim, val, n, bad,
       round(100.0*bad/n,2) as epd_rate_pct,
       round((bad*1.0/n)/(select p from base),2) as lift,
       round(100.0*loss/sum(loss) over (partition by dim),1) as pct_of_epd_loss
from seg where n >= 5000
order by lift desc;
