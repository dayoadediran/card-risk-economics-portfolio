"""Module 1: Delinquency roll rates and balance-at-risk forecasting on real card data.

Data: Home Credit credit_card_balance (3.84M monthly rows, 104k card accounts; amounts are local currency units).
Method: first-order Markov chain over delinquency buckets (Current, 1-30 DPD, 31+ DPD), estimated on an EARLIER window,
        used to forecast the 6-month roll from Current. Backtested out-of-time on later months.
        Segmenting the chain by utilization and recent delinquency history is compared against one pooled chain.
Two events are forecast:  entry = first reaching 1+ DPD,  severe = reaching 31+ DPD.
"""
import duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = duckdb.connect()
c.execute("create view ccb as select * from read_parquet(['data/ccb0.parquet','data/ccb1.parquet'])")
c.execute("""create table t as
 with b as (select SK_ID_PREV acct, MONTHS_BALANCE mb, AMT_BALANCE bal,
   case when SK_DPD=0 then 0 when SK_DPD<=30 then 1 else 2 end st,
   case when AMT_CREDIT_LIMIT_ACTUAL>0 then AMT_BALANCE/AMT_CREDIT_LIMIT_ACTUAL end util from ccb),
 w as (select *, max(st) over (partition by acct order by mb rows between 6 preceding and 1 preceding) prior_st,
        lead(st) over (partition by acct order by mb) nst, lead(mb) over (partition by acct order by mb) nmb from b)
 select acct, mb, bal, st, nst, nmb,
   case when util is null or util<0.05 then 'u1_none_or_<5%' when util<0.5 then 'u2_5-50%' when util<0.9 then 'u3_50-90%' else 'u4_90%+' end useg,
   case when coalesce(prior_st,0)>0 then 'dq_hist' else 'clean' end hist from w""")
c.execute("alter table t add column seg varchar"); c.execute("update t set seg = useg||'|'||hist")
trn = c.execute("select mb, seg, st, nst, count(*) n from t where nmb=mb+1 group by all").df()
S=3
def chain(df):
    M=np.zeros((S,S))
    for r in df.itertuples(): M[int(r.st),int(r.nst)]+=r.n
    rs=M.sum(1,keepdims=True); rs[rs==0]=1
    return M/rs
def first_passage(P, absorb_from, k=6):
    Q=P.copy()
    for s in range(absorb_from,S): Q[s,:]=0; Q[s,s]=1
    return np.linalg.matrix_power(Q,k)[0,absorb_from:].sum()
# ---- (a) STALE chain: estimated once on the oldest window (mb <= -49) and never refreshed ----
old = trn[trn.mb<=-49]; P_stale=chain(old)
# ---- (b) WALK-FORWARD: for each origin month, estimate on the 12 months BEFORE the origin ----
act = c.execute("""
 with s as (select acct, mb m0, seg, bal from t where st=0 and mb between -30 and -8)
 select s.acct, s.m0, s.seg, s.bal, max((f.st>=1)::int) entry, max((f.st>=2)::int) severe
 from s join t f on f.acct=s.acct and f.mb between s.m0+1 and s.m0+6 group by all""").df()
fc={}
for m0 in sorted(act.m0.unique()):
    w=trn[(trn.mb>=m0-12)&(trn.mb<=m0-1)]
    Pp=chain(w); Ps={sg:chain(g) for sg,g in w.groupby('seg')}
    fc[m0]=dict(pool=(first_passage(Pp,1),first_passage(Pp,2)), seg={sg:(first_passage(P,1),first_passage(P,2)) for sg,P in Ps.items()})
st=(first_passage(P_stale,1),first_passage(P_stale,2))
act['p_stale_e'],act['p_stale_s']=st
act['p_pool_e']=act.m0.map(lambda m:fc[m]['pool'][0]); act['p_pool_s']=act.m0.map(lambda m:fc[m]['pool'][1])
def sp(r,i):
    d=fc[r.m0]['seg'].get(r.seg); return d[i] if d else fc[r.m0]['pool'][i]
act['p_seg_e']=[sp(r,0) for r in act.itertuples()]; act['p_seg_s']=[sp(r,1) for r in act.itertuples()]
print('backtest account-origins:', len(act))
def summarize(df):
    out={}
    for ev,ac in [('entry','entry'),('severe','severe')]:
        for nm,pc in [('stale_chain','p_stale_'),('walkforward_pooled','p_pool_'),('walkforward_segmented','p_seg_')]:
            p=df[pc+ev[0]]
            out[(ev,nm)]=dict(actual_rate=df[ac].mean(), forecast_rate=p.mean(), forecast_vs_actual=p.mean()/df[ac].mean(),
                              rank_AUC=roc_auc_score(df[ac],p) if p.nunique()>1 else 0.5,
                              balance_at_risk_error_pct=((p*df.bal).sum()/(df[ac]*df.bal).sum()-1)*100)
    return pd.DataFrame(out).T
from sklearn.metrics import roc_auc_score
res=summarize(act); res.round(4).to_csv('m1_roll_rates/outputs/backtest_summary.csv'); print(res.round(4).to_string())
seg=act.groupby('seg').agg(accounts=('acct','size'),avg_balance=('bal','mean'),actual_entry=('entry','mean'),fcst_entry_seg=('p_seg_e','mean'),
                           actual_severe=('severe','mean'),fcst_severe_seg=('p_seg_s','mean')).reset_index()
seg.round(5).to_csv('m1_roll_rates/outputs/backtest_by_segment.csv',index=False); print(seg.round(4).to_string(index=False))
P_last=chain(trn[(trn.mb>=-18)&(trn.mb<=-7)])
pd.DataFrame(P_last,index=['current','1-30','31+'],columns=['current','1-30','31+']).round(4).to_csv('m1_roll_rates/outputs/transition_matrix_recent.csv')
r=seg.rename(columns={'seg':'segment'})

# ---- (c) DIRECT SUPERVISED CHALLENGER: gradient boosting on account behavior at the origin month ----
import xgboost as xgb
c.execute("create view ccb2 as select * from read_parquet(['data/ccb0.parquet','data/ccb1.parquet'])")
feat = c.execute('''
 with b as (select SK_ID_PREV acct, MONTHS_BALANCE mb, AMT_BALANCE bal, AMT_CREDIT_LIMIT_ACTUAL lim, AMT_DRAWINGS_CURRENT dr,
        AMT_PAYMENT_CURRENT pay, AMT_INST_MIN_REGULARITY minp, SK_DPD dpd,
        case when AMT_CREDIT_LIMIT_ACTUAL>0 then AMT_BALANCE/AMT_CREDIT_LIMIT_ACTUAL end util from ccb2),
 w as (select *, row_number() over (partition by acct order by mb) mob,
        sum((dpd>0)::int) over (partition by acct order by mb rows between 6 preceding and 1 preceding) dq_cnt6,
        avg(util) over (partition by acct order by mb rows between 3 preceding and 1 preceding) util_avg3,
        avg(pay) over (partition by acct order by mb rows between 3 preceding and 1 preceding) pay_avg3,
        max(dpd) over (partition by acct order by mb rows between 1 following and 6 following) fmax,
        count(*) over (partition by acct order by mb rows between 1 following and 6 following) fn from b)
 select acct, mb, bal, lim, dr, pay, minp, util, util_avg3, pay_avg3, mob, coalesce(dq_cnt6,0) dq_cnt6,
        (fmax>0)::int entry, (fmax>30)::int severe from w where dpd=0 and fn=6 and mb<=-7''').df()
feat['util_delta']=feat.util-feat.util_avg3; feat['pay_ratio']=feat.pay/feat.minp.where(feat.minp>0)
cols=['bal','lim','dr','pay','minp','util','util_avg3','pay_avg3','mob','dq_cnt6','util_delta','pay_ratio']
trn_f=feat[(feat.mb>=-60)&(feat.mb<=-37)]; tst_f=feat[(feat.mb>=-30)&(feat.mb<=-8)]   # 6-month gap: no outcome leakage
mdl=xgb.XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=50,tree_method='hist',n_jobs=2,random_state=7)
mdl.fit(trn_f[cols],trn_f.entry)
pt=mdl.predict_proba(tst_f[cols])[:,1]
direct={'actual_rate':tst_f.entry.mean(),'forecast_rate':pt.mean(),'forecast_vs_actual':pt.mean()/tst_f.entry.mean(),
        'rank_AUC':roc_auc_score(tst_f.entry,pt),'balance_at_risk_error_pct':((pt*tst_f.bal).sum()/(tst_f.entry*tst_f.bal).sum()-1)*100}
res.loc[('entry','direct_xgboost_challenger'),:]=pd.Series(direct)
res.round(4).to_csv('m1_roll_rates/outputs/backtest_summary.csv'); print(res.round(4).to_string())
pd.Series(mdl.get_booster().get_score(importance_type='gain')).sort_values(ascending=False).round(1).to_csv('m1_roll_rates/outputs/direct_model_feature_gain.csv',header=['gain'])
fig,ax=plt.subplots(1,2,figsize=(12,4.2)); x=np.arange(len(r)); w=.28
w=.38
for a,(t_,cols) in zip(ax,[('First delinquency (1+ DPD) within 6 months',['actual_entry','fcst_entry_seg']),('Reaching 31+ DPD within 6 months',['actual_severe','fcst_severe_seg'])]):
    for i,(cn,lab) in enumerate(zip(cols,['actual','walk-forward segmented chain'])): a.bar(x+(i-.5)*w, r[cn]*100, w, label=lab)
    a.set_xticks(x); a.set_xticklabels([s.replace('|','\n') for s in r.segment],fontsize=7); a.set_title(t_,fontsize=10); a.set_ylabel('%')
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig('m1_roll_rates/outputs/roll_rates.png',dpi=140)
