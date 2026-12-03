"""Module 4: Early-life behavior archetypes and bust-out style early warning on real card accounts.

Data: Home Credit credit_card_balance. For each card account with >= 24 months of history, build behavior features from the
FIRST 12 months only, then look at what happened afterwards (reaching 31+ DPD in months 13 onward).
Methods: (1) transparent bust-out rule (ramp from low to maxed-out utilization with falling payments and cash draws),
         (2) K-means behavior archetypes, (3) DBSCAN to isolate dense groups vs outliers, (4) supervised early-warning logistic model.
         Outcome = delinquency in months 13-24 on book (fixed 12-month window, complete history required). Everything is judged on the later outcome, using an account-level time-ordered split (older accounts train, newer accounts test).
"""
import duckdb, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c=duckdb.connect()
c.execute("create view ccb as select * from read_parquet(['data/ccb0.parquet','data/ccb1.parquet'])")
c.execute("""create table acct as
with b as (select SK_ID_PREV acct, MONTHS_BALANCE mb, AMT_BALANCE bal, AMT_CREDIT_LIMIT_ACTUAL lim, AMT_DRAWINGS_CURRENT dr, AMT_DRAWINGS_ATM_CURRENT atm,
            AMT_PAYMENT_CURRENT pay, SK_DPD dpd,
            case when AMT_CREDIT_LIMIT_ACTUAL>0 then least(greatest(AMT_BALANCE,0)/AMT_CREDIT_LIMIT_ACTUAL,1.5) end util,
            row_number() over (partition by SK_ID_PREV order by MONTHS_BALANCE) mob from ccb),
life as (select acct, count(*) n_months, min(mb) first_mb from b group by 1 having count(*)>=24)
select b.acct, l.first_mb,
  avg(case when mob<=3 then util end) util_m1_3,
  avg(case when mob between 4 and 9 then util end) util_m4_9,
  max(case when mob<=12 then util end) util_max12,
  avg(case when mob between 10 and 12 then util end) util_m10_12,
  sum(case when mob<=12 then coalesce(dr,0) end) draw12, sum(case when mob<=12 then coalesce(atm,0) end) atm12,
  sum(case when mob<=12 then coalesce(pay,0) end) pay12, avg(case when mob<=12 then bal end) avgbal12,
  avg(case when mob<=6 then coalesce(pay,0) end) pay_h1, avg(case when mob between 7 and 12 then coalesce(pay,0) end) pay_h2,
  max(case when mob<=12 then (dpd>0)::int end) dq12,
  max(case when mob between 13 and 24 then (dpd>30)::int end) severe_later,
  max(case when mob between 13 and 24 then (dpd>0)::int end) any_dq_later
from b join life l using (acct) group by b.acct, l.first_mb having count(case when mob between 13 and 24 then 1 end)=12""")
a=c.execute("select * from acct").df()
a=a[a.util_m1_3.notna()&a.util_max12.notna()].copy()
a['atm_share']=a.atm12/a.draw12.where(a.draw12>0)
a['pay_to_bal']=(a.pay12/(a.avgbal12.clip(lower=1)*12)).clip(0,3)
a['pay_drop']=((a.pay_h2-a.pay_h1)/(a.pay_h1.abs()+1)).clip(-3,3)
a['util_ramp']=a.util_m4_9-a.util_m1_3
a=a.fillna({'atm_share':0,'util_m4_9':a.util_m4_9.median(),'util_m10_12':a.util_m10_12.median(),'pay_drop':0,'util_ramp':0}).replace([np.inf,-np.inf],0)
print('accounts:',len(a),'| severe later:',round(a.severe_later.mean(),4),'| any delinquency later:',round(a.any_dq_later.mean(),4))
y=a.severe_later.values; y2=a.any_dq_later.values
a=a.sort_values('first_mb',ascending=False).reset_index(drop=True)    # first_mb larger = opened more recently
n=len(a); cut=int(n*0.6); tr=np.arange(n)>=n-cut; te=~tr   # train = older accounts
y=a.severe_later.values; y2=a.any_dq_later.values
print('train/test accounts:',tr.sum(),te.sum())

# (1) transparent bust-out rule
rule=((a.util_m1_3<0.3)&(a.util_max12>0.9)&(a.util_ramp>0.3)&(a.pay_drop<0)).astype(int)
# note: outcome window is fixed (months 13-24 on book) for every account, so older and newer accounts are comparable
def lift_table(flag,name,mask=None):
    m=np.ones(len(a),bool) if mask is None else mask
    f=flag[m]; yy=y2[m]; ys=y[m]
    return dict(group=name,accounts=int(f.sum()),pct_of_accounts=f.mean()*100,any_dq_rate=yy[f==1].mean()*100 if f.sum() else np.nan,
                base_any_dq_rate=yy.mean()*100,lift_any_dq=(yy[f==1].mean()/yy.mean()) if f.sum() else np.nan,
                severe_rate=ys[f==1].mean()*100 if f.sum() else np.nan,base_severe_rate=ys.mean()*100)
rows=[lift_table(rule.values,'bust-out rule flag (all accounts)')]

# (2) K-means archetypes on behavior features
cols=['util_m1_3','util_m4_9','util_max12','util_ramp','atm_share','pay_to_bal','pay_drop','dq12']
Z=StandardScaler().fit(a.loc[tr,cols]); Xs=Z.transform(a[cols]); Xs=np.clip(Xs,-5,5)
sil={}
for k in [3,4,5,6]:
    km=KMeans(k,n_init=5,random_state=7).fit(Xs[tr][::5]); sil[k]=silhouette_score(Xs[tr][::20],km.predict(Xs[tr][::20]))
kbest=max(sil,key=sil.get); print('silhouette by k:',{k:round(v,3) for k,v in sil.items()},'-> k =',kbest)
km=KMeans(kbest,n_init=10,random_state=7).fit(Xs[tr]); a['cluster']=km.predict(Xs)
prof=a.groupby('cluster').agg(accounts=('acct','size'),util_first3=('util_m1_3','mean'),util_max12=('util_max12','mean'),util_ramp=('util_ramp','mean'),
    atm_share=('atm_share','mean'),pay_drop=('pay_drop','mean'),dq_in_first_12m=('dq12','mean'),any_dq_later=('any_dq_later','mean'),severe_later=('severe_later','mean')).reset_index()
prof['lift_any_dq']=prof.any_dq_later/a.any_dq_later.mean(); prof.round(3).to_csv('m4_bust_out/outputs/cluster_profiles.csv',index=False); print(prof.round(3).to_string(index=False))

# (3) DBSCAN: dense groups vs outlier trajectories (on a sample of test accounts for speed, scored on the same sample)
samp=np.where(te)[0]; rng=np.random.default_rng(7); samp=rng.choice(samp,size=min(40000,len(samp)),replace=False)
db=DBSCAN(eps=1.2,min_samples=40,n_jobs=2).fit(Xs[samp]); lab=db.labels_
noise=(lab==-1).astype(int); print('DBSCAN clusters:',len(set(lab))-(1 if -1 in lab else 0),'| outlier share:',round(noise.mean()*100,2),'%')
ys_=y2[samp]
rows.append(dict(group='DBSCAN outliers (test sample)',accounts=int(noise.sum()),pct_of_accounts=noise.mean()*100,any_dq_rate=ys_[noise==1].mean()*100,
    base_any_dq_rate=ys_.mean()*100,lift_any_dq=ys_[noise==1].mean()/ys_.mean(),severe_rate=y[samp][noise==1].mean()*100,base_severe_rate=y[samp].mean()*100))

# (4) supervised early-warning: logistic on early-life features -> any delinquency later
sup_cols=cols+['draw12','avgbal12']
Zs=StandardScaler().fit(a.loc[tr,sup_cols]); Xl=np.clip(Zs.transform(a[sup_cols]),-5,5)
lr=LogisticRegression(C=0.3,max_iter=500,class_weight='balanced').fit(Xl[tr],y2[tr]); p=lr.predict_proba(Xl)[:,1]
res=pd.DataFrame({'method':['Bust-out rule (binary)','K-means cluster risk (cluster mean from train)','Supervised logistic early-warning'],
  'AUC_test':[roc_auc_score(y2[te],rule.values[te]),
              roc_auc_score(y2[te],a.cluster.map(a.loc[tr].groupby('cluster').any_dq_later.mean()).values[te]),
              roc_auc_score(y2[te],p[te])]})
res.round(4).to_csv('m4_bust_out/outputs/method_comparison.csv',index=False); print(res.round(4))
top=np.quantile(p[te],0.9); fl=(p>=top).astype(int)
rows.append(lift_table(fl,'Supervised model, top 10% (test)',te)); rows.append(lift_table(rule.values,'bust-out rule flag (test)',te))
lt=pd.DataFrame(rows); lt.round(3).to_csv('m4_bust_out/outputs/lift_tables.csv',index=False); print(lt.round(2).to_string(index=False))
pd.Series(lr.coef_[0],index=sup_cols).round(3).to_csv('m4_bust_out/outputs/supervised_coefficients.csv',header=['std_coef'])

fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].bar(prof.cluster.astype(str),prof.lift_any_dq); ax[0].axhline(1,c='k',lw=.8); ax[0].set_xlabel('behavior archetype'); ax[0].set_ylabel('lift in later delinquency'); ax[0].set_title('K-means archetypes: later delinquency lift')
ax[1].bar(res.method.str.replace(' (','\n(',regex=False),res.AUC_test); ax[1].set_ylim(.4,.9); ax[1].set_ylabel('AUC (test)'); ax[1].tick_params(axis='x',labelsize=7); ax[1].set_title('Early-warning methods')
plt.tight_layout(); plt.savefig('m4_bust_out/outputs/bust_out.png',dpi=140)
