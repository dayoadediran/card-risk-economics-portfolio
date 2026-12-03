"""Module 3: Real-time card transaction fraud, three detection methods, and approve / step-up / decline economics.

Data: Sparkov SYNTHETIC card transactions (1.85M, 2019-01 to 2020-12, 9,651 frauds). Synthetic, so I use it to show
method and decision economics, not to claim real-world fraud rates.
Methods: (1) hand-written rules, (2) Isolation Forest (unsupervised), (3) XGBoost with velocity / behavior features.
Decisioning: two thresholds on the score. Approve below T1, step-up authentication between T1 and T2, decline above T2.
Thresholds are chosen on validation (2020-04..08) and reported on test (2020-08..12). Costs below are my assumptions.
"""
import duckdb, numpy as np, pandas as pd, xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# ---- assumptions ----
INTERCHANGE   = 0.018   # revenue on an approved good transaction (share of amount); lost on a decline or step-up abandonment
STEPUP_COST   = 0.60    # $ per step-up (SMS/OTP)
STEPUP_FRAUD_STOP = 0.85  # share of fraud stopped by step-up (fraudster fails the challenge)
STEPUP_ABANDON    = 0.04  # share of good customers who abandon after a step-up
DECLINE_ATTRITION = 25.0  # $ expected lifetime value lost per falsely declined good customer event (annoyance, inactivity)
c=duckdb.connect()
c.execute("""create table f as
select txn_id, ts, account, counterparty, amount, category, location, label, split,
  extract(hour from ts) hr, extract(dow from ts) dow,
  log(1+amount) lamt,
  count(*) over (partition by account order by ts range between interval 1 hour preceding and interval 1 second preceding) n_1h,
  count(*) over (partition by account order by ts range between interval 24 hour preceding and interval 1 second preceding) n_24h,
  coalesce(sum(amount) over (partition by account order by ts range between interval 24 hour preceding and interval 1 second preceding),0) amt_24h,
  coalesce(avg(amount) over (partition by account order by ts rows between 30 preceding and 1 preceding), amount) avg_amt_30,
  coalesce(stddev_samp(amount) over (partition by account order by ts rows between 30 preceding and 1 preceding), 1) sd_amt_30,
  row_number() over (partition by account, counterparty order by ts) merch_seen_n,
  row_number() over (partition by account, category order by ts) cat_seen_n,
  date_diff('minute', lag(ts) over (partition by account order by ts), ts) mins_since_last
from read_parquet('data/sparkov.parquet')""")
df=c.execute("select * from f").df()
df['amt_z']=(df.amount-df.avg_amt_30)/df.sd_amt_30.clip(lower=1)
df['new_merchant']=(df.merch_seen_n==1).astype(int); df['new_category']=(df.cat_seen_n==1).astype(int)
df['night']=df.hr.isin([22,23,0,1,2,3]).astype(int)
df['mins_since_last']=df.mins_since_last.fillna(99999)
for col in ['category','location']: df[col]=df[col].astype('category')
feats=['amount','lamt','hr','dow','n_1h','n_24h','amt_24h','avg_amt_30','amt_z','new_merchant','new_category','night','mins_since_last','category','location']
tr,va,te=[(df.split==s).values for s in ['train','val','test']]; y=df.label.values; amt=df.amount.values
print('rows',tr.sum(),va.sum(),te.sum(),'| fraud rates',y[tr].mean().round(4),y[va].mean().round(4),y[te].mean().round(4))

# (1) rules: score = number of risk rules hit (transparent, easy to explain)
big=df.amount>=df.loc[tr,'amount'].quantile(0.99)
rules=pd.DataFrame({'high_amt_gt_p99':big,'night_and_online_or_grocery':(df.night==1)&df.category.isin(['shopping_net','misc_net','grocery_pos']),
  'amt_z_gt_4':df.amt_z>4,'burst_n1h_ge_3':df.n_1h>=3,'night_and_amt_gt_300':(df.night==1)&(df.amount>300)}).astype(int)
s_rules=rules.sum(axis=1).values+df.amount.values/1e7   # tiny tiebreak
# (2) isolation forest on train, unsupervised
num=['lamt','hr','n_1h','n_24h','amt_z','new_merchant','new_category','night']
iso=IsolationForest(n_estimators=150,max_samples=100000,contamination='auto',random_state=7,n_jobs=2).fit(df.loc[tr,num].sample(300000,random_state=7))
s_iso=-iso.score_samples(df[num])
# (3) XGBoost
spw=(y[tr]==0).sum()/(y[tr]==1).sum()
xg=xgb.XGBClassifier(n_estimators=700,max_depth=6,learning_rate=.06,subsample=.8,colsample_bytree=.8,min_child_weight=10,scale_pos_weight=spw**0.5,
    tree_method='hist',enable_categorical=True,eval_metric='aucpr',early_stopping_rounds=40,n_jobs=2,random_state=7)
xg.fit(df.loc[tr,feats],y[tr],eval_set=[(df.loc[va,feats],y[va])],verbose=False); s_xgb=xg.predict_proba(df[feats])[:,1]
print('xgb best iter',xg.best_iteration)
scores={'Rules (5 hand-written)':s_rules,'Isolation Forest (unsupervised)':s_iso,'XGBoost (velocity + behavior)':s_xgb}
pd.Series(xg.get_booster().get_score(importance_type='gain')).sort_values(ascending=False).round(1).to_csv('m3_txn_fraud/outputs/xgb_feature_gain.csv',header=['gain'])
met=pd.DataFrame({k:{'AUC_test':roc_auc_score(y[te],s[te]),'PR_AUC_test':average_precision_score(y[te],s[te]),
      'frauds_caught_in_top_1pct':y[te][s[te]>=np.quantile(s[te],.99)].sum()/y[te].sum()} for k,s in scores.items()}).T
met.round(4).to_csv('m3_txn_fraud/outputs/model_metrics.csv'); print(met.round(4))

def outcome(s_, mask, t1, t2):
    """net value of the policy vs approving everything"""
    step=(s_>=t1)&(s_<t2)&mask; dec=(s_>=t2)&mask
    fr=(y==1); gd=~fr
    prevented=STEPUP_FRAUD_STOP*amt[step&fr].sum()+amt[dec&fr].sum()
    rev_lost=INTERCHANGE*(STEPUP_ABANDON*amt[step&gd].sum()+amt[dec&gd].sum())
    cost=STEPUP_COST*step.sum()+DECLINE_ATTRITION*(dec&gd).sum()
    return dict(net=prevented-rev_lost-cost, prevented=prevented, rev_lost=rev_lost, cost=cost,
        step_rate=step.sum()/mask.sum(), decline_rate=dec.sum()/mask.sum(),
        fraud_dollar_detect=(amt[(step|dec)&fr].sum())/amt[mask&fr].sum(), good_decline_rate=(dec&gd).sum()/(mask&gd).sum(),good_stepup_rate=(step&gd).sum()/(mask&gd).sum())
rows=[]
for nm,s in scores.items():
    qs=np.quantile(s[va],[0.90,0.95,0.97,0.98,0.99,0.995,0.998,0.999,1.0])
    best=None
    for t1 in qs[:-1]:
        for t2 in list(qs[1:])+[np.inf]:
            if t2<=t1: continue
            v=outcome(s,va,t1,t2)['net']
            if best is None or v>best[0]: best=(v,t1,t2)
    o=outcome(s,te,best[1],best[2]); o.update(model=nm,policy='two thresholds (step-up + decline)'); rows.append(o)
    # single-action policies for comparison
    b2=max(((outcome(s,va,t,t)['net'],t) for t in qs[:-1]),key=lambda z:z[0])
    o=outcome(s,te,b2[1],b2[1]); o.update(model=nm,policy='decline only'); rows.append(o)
    b3=max(((outcome(s,va,t,np.inf)['net'],t) for t in qs[:-1]),key=lambda z:z[0])
    o=outcome(s,te,b3[1],np.inf); o.update(model=nm,policy='step-up only'); rows.append(o)
res=pd.DataFrame(rows)[['model','policy','net','prevented','rev_lost','cost','fraud_dollar_detect','step_rate','decline_rate','good_decline_rate','good_stepup_rate']]
res['total_fraud_usd_test']=amt[te&(y==1)].sum()
res.round(4).to_csv('m3_txn_fraud/outputs/decision_economics_test.csv',index=False)
pd.set_option('display.width',250); print(res.round(4).to_string(index=False))

# capacity curve: fraud dollars caught vs alert rate
fig,ax=plt.subplots(1,2,figsize=(11,4))
for nm,s in scores.items():
    r=np.linspace(0.0005,0.05,60); cut=[np.quantile(s[te],1-x) for x in r]
    ax[0].plot(r*100,[amt[te&(y==1)&(s>=k)].sum()/amt[te&(y==1)].sum()*100 for k in cut],label=nm)
ax[0].set_xlabel('% of transactions alerted'); ax[0].set_ylabel('% of fraud dollars caught'); ax[0].set_title('Capacity curve (test)'); ax[0].legend(fontsize=7)
t=res[res.policy.str.startswith('two')]; ax[1].bar([m.split(' (')[0] for m in t.model],t.net/1e3); ax[1].set_ylabel('net value, $K'); ax[1].set_title('Net value of best policy (test)')
plt.tight_layout(); plt.savefig('m3_txn_fraud/outputs/txn_fraud.png',dpi=140)
