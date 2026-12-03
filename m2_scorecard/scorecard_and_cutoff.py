"""Module 2: Application scorecard (WoE + logistic) vs gradient boosting, and approval cutoff by expected profit.

Data: Home Credit application_train (307,511 real consumer-credit applications, 8.1% bad).
Method: WoE binning + information value, logistic regression scorecard (600 points = 50:1 odds, 20 points to double odds),
        reason codes, PSI stability, calibration, and champion/challenger vs XGBoost. Cutoff chosen on expected profit.
Excluded on purpose: gender and other protected attributes. Amounts are local currency units.
"""
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import xgboost as xgb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
MARGIN, LGD = 0.12, 0.60   # assumptions: lifetime net margin on credit extended if good; share of exposure lost if bad
df = duckdb.connect().execute("select * from read_parquet('data/app.parquet')").df()
df['yr']=pd.to_datetime(df.application_date).dt.year
df['age']=-df.DAYS_BIRTH/365.25
df['emp_yrs']=np.where(df.DAYS_EMPLOYED>0,np.nan,-df.DAYS_EMPLOYED/365.25)
df['credit_to_income']=df.AMT_CREDIT/df.AMT_INCOME_TOTAL
df['annuity_to_income']=df.AMT_ANNUITY/df.AMT_INCOME_TOTAL
df['credit_to_goods']=df.AMT_CREDIT/df.AMT_GOODS_PRICE
df['term_months']=df.AMT_CREDIT/df.AMT_ANNUITY
df['id_pub_yrs']=-df.DAYS_ID_PUBLISH/365.25
df['phone_chg_yrs']=-df.DAYS_LAST_PHONE_CHANGE/365.25
df['bureau_enq_yr']=df.AMT_REQ_CREDIT_BUREAU_YEAR
num=['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3','age','emp_yrs','credit_to_income','annuity_to_income','credit_to_goods','term_months','AMT_INCOME_TOTAL','AMT_CREDIT','id_pub_yrs','phone_chg_yrs','bureau_enq_yr','OWN_CAR_AGE','REGION_POPULATION_RELATIVE','CNT_CHILDREN']
cat=['NAME_CONTRACT_TYPE','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','NAME_FAMILY_STATUS','NAME_HOUSING_TYPE','OCCUPATION_TYPE','FLAG_OWN_REALTY','REGION_RATING_CLIENT_W_CITY','ORGANIZATION_TYPE']
y=df.TARGET.values
tr=(df.yr<=2019).values; te=(df.yr==2020).values
print('years:',df.yr.value_counts().sort_index().to_dict(),'| bad rate train/test:',y[tr].mean().round(4),y[te].mean().round(4))

# ---------- WoE binning (fit on train only) ----------
def woe_table(x, yv, bins):
    t=pd.DataFrame({'b':bins,'y':yv}).groupby('b',observed=False).y.agg(['sum','count']); t['good']=t['count']-t['sum']
    t['bad']=t['sum']; db=(t.bad+0.5)/(t.bad.sum()+0.5*len(t)); dg=(t.good+0.5)/(t.good.sum()+0.5*len(t))
    t['woe']=np.log(dg/db); t['iv']=(dg-db)*t['woe']; return t
bins_def={}; woe_map={}; iv={}
Xw=pd.DataFrame(index=df.index)
for col in num:
    s=df[col]; q=np.unique(np.nanquantile(s[tr],np.linspace(0,1,11)))
    edges=np.concatenate([[-np.inf],q[1:-1],[np.inf]])
    b=pd.cut(s,edges).astype(object); b=b.where(s.notna(),'MISSING').astype(str)
    t=woe_table(s[tr],y[tr],b[tr]); iv[col]=t.iv.sum(); woe_map[col]=t.woe.to_dict(); bins_def[col]=(edges,)
    Xw[col]=b.map(woe_map[col]).fillna(0)
    t.assign(feature=col).reset_index().to_csv('m2_scorecard/outputs/woe_bins.csv',mode='a',header=not (col==num[0]),index=False)
for col in cat:
    s=df[col].fillna('MISSING'); vc=s[tr].value_counts(); s=s.where(s.isin(vc[vc>=1000].index),'OTHER')
    t=woe_table(s[tr],y[tr],s[tr]); iv[col]=t.iv.sum(); woe_map[col]=t.woe.to_dict()
    Xw[col]=s.map(woe_map[col]).fillna(0)
    t.assign(feature=col).reset_index().to_csv('m2_scorecard/outputs/woe_bins.csv',mode='a',header=False,index=False)
ivs=pd.Series(iv).sort_values(ascending=False); ivs.round(4).to_csv('m2_scorecard/outputs/information_value.csv',header=['IV'])
keep=list(ivs[ivs>=0.02].index); print('features kept (IV>=0.02):',len(keep)); print(ivs.head(10).round(3).to_dict())

# ---------- logistic scorecard ----------
lr=LogisticRegression(C=0.5,max_iter=500); lr.fit(Xw.loc[tr,keep],y[tr])
p_lr=lr.predict_proba(Xw[keep])[:,1]
odds0,pts0,pdo=50,600,20; fac=pdo/np.log(2); off=pts0-fac*np.log(odds0)
score=off+fac*np.log((1-p_lr)/p_lr)
# reason codes: points lost vs best bin for each feature
contrib=Xw[keep]*lr.coef_[0]*(-fac)   # lower WoE*coef => fewer points
best=contrib.max(axis=0)
loss_pts=(best-contrib)
def reasons(i): return ', '.join(loss_pts.iloc[i].sort_values(ascending=False).index[:3])
sample=df.loc[te].sample(5,random_state=3).index
pd.DataFrame({'score':score[sample].round(0),'bad':y[sample],'top_3_reason_codes':[reasons(df.index.get_loc(i)) for i in sample]}).to_csv('m2_scorecard/outputs/reason_code_examples.csv',index=False)
coef=pd.Series(lr.coef_[0],index=keep).round(3); coef.to_csv('m2_scorecard/outputs/scorecard_coefficients.csv',header=['coef'])

# ---------- challenger ----------
Xg=df[num].copy()
for col in cat: Xg[col]=df[col].astype('category')
gb=xgb.XGBClassifier(n_estimators=500,max_depth=4,learning_rate=.04,subsample=.8,colsample_bytree=.7,min_child_weight=30,reg_lambda=5,
                     tree_method='hist',enable_categorical=True,eval_metric='auc',early_stopping_rounds=40,n_jobs=2,random_state=7)
vmask=tr&(df.yr==2019).values; tmask=tr&(df.yr<=2018).values
gb.fit(Xg[tmask],y[tmask],eval_set=[(Xg[vmask],y[vmask])],verbose=False)
p_gb=gb.predict_proba(Xg)[:,1]

def ks(yv,p): f,t,_=roc_curve(yv,p); return (t-f).max()
met={}
for nm,p in [('WoE logistic scorecard',p_lr),('XGBoost challenger',p_gb)]:
    met[nm]={'AUC_test':roc_auc_score(y[te],p[te]),'Gini_test':2*roc_auc_score(y[te],p[te])-1,'KS_test':ks(y[te],p[te]),
             'AUC_train':roc_auc_score(y[tr],p[tr]),'mean_pred_vs_actual_test':p[te].mean()/y[te].mean()}
met=pd.DataFrame(met).T; met.round(4).to_csv('m2_scorecard/outputs/model_metrics.csv'); print(met.round(4))

# ---------- PSI by year (score stability) ----------
def psi(a,b,n=10):
    q=np.quantile(a,np.linspace(0,1,n+1)); q[0],q[-1]=-np.inf,np.inf
    pa=np.histogram(a,q)[0]/len(a); pb=np.histogram(b,q)[0]/len(b); pa=np.clip(pa,1e-4,None); pb=np.clip(pb,1e-4,None)
    return float(((pb-pa)*np.log(pb/pa)).sum())
base=score[(df.yr==2018).values]
pd.DataFrame([{'year':yv,'PSI_vs_2018':psi(base,score[(df.yr==yv).values]),'bad_rate':y[(df.yr==yv).values].mean(),'avg_score':score[(df.yr==yv).values].mean()} for yv in [2018,2019,2020]]).round(4).to_csv('m2_scorecard/outputs/psi_by_year.csv',index=False)

# ---------- cutoff by expected profit (pick on 2019 validation slice, report on 2020) ----------
exposure=df.AMT_CREDIT.values
def profit(p_rank, mask, cut):
    ap=mask&(p_rank<=cut)    # approve if predicted PD <= cut
    return (np.where(y[ap]==0, MARGIN*exposure[ap], -LGD*exposure[ap])).sum(), ap.sum()/mask.sum(), y[ap].mean() if ap.sum() else np.nan
rows=[]
for nm,p in [('WoE logistic scorecard',p_lr),('XGBoost challenger',p_gb)]:
    pd_est=p if nm.startswith('WoE') else p
    grid=np.quantile(pd_est[vmask],np.linspace(0.3,1.0,36))
    vals=[profit(pd_est,vmask,g)[0] for g in grid]; cut=grid[int(np.argmax(vals))]
    pt,ar,br=profit(pd_est,te,cut)
    rows.append({'model':nm,'cutoff_pd':cut,'approval_rate_test':ar,'bad_rate_among_approved':br,'profit_test':pt,'profit_per_applicant':pt/te.sum()})
approve_all=(np.where(y[te]==0,MARGIN*exposure[te],-LGD*exposure[te])).sum()
rows.append({'model':'Approve everyone (no model)','cutoff_pd':np.nan,'approval_rate_test':1.0,'bad_rate_among_approved':y[te].mean(),'profit_test':approve_all,'profit_per_applicant':approve_all/te.sum()})
cut_df=pd.DataFrame(rows); cut_df.round(4).to_csv('m2_scorecard/outputs/cutoff_economics.csv',index=False); print(cut_df.round(4).to_string(index=False))

# ---------- charts ----------
fig,ax=plt.subplots(1,2,figsize=(11,4))
for nm,p in [('Scorecard',p_lr),('XGBoost',p_gb)]:
    qd=pd.qcut(p[te],10,duplicates='drop',labels=False); g=pd.DataFrame({'q':qd,'p':p[te],'y':y[te]}).groupby('q').mean()
    ax[0].plot(g.p*100,g.y*100,'o-',label=nm)
ax[0].plot([0,35],[0,35],'k--',lw=.8); ax[0].set_xlabel('predicted bad rate %'); ax[0].set_ylabel('actual bad rate %'); ax[0].set_title('Calibration by decile (2020 test)'); ax[0].legend()
ivs.head(12)[::-1].plot.barh(ax=ax[1]); ax[1].set_title('Information value (train)')
plt.tight_layout(); plt.savefig('m2_scorecard/outputs/scorecard.png',dpi=140)
