"""Compare three approaches on a time-based split and pick the winner on net value (PTI-style).

  M0 incumbent : LendingClub's own interest rate as the score (what the business already had)
  M1 tree      : shallow decision tree on the top XGBoost features (explainable rules)
  M2 xgboost   : gradient boosting with native class weighting (scale_pos_weight)
  M3 xgboost   : same, with positives also weighted by dollar loss

Split (by issue date, no random shuffling):
  train 2012-01..2015-12 | validation 2016 (tune + choose threshold) | test 2017-01..2017-09 (report)
"""
import sys, json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

# ---- business assumptions (explicit, change them and rerun) ----
REVIEW_COST   = 40.0   # $ per pended application (manual verification)
STOP_RATE     = 0.50   # share of a pended bad loan's loss that the review prevents
FRICTION_COST = 150.0   # $ per good customer who gets pended (abandonment / lost margin)

df = pd.read_parquet(sys.argv[1]); df['issue_dt'] = pd.to_datetime(df['issue_dt'])
df['emp_length'] = df['emp_length'].astype(str).str.extract(r'(\d+)').astype(float)
df.loc[df['emp_length'].isna(), 'emp_length'] = -1
df['term'] = df['term'].astype(str).str.extract(r'(\d+)').astype(float)
grade_map = {g:i for i,g in enumerate('ABCDEFG')}
df['grade_n'] = df['grade'].map(grade_map)
cats = ['home_ownership','verification_status','purpose','initial_list_status']
num = ['loan_amnt','term','int_rate','installment','grade_n','emp_length','annual_inc','dti','delinq_2yrs',
       'inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','fico_range_low',
       'credit_hist_months','loan_to_income','pmt_to_income']
X = pd.concat([df[num], pd.get_dummies(df[cats], dtype=float)], axis=1)
y = df['early_default'].values
loss = np.where(y==1, df['net_loss_if_bad'].values, 0.0)
tr = (df.issue_dt < '2016-01-01').values
va = ((df.issue_dt >= '2016-01-01') & (df.issue_dt < '2017-01-01')).values
te = (df.issue_dt >= '2017-01-01').values
print('rows train/val/test:', tr.sum(), va.sum(), te.sum(), '| EPD rate:', y[tr].mean().round(4), y[va].mean().round(4), y[te].mean().round(4))

# ---- M2 XGBoost (native imbalance weighting) ----
spw = (y[tr]==0).sum()/(y[tr]==1).sum()
xg = xgb.XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       min_child_weight=50, reg_lambda=5, scale_pos_weight=spw, tree_method='hist',
                       eval_metric='aucpr', early_stopping_rounds=40, n_jobs=2, random_state=7)
xg.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
print('xgb best iteration:', xg.best_iteration, '| scale_pos_weight:', round(spw,1))
# dollar-weighted variant: positives weighted by loss size, so the model cares about big-ticket bads
w = np.where(y[tr]==1, spw*np.clip(loss[tr]/loss[tr][y[tr]==1].mean(), 0.2, 5), 1.0)
xg2 = xgb.XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       min_child_weight=50, reg_lambda=5, tree_method='hist', eval_metric='aucpr',
                       early_stopping_rounds=40, n_jobs=2, random_state=7)
wv = np.where(y[va]==1, spw*np.clip(loss[va]/loss[tr][y[tr]==1].mean(), 0.2, 5), 1.0)
xg2.fit(X[tr], y[tr], sample_weight=w, eval_set=[(X[va], y[va])], sample_weight_eval_set=[wv], verbose=False)
imp = pd.Series(xg.get_booster().get_score(importance_type='gain')).sort_values(ascending=False)
imp.head(15).to_csv('outputs/xgb_top_features.csv', header=['gain'])

# ---- M1 decision tree on top XGBoost features (feature selection -> explainable rules) ----
top = list(imp.index[:8])
dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3000, class_weight={0:1,1:spw/3}, random_state=7)
dt.fit(X.loc[tr, top], y[tr])
open('outputs/decision_tree_rules.txt','w').write(export_text(dt, feature_names=top, show_weights=True))

scores = {
  'M0 incumbent (LC rate)': X['int_rate'].values,
  'M1 decision tree (top-8 features)': dt.predict_proba(X[top])[:,1],
  'M2 XGBoost': xg.predict_proba(X)[:,1],
  'M3 XGBoost (dollar-weighted)': xg2.predict_proba(X)[:,1],
}

def evaluate(s, mask, pend_rate):
    cut = np.quantile(s[mask], 1-pend_rate)
    p = (s[mask] >= cut)
    yy, ll = y[mask], loss[mask]
    caught = (p & (yy==1)).sum(); bads = (yy==1).sum()
    fp = (p & (yy==0)).sum(); goods = (yy==0).sum()
    net = STOP_RATE*ll[p].sum() - REVIEW_COST*p.sum() - FRICTION_COST*fp
    return dict(pend_rate=pend_rate, detection_rate=caught/bads, false_positive_rate=fp/goods,
                precision=caught/max(p.sum(),1), loss_prevented=STOP_RATE*ll[p].sum(), net_value=net, cut=cut)

grid = np.round(np.arange(0.005, 0.301, 0.005), 3)
rows, best = [], {}
for name, s in scores.items():
    # choose pend rate on VALIDATION by max net value, then report that same policy on TEST
    v = [evaluate(s, va, r) for r in grid]
    bv = max(v, key=lambda d: d['net_value'])
    # apply the validation score cut-off (not a re-ranked cut) to test, like production would
    p = s[te] >= bv['cut']; yy, ll = y[te], loss[te]
    caught=(p&(yy==1)).sum(); fp=(p&(yy==0)).sum()
    net = STOP_RATE*ll[p].sum() - REVIEW_COST*p.sum() - FRICTION_COST*fp
    best[name] = dict(chosen_on_validation_pend_rate=bv['pend_rate'],
        test_pend_rate=float(p.mean()), test_detection_rate=float(caught/(yy==1).sum()),
        test_false_positive_rate=float(fp/(yy==0).sum()), test_precision=float(caught/max(p.sum(),1)),
        test_loss_prevented_usd=float(STOP_RATE*ll[p].sum()), test_net_value_usd=float(net),
        test_roc_auc=float(roc_auc_score(yy, s[te])), test_pr_auc=float(average_precision_score(yy, s[te])))
    for r in grid:
        d = evaluate(s, te, r); d['model']=name; rows.append(d)
pd.DataFrame(rows).drop(columns='cut').to_csv('outputs/test_curve_by_pend_rate.csv', index=False)
res = pd.DataFrame(best).T; res.to_csv('outputs/model_comparison_test.csv')
json.dump(best, open('outputs/model_comparison_test.json','w'), indent=2)
print(res.round(4).to_string())

# ---- sensitivity: does the winner change if the cost assumptions change? ----
sens=[]
for rc,fc,sr in [(40,150,0.5),(25,75,0.5),(75,300,0.5),(40,150,0.3),(40,150,0.7)]:
    REVIEW_COST, FRICTION_COST, STOP_RATE = rc, fc, sr
    out={'review_cost':rc,'friction_cost':fc,'stop_rate':sr}
    for name, s_ in scores.items():
        v=[evaluate(s_, va, r) for r in grid]; bv=max(v,key=lambda d:d['net_value'])
        p=s_[te]>=bv['cut']; yy,ll=y[te],loss[te]; fp=(p&(yy==0)).sum()
        out[name]=round((STOP_RATE*ll[p].sum()-rc*p.sum()-fc*fp)/1e6,2)
    out['winner']=max(scores,key=lambda k:out[k]); sens.append(out)
pd.DataFrame(sens).to_csv('outputs/sensitivity_net_value_usd_m.csv',index=False); print(pd.DataFrame(sens).to_string(index=False))
REVIEW_COST, FRICTION_COST, STOP_RATE = 40.0, 150.0, 0.5

# ---- stability check: XGBoost AUC by quarter on out-of-time data ----
q = df.loc[va|te, ['issue_dt']].copy(); q['s']=scores['M3 XGBoost (dollar-weighted)'][va|te]; q['y']=y[va|te]
q['qtr']=q.issue_dt.dt.to_period('Q').astype(str)
stab = q.groupby('qtr').apply(lambda g: pd.Series({'loans':len(g),'epd_rate':g.y.mean(),'auc':roc_auc_score(g.y,g.s)}))
stab.to_csv('outputs/xgb_stability_by_quarter.csv'); print(stab.round(3))

# ---- charts ----
cv = pd.DataFrame(rows)
fig, ax = plt.subplots(1,2, figsize=(12,4.2))
for n,g in cv.groupby('model'):
    ax[0].plot(g.pend_rate*100, g.detection_rate*100, label=n)
    ax[1].plot(g.pend_rate*100, g.net_value/1e6, label=n)
ax[0].set_xlabel('% of applications pended'); ax[0].set_ylabel('% of early defaults caught'); ax[0].set_title('Detection vs pend volume (test, 2017)')
ax[1].set_xlabel('% of applications pended'); ax[1].set_ylabel('Net value, $M'); ax[1].set_title('Net value vs pend volume (test, 2017)')
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig('outputs/model_selection_curves.png', dpi=140)
