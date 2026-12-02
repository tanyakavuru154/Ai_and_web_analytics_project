import pandas as pd, numpy as np, sys, json, warnings; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf
OUT=sys.argv[1]; df=pd.read_pickle(f"{OUT}/orders.pkl")
pd.set_option('display.width',200); pd.set_option('display.max_columns',30)
ok=df[~df.order_status.isin(['canceled','unavailable'])&df.merch.notna()]
# OBJ1 monthly (full months 2017-01..2018-08)
m=ok.groupby('purchase_month').agg(orders=('order_id','size'),gmv=('merch','sum'),aov=('merch','mean')).reset_index()
m=m[(m.purchase_month>='2017-01')&(m.purchase_month<='2018-08')]; m.to_csv(f"{OUT}/monthly.csv",index=False); print(m.to_string())
dl=df[df.eligible_delivery]
def seg(g,key):
    a=ok.groupby(key).agg(orders=('order_id','size'),gmv=('merch','sum'),aov=('merch','mean'),freight=('freight','mean'),customers=('customer_unique_id','nunique'))
    b=dl.groupby(key).agg(on_time=('late',lambda x:1-x.mean()),deliv_days=('delivery_days','median'))
    c=df.groupby(key).agg(review=('review_score','mean'),low=('review_score',lambda x:(x<=2).mean()))
    t=a.join(b).join(c); t['freight_ratio']=ok.groupby(key).freight.sum()/ok.groupby(key).merch.sum(); t['gmv_share']=t.gmv/t.gmv.sum()
    return t.sort_values('gmv',ascending=False)
st=seg(ok,'customer_state'); st.to_csv(f"{OUT}/state.csv"); print(st.round(3).to_string())
rg=seg(ok,'region'); rg.to_csv(f"{OUT}/region.csv"); print(rg.round(3).to_string())
ct=seg(ok,'category'); ct.to_csv(f"{OUT}/category.csv"); print(ct.head(15).round(3).to_string())
# OBJ2 delivery vs review
d2=dl[dl.review_score.notna()].copy()
def grp(x):
    if x<=0: return 'On time'
    if x<=3: return '1-3 days late'
    if x<=7: return '4-7 days late'
    if x<=14: return '8-14 days late'
    return '15+ days late'
d2['delay_group']=d2.days_vs_est.apply(grp)
order=['On time','1-3 days late','4-7 days late','8-14 days late','15+ days late']
g=d2.groupby('delay_group').agg(n=('order_id','size'),mean=('review_score','mean'),sd=('review_score','std'),low=('review_score',lambda x:(x<=2).mean()),five=('review_score',lambda x:(x==5).mean())).reindex(order)
g['ci95']=1.96*g.sd/np.sqrt(g.n); g['low_ci95']=1.96*np.sqrt(g.low*(1-g.low)/g.n); print(g.round(3).to_string()); g.to_csv(f"{OUT}/delay_groups.csv")
dist=pd.crosstab(np.where(d2.late==1,'Late','On time'),d2.review_score,normalize='index'); print(dist.round(3)); dist.to_csv(f"{OUT}/review_dist.csv")
# early-delivery gradient
d2['early_bin']=pd.cut(d2.days_vs_est,[-200,-21,-14,-7,0,3,7,14,200],labels=['21+ early','14-20 early','7-13 early','0-6 early','1-3 late','4-7 late','8-14 late','15+ late'])
eb=d2.groupby('early_bin').agg(n=('order_id','size'),mean=('review_score','mean'),low=('review_score',lambda x:(x<=2).mean())); print(eb.round(3)); eb.to_csv(f"{OUT}/vs_est_bins.csv")
# Regression
top=ok.category.value_counts().head(20).index
d2['cat']=np.where(d2.category.isin(top),d2.category,'other'); d2['lp']=np.log1p(d2.merch); d2['lf']=np.log1p(d2.freight); d2['multi_seller']=(d2.n_sellers>1).astype(int)
d2['low']=(d2.review_score<=2).astype(int); d2['dg']=pd.Categorical(d2.delay_group,categories=order)
f0='review_score ~ late'
f1='review_score ~ late + lp + lf + n_items + multi_seller + C(cat) + C(customer_state) + C(purchase_month) + same_state'
f2='review_score ~ C(dg) + lp + lf + n_items + multi_seller + C(cat) + C(customer_state) + C(purchase_month) + same_state'
res={}
for nm,f in [('raw',f0),('controls',f1),('groups',f2)]:
    mm=smf.ols(f,d2).fit(cov_type='HC1'); res[nm]=mm
    keep=[k for k in mm.params.index if k.startswith('late') or k.startswith('C(dg)') or k in['lp','lf','n_items','multi_seller','same_state[T.True]']]
    print(nm,'N',int(mm.nobs),'R2',round(mm.rsquared,3)); print(pd.DataFrame({'b':mm.params[keep],'se':mm.bse[keep],'p':mm.pvalues[keep]}).round(4))
lg=smf.logit('low ~ late + lp + lf + n_items + multi_seller + C(cat) + C(customer_state) + C(purchase_month) + same_state',d2).fit(disp=0,cov_type='HC1')
me=lg.get_margeff(); s=me.summary_frame(); print('logit AME late', s.loc['late'].round(4).to_dict())
reg={'raw_b':res['raw'].params['late'],'raw_se':res['raw'].bse['late'],'ctl_b':res['controls'].params['late'],'ctl_se':res['controls'].bse['late'],'ctl_n':int(res['controls'].nobs),'ctl_r2':res['controls'].rsquared,
 'groups':{k:[res['groups'].params[k],res['groups'].bse[k]] for k in res['groups'].params.index if k.startswith('C(dg)')},'multi_seller_b':res['controls'].params['multi_seller'],'n_items_b':res['controls'].params['n_items'],
 'logit_ame_late':float(s.loc['late','dy/dx']),'logit_ame_se':float(s.loc['late','Std. Err.'])}
json.dump(reg,open(f"{OUT}/reg.json","w"),indent=1,default=float)
# late rate by region/state for context
print(dl.groupby('region').late.mean().round(3))
d2.to_pickle(f"{OUT}/d2.pkl")
