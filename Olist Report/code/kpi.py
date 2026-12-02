import pandas as pd, numpy as np, sys, json
OUT=sys.argv[1]; df=pd.read_pickle(f"{OUT}/orders.pkl"); it=pd.read_pickle(f"{OUT}/items.pkl")
R={}
dl=df[df.eligible_delivery]
R['on_time_rate']=1-dl.late.mean(); R['n_eligible']=len(dl)
R['delivery_days_mean']=dl.delivery_days.mean(); R['delivery_days_median']=dl.delivery_days.median(); R['delivery_p90']=dl.delivery_days.quantile(.9)
R['est_days_median']=dl.est_days.median(); R['days_vs_est_median']=dl.days_vs_est.median()
lt=dl[dl.late==1]; R['n_late']=len(lt); R['days_late_mean_late']=lt.days_late.mean(); R['days_late_median_late']=lt.days_late.median()
rs=df.review_score.dropna(); R['review_mean']=rs.mean(); R['low_share']=(rs<=2).mean(); R['n_reviews']=len(rs); R['five_share']=(rs==5).mean()
nd=df[df.order_status.isin(['canceled','unavailable'])==False]
ok=df[(df.order_status!='canceled')&(df.order_status!='unavailable')&df.merch.notna()]
R['aov_merch']=ok.merch.mean(); R['aov_median']=ok.merch.median(); R['freight_mean']=ok.freight.mean(); R['freight_share']=ok.freight.sum()/ok.merch.sum(); R['n_aov']=len(ok)
R['gmv_total']=ok.merch.sum()
cu=df.groupby('customer_unique_id').order_id.nunique(); R['customers']=len(cu); R['share_one_order']=(cu==1).mean(); R['mean_orders_per_cust']=cu.mean()
R['freq_dist']=cu.value_counts().sort_index().head(6).to_dict()
# concentration (sellers, categories) on non-canceled items
iv=it.merge(df[['order_id','order_status']],on='order_id'); iv=iv[~iv.order_status.isin(['canceled','unavailable'])]
sg=iv.groupby('seller_id').price.sum().sort_values(ascending=False); n=len(sg)
R['n_sellers_active']=n
for q in [0.01,0.05,0.10,0.20]: R[f'top{int(q*100)}pct_sellers_share']=sg.head(max(1,int(round(n*q)))).sum()/sg.sum()
x=np.sort(sg.values); cum=np.cumsum(x)/x.sum(); R['seller_gini']=1-2*np.trapezoid(np.r_[0,cum],dx=1/len(x))
cg=iv.groupby('category').price.sum().sort_values(ascending=False); R['n_categories']=len(cg)
R['top5_cat_share']=cg.head(5).sum()/cg.sum(); R['top10_cat_share']=cg.head(10).sum()/cg.sum()
R['top_cats']=(cg.head(10)/cg.sum()).round(4).to_dict()
lor=pd.DataFrame({'pct_sellers':np.linspace(0,1,101)}); xs=np.r_[0,cum]; lor['pct_gmv']=np.interp(lor.pct_sellers,np.linspace(0,1,len(xs)),xs)
# Lorenz from top: share of GMV held by top k% sellers
desc=np.cumsum(sg.values)/sg.sum(); lor['top_share']=[0]+[desc[max(0,int(round(n*q))-1)] for q in lor.pct_sellers[1:]]
lor.to_csv(f"{OUT}/lorenz.csv",index=False)
print(json.dumps(R,indent=1,default=float))
json.dump(R,open(f"{OUT}/kpi.json","w"),default=float,indent=1)
