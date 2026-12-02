import pandas as pd, numpy as np, sys, json, warnings; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf
OUT=sys.argv[1]; df=pd.read_pickle(f"{OUT}/orders.pkl"); it=pd.read_pickle(f"{OUT}/items.pkl")
pd.set_option('display.width',220); pd.set_option('display.max_columns',30)
# OBJ3: seller scorecard. Attribute order outcomes to every seller in the order (items-based), dedupe seller-order
so=it[['order_id','seller_id','price']].groupby(['order_id','seller_id']).price.sum().reset_index().merge(df[['order_id','order_status','eligible_delivery','late','review_score','days_late']],on='order_id')
so=so[~so.order_status.isin(['canceled','unavailable'])]
sc=so.groupby('seller_id').agg(orders=('order_id','nunique'),gmv=('price','sum'),deliv_n=('eligible_delivery','sum'),on_time=('late',lambda x:1-x.mean()),review=('review_score','mean'),low=('review_score',lambda x:(x<=2).mean()),rev_n=('review_score','count'))
tot=sc.gmv.sum(); sc['gmv_share']=sc.gmv/tot
print('sellers',len(sc),'orders dist', sc.orders.describe().round(1).to_dict())
for th in [10,30,50,100]: e=sc[sc.deliv_n>=th]; print(th,'n',len(e),'gmv share',round(e.gmv.sum()/tot,3),'orders share',round(e.orders.sum()/sc.orders.sum(),3))
TH=30; e=sc[sc.deliv_n>=TH].copy()
print('eligible stats', e[['on_time','review','low']].describe().round(3))
med_ot=e.on_time.median(); med_rv=e.review.median()
q_ot=e.on_time.quantile(.25); q_rv=e.review.quantile(.25); q_vol=e.orders.quantile(.75)
e['quadrant']=np.select([(e.on_time>=med_ot)&(e.review>=med_rv),(e.on_time<med_ot)&(e.review<med_rv)],['Reliable & well-rated','Late & poorly rated'],'Mixed')
print(e.quadrant.value_counts(), e.groupby('quadrant').gmv.sum()/e.gmv.sum())
pri=e[(e.orders>=q_vol)&((e.on_time<q_ot)|(e.review<q_rv))].sort_values('gmv',ascending=False)
print('priority sellers',len(pri),'gmv share of all',round(pri.gmv.sum()/tot,3),'orders',pri.orders.sum())
print('thresholds: q_ot',round(q_ot,3),'q_rv',round(q_rv,3),'q_vol',q_vol,'median ot',round(med_ot,3),'median rv',round(med_rv,3))
pri2=pri.copy(); pri2['seller']=['S-'+x[:6] for x in pri2.index]
print(pri2[['seller','orders','gmv','on_time','review','low']].head(12).round(3).to_string())
corr=e[['on_time','review']].corr().iloc[0,1]; print('corr ot-review',round(corr,3))
# top10 by gmv scorecard
t10=e.sort_values('gmv',ascending=False).head(10).copy(); t10['seller']=['S-'+x[:6] for x in t10.index]; print(t10[['seller','orders','gmv','gmv_share','on_time','review','low']].round(3).to_string())
e.to_csv(f"{OUT}/seller_scorecard.csv"); pri2.to_csv(f"{OUT}/seller_priority.csv"); t10.to_csv(f"{OUT}/seller_top10.csv")
json.dump({'TH':TH,'n_elig':len(e),'n_all':len(sc),'elig_gmv_share':e.gmv.sum()/tot,'med_ot':med_ot,'med_rv':med_rv,'q_ot':q_ot,'q_rv':q_rv,'q_vol':q_vol,'n_pri':len(pri),'pri_gmv_share':pri.gmv.sum()/tot,'pri_orders':int(pri.orders.sum()),'corr':corr,
  'sd_ot':e.on_time.std(),'sd_rv':e.review.std(),'p10_ot':e.on_time.quantile(.1),'p90_ot':e.on_time.quantile(.9),'p10_rv':e.review.quantile(.1),'p90_rv':e.review.quantile(.9),'quad':e.quadrant.value_counts().to_dict(),'quad_gmv':(e.groupby('quadrant').gmv.sum()/e.gmv.sum()).to_dict()},open(f"{OUT}/seller.json","w"),default=float,indent=1)

# OBJ4 repeat purchase
v=df[~df.order_status.isin(['canceled','unavailable'])].sort_values('order_purchase_timestamp')
END=pd.Timestamp('2018-08-31 23:59:59')  # last full month of reliable data
v=v[v.order_purchase_timestamp<=END]
first=v.groupby('customer_unique_id').head(1).set_index('customer_unique_id')
# next order on a later calendar day (same-day orders treated as same shopping occasion)
v['pday']=v.order_purchase_timestamp.dt.normalize()
fd=first.order_purchase_timestamp.dt.normalize()
v=v.join(fd.rename('first_day'),on='customer_unique_id')
later=v[v.pday>v.first_day].groupby('customer_unique_id').order_purchase_timestamp.min()
sameday=v[(v.pday==v.first_day)].groupby('customer_unique_id').size()
first['next_purchase']=later; first['gap']=(first.next_purchase.dt.normalize()-first.order_purchase_timestamp.dt.normalize()).dt.days
first['sameday_extra']=sameday.reindex(first.index).fillna(1)-1
out={}
print('customers',len(first),'with any later-day order',first.next_purchase.notna().mean().round(4),'sameday multi',(first.sameday_extra>0).mean().round(4))
print('gap quantiles',first.gap.describe(percentiles=[.25,.5,.75,.9]).round(1).to_dict())
for W in [60,90,180,365]:
    el=first[(first.order_purchase_timestamp<=END-pd.Timedelta(days=W))&first.eligible_delivery]
    el=el.assign(rep=(el.gap<=W).astype(int))
    g=el.groupby(el.late.map({0:'On time',1:'Late'})).rep.agg(['size','mean'])
    g['ci']=1.96*np.sqrt(g['mean']*(1-g['mean'])/g['size'])
    out[W]={'n':len(el),'overall':el.rep.mean(),'ontime':g.loc['On time','mean'],'late':g.loc['Late','mean'],'n_on':int(g.loc['On time','size']),'n_late':int(g.loc['Late','size']),'ci_on':g.loc['On time','ci'],'ci_late':g.loc['Late','ci']}
    print(W,{k:round(x,4) if isinstance(x,float) else x for k,x in out[W].items()})
W=90; el=first[(first.order_purchase_timestamp<=END-pd.Timedelta(days=W))&first.eligible_delivery].copy(); el['rep']=(el.gap<=W).astype(int)
# review score preceding repeat: only use review created before next purchase (or no next purchase)
el['rev_ok']=el.review_score.notna()&((el.next_purchase.isna())|(el.review_creation_date<el.next_purchase))
rb=el[el.rev_ok].groupby('review_score').rep.agg(['size','mean']); print(rb.round(4)); rb.to_csv(f"{OUT}/repeat_by_review.csv")
dg=el.assign(dgp=pd.cut(el.days_vs_est,[-999,0,7,999],labels=['On time','1-7 days late','8+ days late'])).groupby('dgp').rep.agg(['size','mean']); print(dg.round(4)); dg.to_csv(f"{OUT}/repeat_by_delay.csv")
# logistic with controls
el['lp']=np.log1p(el.merch); el['lf']=np.log1p(el.freight); top=el.category.value_counts().head(20).index; el['cat']=np.where(el.category.isin(top),el.category,'other')
m=smf.logit('rep ~ late + lp + lf + n_items + C(region) + C(purchase_month) + C(cat)',el).fit(disp=0,cov_type='HC1'); me=m.get_margeff().summary_frame()
print('logit repeat AME late',me.loc['late'].round(5).to_dict())
m2=smf.logit('rep ~ C(review_score) + lp + lf + n_items + C(region) + C(purchase_month) + C(cat)',el[el.rev_ok]).fit(disp=0,cov_type='HC1'); me2=m2.get_margeff().summary_frame(); print(me2.loc[[i for i in me2.index if 'review' in i]].round(4))
out['logit_late']=me.loc['late'].to_dict(); out['logit_rev']=me2.loc[[i for i in me2.index if 'review' in i],'dy/dx'].to_dict()
# cohort table: first purchase month x repeat within 30/60/90
el2=first[first.order_purchase_timestamp<=END-pd.Timedelta(days=90)].copy()
el2['m']=el2.order_purchase_timestamp.dt.to_period('M').astype(str)
coh=el2[el2.m>='2017-01'].groupby('m').apply(lambda x: pd.Series({'new_customers':len(x),'by_30d':(x.gap<=30).mean(),'by_60d':(x.gap<=60).mean(),'by_90d':(x.gap<=90).mean(),'ontime_first':1-x.late.mean()}))
print(coh.round(4).to_string()); coh.to_csv(f"{OUT}/cohort.csv")
out['gap_median']=first.gap.median(); out['any_later']=first.next_purchase.notna().mean(); out['sameday_multi']=(first.sameday_extra>0).mean(); out['n_first']=len(first)
json.dump(out,open(f"{OUT}/repeat.json","w"),default=float,indent=1)
