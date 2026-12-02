import pandas as pd, numpy as np, sys, json
D=sys.argv[1]; OUT=sys.argv[2]; df=pd.read_pickle(f"{OUT}/orders.pkl"); R={}
dl=df[df.eligible_delivery]
# timestamp-based lateness
lt_ts=(dl.order_delivered_customer_date>dl.order_estimated_delivery_date+pd.Timedelta(days=1)-pd.Timedelta(seconds=1)); R['on_time_ts_endofday']=1-lt_ts.mean()
lt_ts2=(dl.order_delivered_customer_date>dl.order_estimated_delivery_date); R['on_time_ts_midnight']=1-lt_ts2.mean()
# first review rule
rv=pd.read_csv(f"{D}/olist_order_reviews_dataset.csv"); rv['t']=pd.to_datetime(rv.review_answer_timestamp)
f=rv.sort_values('t').drop_duplicates('order_id',keep='first')[['order_id','review_score']].rename(columns={'review_score':'r_first'})
m=dl.merge(f,on='order_id'); R['gap_last_rule']=m[m.late==0].review_score.mean()-m[m.late==1].review_score.mean(); R['gap_first_rule']=m[m.late==0].r_first.mean()-m[m.late==1].r_first.mean()
# missing review treatment: worst case missing=1 for late
R['late_missing_review_share']=dl[dl.late==1].review_score.isna().mean(); R['ontime_missing_review_share']=dl[dl.late==0].review_score.isna().mean()
# seller threshold sensitivity
sc=pd.read_csv(f"{OUT}/seller_scorecard.csv")
for th in [30,50,100]: e=sc[sc.deliv_n>=th]; R[f'corr_th{th}']=e[['on_time','review']].corr().iloc[0,1]; R[f'n_th{th}']=len(e)
# multi-seller / multi-item and low reviews among on-time
ot=dl[(dl.late==0)&dl.review_score.notna()]
R['low_ontime_single']=(ot[ot.n_sellers==1].review_score<=2).mean(); R['low_ontime_multi']=(ot[ot.n_sellers>1].review_score<=2).mean()
R['low_ontime_1item']=(ot[ot.n_items==1].review_score<=2).mean(); R['low_ontime_2plus']=(ot[ot.n_items>1].review_score<=2).mean()
R['share_multi_seller_orders']=(df.n_sellers>1).mean(); R['share_multi_item_orders']=(df.n_items>1).mean()
# same-state vs cross-state delivery
R['ontime_same_state']=1-dl[dl.same_state].late.mean(); R['ontime_cross_state']=1-dl[~dl.same_state].late.mean(); R['days_same']=dl[dl.same_state].delivery_days.median(); R['days_cross']=dl[~dl.same_state].delivery_days.median()
# Nov 2017 & Feb-Mar 2018 lateness
mm=dl.groupby('purchase_month').late.mean(); R['late_by_month']=mm[(mm.index>='2017-01')&(mm.index<='2018-08')].round(4).to_dict()
print(json.dumps(R,indent=1,default=float)); json.dump(R,open(f"{OUT}/robust.json","w"),default=float,indent=1)
