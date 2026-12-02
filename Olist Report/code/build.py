import pandas as pd, numpy as np, sys
D=sys.argv[1]; OUT=sys.argv[2]
r=lambda n: pd.read_csv(f"{D}/{n}.csv")
o=r('olist_orders_dataset'); c=r('olist_customers_dataset'); it=r('olist_order_items_dataset'); p=r('olist_order_payments_dataset')
rv=r('olist_order_reviews_dataset'); pr=r('olist_products_dataset'); s=r('olist_sellers_dataset'); tr=r('product_category_name_translation')
for col in ['order_purchase_timestamp','order_approved_at','order_delivered_carrier_date','order_delivered_customer_date','order_estimated_delivery_date']:
    o[col]=pd.to_datetime(o[col])
pr=pr.merge(tr,on='product_category_name',how='left')
pr['category']=pr.product_category_name_english.fillna(pr.product_category_name).fillna('unknown')
it=it.merge(pr[['product_id','category']],on='product_id',how='left')
# item aggregation
it['line']=it.price
ia=it.groupby('order_id').agg(n_items=('order_item_id','size'),merch=('price','sum'),freight=('freight_value','sum'),n_sellers=('seller_id','nunique')).reset_index()
# main seller/category: seller with largest merchandise value in the order
ms=it.groupby(['order_id','seller_id']).price.sum().reset_index().sort_values(['order_id','price'],ascending=[True,False]).drop_duplicates('order_id')[['order_id','seller_id']]
mc=it.sort_values(['order_id','price'],ascending=[True,False]).drop_duplicates('order_id')[['order_id','category']]
pa=p.groupby('order_id').agg(payment_total=('payment_value','sum'),installments=('payment_installments','max')).reset_index()
# reviews: keep most recent answered review per order
rv['review_answer_timestamp']=pd.to_datetime(rv.review_answer_timestamp); rv['review_creation_date']=pd.to_datetime(rv.review_creation_date)
rv=rv.sort_values('review_answer_timestamp').drop_duplicates('order_id',keep='last')
reg={'SP':'Southeast','RJ':'Southeast','MG':'Southeast','ES':'Southeast','PR':'South','SC':'South','RS':'South','DF':'Center-West','GO':'Center-West','MT':'Center-West','MS':'Center-West',
 'BA':'Northeast','PE':'Northeast','CE':'Northeast','MA':'Northeast','PB':'Northeast','RN':'Northeast','AL':'Northeast','SE':'Northeast','PI':'Northeast','AM':'North','PA':'North','RO':'North','AC':'North','AP':'North','RR':'North','TO':'North'}
c['region']=c.customer_state.map(reg)
df=o.merge(c,on='customer_id',how='left').merge(ia,on='order_id',how='left').merge(ms,on='order_id',how='left').merge(mc,on='order_id',how='left').merge(pa,on='order_id',how='left')\
  .merge(rv[['order_id','review_score','review_comment_title','review_comment_message','review_creation_date','review_answer_timestamp']],on='order_id',how='left')
s['seller_region']=s.seller_state.map(reg)
df=df.merge(s[['seller_id','seller_state','seller_region']],on='seller_id',how='left')
assert len(df)==len(o)
# derived
df['purchase_month']=df.order_purchase_timestamp.dt.to_period('M').astype(str)
dd=df.order_delivered_customer_date.dt.normalize(); ed=df.order_estimated_delivery_date.dt.normalize(); pdte=df.order_purchase_timestamp.dt.normalize()
df['delivery_days']=(dd-pdte).dt.days
df['est_days']=(ed-pdte).dt.days
df['days_vs_est']=(dd-ed).dt.days
df['days_late']=df.days_vs_est.clip(lower=0)
df['eligible_delivery']=(df.order_status=='delivered')&df.order_delivered_customer_date.notna()&(df.order_delivered_customer_date>=df.order_purchase_timestamp)
df.loc[~df.eligible_delivery,['delivery_days','days_vs_est','days_late']]=np.nan
df['late']=np.where(df.eligible_delivery,(df.days_vs_est>0).astype(float),np.nan)
df['same_state']=(df.customer_state==df.seller_state)
df=df.sort_values('order_purchase_timestamp')
df['order_seq']=df.groupby('customer_unique_id').cumcount()+1
# exclusion log
ex={'total_orders':len(df),'delivered_status':int((df.order_status=='delivered').sum()),
 'delivered_missing_date':int(((df.order_status=='delivered')&df.order_delivered_customer_date.isna()).sum()),
 'impossible_sequence':int(((df.order_status=='delivered')&(df.order_delivered_customer_date<df.order_purchase_timestamp)).sum()),
 'carrier_before_purchase':int((df.order_delivered_carrier_date<df.order_purchase_timestamp).sum()),
 'eligible_delivery':int(df.eligible_delivery.sum()),
 'orders_no_items':int(df.n_items.isna().sum()),'orders_no_review':int(df.review_score.isna().sum()),
 'orders_multi_review_raw':int(pd.read_csv(f"{D}/olist_order_reviews_dataset.csv").order_id.duplicated().sum()),
 'merch_items_total':float(it.price.sum()),'merch_ordertable_total':float(df.merch.sum()),
 'freight_items_total':float(it.freight_value.sum()),'freight_ordertable_total':float(df.freight.sum())}
print(ex)
pd.Series(ex).to_json(f"{OUT}/exclusions.json")
df.to_pickle(f"{OUT}/orders.pkl"); it.to_pickle(f"{OUT}/items.pkl")
