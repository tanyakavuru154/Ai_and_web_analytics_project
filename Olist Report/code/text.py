import pandas as pd, numpy as np, sys, json, re
from unidecode import unidecode
OUT=sys.argv[1]; df=pd.read_pickle(f"{OUT}/orders.pkl")
t=df[df.review_score.notna()].copy()
t['txt']=(t.review_comment_title.fillna('')+' '+t.review_comment_message.fillna('')).str.strip()
t['has']=t.txt.str.len()>=3
print('reviews',len(t),'with text',t.has.mean().round(4))
print(t.groupby('review_score').has.mean().round(3))
t=t[t.has].copy(); t['n']=t.txt.map(lambda s: re.sub(r'\s+',' ',unidecode(s.lower())))
TH={
 'Delivery delay / not received':r'atras|nao (chegou|recebi|foi entregue|entregue|entregaram|veio)|ainda nao|demor(ou|a |ando|ada)|aguardando|nunca chegou|esperando|fora do prazo|passou do prazo|prazo (expirou|vencido|ja passou)|ate agora|cade',
 'Missing or wrong item':r'falt(ou|ando|a um|a o)|incomplet|veio (errad|outr|diferent|so)|errad|diferente d|apenas (um|uma|1)|so (veio|recebi|chegou) (um|uma|1|o|a)|recebi (somente|apenas|so)|nao (veio|recebi) (o|a|os|as) (outr|segund)|pedido (incompleto|errado)|so vier|somente (foi|um|uma|1|veio|chegou)|veio sem|cor diferente|outra cor|na cor errada|recebi outro|metade|nao confere|nao e o mesmo|outro modelo|modelo diferente|(lencol|produto|item|pecas?) (n|nao) veio|veio usad|apenas recebi|recebi (uma|um) (escova|outr)',
 'Product quality / damage':r'(baixa|pessima|ma|pouca|sem) qualidade|qualidade (ruim|baixa|pessima|inferior|duvidosa)|defeit|quebrad|danific|rasgad|estragad|nao funciona|parou de funcionar|amassad|falsificad|nao (e|era) original|pirata|vazand|manchad|descascand|frageis|fragil|avari|inferior|nao (esta|estava) funcionando|mal acabad',
 'Seller / customer service':r'nao (me )?(respond|retorn|deram|da |tive)|sem (resposta|retorno|satisfacao)|(entrei|entro|entrar|tentei) (em )?contato|nenhum(a)? (resposta|retorno|satisfacao)|descaso|pessimo atendimento|atendimento (ruim|pessimo|horrivel)|falta de (respeito|compromisso|informacao)|reclam|sac\b|suporte',
 'Stock-out / order not fulfilled':r'sem estoque|nao (possu|tinha) (o produto|estoque)|fora de estoque|indisponivel|falta de estoque|nao havia estoque',
 'Returns / refund / cancellation':r'devol|reembols|estorn|cancel|troca|dinheiro de volta|ressarc',
 'Praise: fast / on-time delivery':r'(chegou|entregue|entrega) (antes|rapid|super rapid|muito rapid|no prazo|dentro do prazo)|rapid|antes do prazo|no prazo|super rapid',
 'Praise: product / recommend':r'recomendo|otim|excelent|perfeit|adorei|amei|gostei|maravilh|satisfeit|muito bom|bom produto|lindo|top',
}
for k,p in TH.items(): t[k]=t.n.str.contains(p,regex=True)
# 'nao recomendo' is negative: remove from praise
t['Praise: product / recommend']=t['Praise: product / recommend']&~t.n.str.contains(r'nao recomendo|nao gostei|nao satisfeit|nao (e|era) (bom|otim)',regex=True)
# lexicon sentiment
POS=r'\b(otim\w*|excelent\w*|perfeit\w*|adorei|amei|gostei|maravilh\w*|satisfeit\w*|recomendo|bom|boa|lindo|linda|rapid\w*|parabens|top|super)\b'
NEG=r'\b(pessim\w*|ruim|horrivel|lixo|defeit\w*|quebrad\w*|atras\w*|nunca|decepcion\w*|insatisfeit\w*|absurdo|engan\w*|errad\w*|falt\w*|problema\w*|demor\w*|nao)\b'
t['pos']=t.n.str.count(POS); t['neg']=t.n.str.count(NEG)
t['sent']=np.sign(t.pos-t.neg)
print('sentiment vs stars'); print(pd.crosstab(t.review_score,t.sent,normalize='index').round(3))
t['star_grp']=pd.cut(t.review_score,[0,2,3,5],labels=['Low (1-2)','Neutral (3)','High (4-5)'])
t['deliv']=np.where(t.late==1,'Late',np.where(t.late==0,'On time','Not delivered'))
cols=list(TH)
a=t.groupby('star_grp')[cols].mean().T; a['All']=t[cols].mean(); print(a.round(3))
b=t.groupby('deliv')[cols].mean().T; print(b.round(3))
low=t[t.review_score<=2]; print('low-rated with text',len(low)); lt=low.assign(dl=np.where(low.late==1,'Late','On time/other'))
print(lt.groupby('dl')[cols].mean().T.round(3))
lowany=low[cols[:6]].any(axis=1).mean(); print('low-rated covered by any problem theme',round(lowany,3))
a.to_csv(f"{OUT}/themes_by_star.csv"); b.to_csv(f"{OUT}/themes_by_delivery.csv")
# agreement metric: share where lexicon sign matches star group
agree=((t.sent>0)&(t.review_score>=4)|(t.sent<0)&(t.review_score<=2)).sum()/((t.sent!=0)&(t.review_score!=3)).sum(); print('agreement',round(agree,3))
# validation sample
rng=np.random.default_rng(7)
smp=low.sample(40,random_state=7)[['review_score','late','txt']+cols[:6]]
smp.to_csv(f"{OUT}/val_sample.csv")
json.dump({'n_reviews':int(df.review_score.notna().sum()),'n_text':len(t),'text_share':len(t)/df.review_score.notna().sum(),'text_share_by_star':df[df.review_score.notna()].assign(h=lambda x:(x.review_comment_title.fillna('')+x.review_comment_message.fillna('')).str.strip().str.len()>=3).groupby('review_score').h.mean().to_dict(),'agree':agree,'low_text_n':len(low),'low_cover':lowany},open(f"{OUT}/text.json","w"),default=float,indent=1)
t[['review_score','late','txt']+cols].to_pickle(f"{OUT}/text.pkl")
