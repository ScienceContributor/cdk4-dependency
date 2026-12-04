import pandas as pd, numpy as np, sys, re
D='data/'; W='work/'
model=pd.read_csv(D+'Model.csv')
print(model.shape); print(model.OncotreePrimaryDisease.value_counts().head(3)); print(model[model.OncotreePrimaryDisease.str.contains('Non-Cancer',na=False)].shape)
hdr=pd.read_csv(D+'GeneEffect.csv',nrows=0).columns
cdk4col=[c for c in hdr if c.startswith('CDK4 (')]; print('ge cols',hdr[0],cdk4col, len(hdr))
ge=pd.read_csv(D+'GeneEffect.csv',usecols=[hdr[0]]+cdk4col,index_col=0); ge.columns=['CDK4']
print('gene effect', ge.shape, ge.CDK4.isna().sum())
expr=pd.read_csv(D+'Expr.csv',index_col=0)
print('expr',expr.shape, expr.index[:3].tolist(), expr.columns[:3].tolist())
sym=expr.columns.str.extract(r'^(.*) \((.*)\)$')
print('unparsed',sym[0].isna().sum())
dup=sym[0].duplicated(keep=False)
print('dup symbols',dup.sum())
expr.to_pickle(W+'expr_raw.pkl'); ge.to_pickle(W+'ge.pkl'); model.to_pickle(W+'model.pkl')
genes=['CCND1','RB1','CDKN2A','CDKN2B','CDK4','CDK6','CCNE1','MDM2','CDKN1A','CCND2','CCND3']
for name,fn in [('cn','CNGene.csv'),('dam','Damaging.csv'),('hot','Hotspot.csv')]:
    h=pd.read_csv(D+fn,nrows=0).columns
    cols=[c for c in h if c.split(' (')[0] in genes]
    df=pd.read_csv(D+fn,usecols=[h[0]]+cols,index_col=0)
    df.columns=[c.split(' (')[0] for c in df.columns]
    print(name, df.shape, h[0], df.index[:2].tolist(), list(df.columns)); print(df.describe().T[['count','mean','min','max']])
    df.to_pickle(W+name+'.pkl')
