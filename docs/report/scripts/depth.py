"""How far the number of batches is set by the deepest overlap of the net boxes.
Development designs only, tag final."""
import numpy as np, pandas as pd
S='work/runs/final'
for d in ['ispd18_test5','ispd19_test9','ispd19_test9_metal5']:
    for r in ['ss','ss_pad1','ss_pad2','ss_anbe','full']:
        n=pd.read_csv(f'{S}/{d}/weak/{r}/timed_1/nets.csv')
        a=np.zeros((1600,1600),np.int64)
        cols=['elx','ely','eux','euy']  # the expanded boxes, inclusive
        lx,ly,ux,uy=(n[k].to_numpy() for k in cols)
        np.add.at(a,(lx,ly),1);np.add.at(a,(ux+1,ly),-1);np.add.at(a,(lx,uy+1),-1);np.add.at(a,(ux+1,uy+1),1)
        depth=a.cumsum(0).cumsum(1).max()
        b=n.groupby('batch').size()
        print(d,r,'nets',len(n),'batches',n.batch.nunique(),'deepest overlap',depth,'ratio %.3f'%(n.batch.nunique()/depth),'mean box area %.1f'%((ux-lx+1)*(uy-ly+1)).mean(), 'batches with 1 net',(b==1).sum(),'<=10',(b<=10).sum())
