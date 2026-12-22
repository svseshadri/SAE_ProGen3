"""Exact bounded-memory signed-cosine matching and support-aware assessment."""
import numpy as np
import torch

def unit_directions(x):
    x=torch.as_tensor(x,dtype=torch.float32)
    if x.ndim!=2 or not torch.isfinite(x).all() or (x.norm(dim=1)==0).any():raise ValueError('Finite nonzero direction rows required')
    return x/x.norm(dim=1,keepdim=True)

@torch.no_grad()
def nearest_directions(a,b,query_chunk=512,candidate_chunk=4096):
    a=unit_directions(a);b=unit_directions(b).to(a.device)
    if len(b)<2 or query_chunk<1 or candidate_chunk<1 or a.shape[1]!=b.shape[1]:raise ValueError('Invalid direction comparison')
    scores=[];indices=[]
    for start in range(0,len(a),query_chunk):
        q=a[start:start+query_chunk];best=q.new_full((len(q),2),-torch.inf);ids=torch.full((len(q),2),len(b),device=a.device,dtype=torch.long)
        for j in range(0,len(b),candidate_chunk):
            sim=q@b[j:j+candidate_chunk].T;v,i=sim.max(1);sim.scatter_(1,i[:,None],-torch.inf);v2,i2=sim.max(1);vals=torch.stack([v,v2],1);ix=torch.stack([i+j,i2+j],1)
            allv=torch.cat([best,vals],1);alli=torch.cat([ids,ix],1);order=alli.argsort(dim=1,stable=True);allv=allv.gather(1,order);alli=alli.gather(1,order);order=allv.argsort(dim=1,descending=True,stable=True)[:,:2];best=allv.gather(1,order);ids=alli.gather(1,order)
        scores.append(best.cpu().numpy());indices.append(ids.cpu().numpy())
    return np.concatenate(scores),np.concatenate(indices)

def reciprocal(a_to_b,b_to_a):
    x=np.asarray(a_to_b);y=np.asarray(b_to_a)
    return y[x]==np.arange(len(x))

def activation_pair(x,y,min_support=10):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid aligned activations')
    ax=x>0;ay=y>0;n=int(ax.sum());m=int(ay.sum());union=int((ax|ay).sum());inter=int((ax&ay).sum());eligible=n>=min_support and m>=min_support and x.std()>0 and y.std()>0
    k=min(10,len(x));top=lambda z:np.lexsort((np.arange(len(z)),-z))[:k]
    return {'support_x':n,'support_y':m,'eligible':eligible,'pearson':float(np.corrcoef(x,y)[0,1]) if eligible else np.nan,'jaccard':inter/union if eligible and union else np.nan,'cooccurrence':inter/len(x),'conditional_cosine':float(x@ y/(np.linalg.norm(x)*np.linalg.norm(y))) if eligible else np.nan,'top10_overlap':len(set(top(x))&set(top(y)))/k if eligible else np.nan,'status':'ASSESSABLE' if eligible else 'INSUFFICIENT_OR_CONSTANT_SUPPORT'}

def verify_panel_separation(a,b):
    if set(a)&set(b):raise ValueError('Correspondence panels overlap')

def sparse_activation_pairs(x,y,min_support=10):
    """Columnwise aligned sparse metrics; unknown/constant pairs remain explicit."""
    if x.shape!=y.shape or x.shape[0]==0:raise ValueError('Aligned sparse activation shapes required')
    if not np.isfinite(x.data).all() or not np.isfinite(y.data).all() or (x.data<0).any() or (y.data<0).any():raise ValueError('Finite nonnegative SAE activations required')
    n=x.shape[0];sx=np.asarray(x.sum(0)).ravel();sy=np.asarray(y.sum(0)).ravel();xx=np.asarray(x.multiply(x).sum(0)).ravel();yy=np.asarray(y.multiply(y).sum(0)).ravel();xy=np.asarray(x.multiply(y).sum(0)).ravel();cx=np.asarray((x>0).sum(0)).ravel();cy=np.asarray((y>0).sum(0)).ravel();inter=np.asarray((x>0).multiply(y>0).sum(0)).ravel();vx=xx-sx*sx/n;vy=yy-sy*sy/n;eligible=(cx>=min_support)&(cy>=min_support)&(vx>1e-10)&(vy>1e-10)
    pearson=np.full(len(sx),np.nan);jaccard=pearson.copy();cosine=pearson.copy();pearson[eligible]=(xy[eligible]-sx[eligible]*sy[eligible]/n)/np.sqrt(vx[eligible]*vy[eligible]);jaccard[eligible]=inter[eligible]/(cx[eligible]+cy[eligible]-inter[eligible]);cosine[eligible]=xy[eligible]/np.sqrt(xx[eligible]*yy[eligible])
    return dict(eligible=eligible,support_x=cx,support_y=cy,pearson=pearson,jaccard=jaccard,conditional_cosine=cosine,cooccurrence=inter/n)
