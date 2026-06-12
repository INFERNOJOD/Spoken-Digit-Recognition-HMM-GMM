import numpy as np

#mathematical helper functions for various computations
def l_s_exp(a,axs=None,k_dims=False):
    a_mx=np.max(a,axis=axs,keepdims=True)
    out=np.log(np.sum(np.exp(a-a_mx),axis=axs,keepdims=True)+1e-100)+a_mx
    if not k_dims:
        out=out.squeeze(axis=axs) if axs is not None else out.squeeze()
    return out

#k-means clustering and vector quantization functions
def kmeans(x,k,m_itr=100,tl=1e-4):
    n_smp,n_fts=x.shape
    cnts=np.empty((k,n_fts))
    cnts[0]=x[np.random.randint(n_smp)]
    for i in range(1,k):
        dsts=np.min(np.sum((x[:,np.newaxis,:]-cnts[:i][np.newaxis,:,:])**2,axis=2),axis=1)
        prbs=dsts/np.sum(dsts)
        nxt_idx=np.random.choice(n_smp,p=prbs)
        cnts[i]=x[nxt_idx]
    lbls=np.zeros(n_smp)

    #perform expectation-maximization loop for k-means clustering
    for _ in range(m_itr):
        dsts=np.sum((x[:,np.newaxis,:]-cnts[np.newaxis,:,:])**2,axis=2)
        n_lbls=np.argmin(dsts,axis=1)
        n_cnts=np.zeros_like(cnts)
        for i in range(k):
            pts=x[n_lbls==i]
            if len(pts)>0:
                n_cnts[i]=np.mean(pts,axis=0)
            else:
                n_cnts[i]=cnts[i]
        if np.max(np.linalg.norm(n_cnts-cnts,axis=1))<tl:
            lbls=n_lbls
            break
        cnts=n_cnts
        lbls=n_lbls
    return cnts,lbls

def qnt(x,cnts):

    #quantize input vectors to nearest centroid indices
    dsts=np.sum((x[:,np.newaxis,:]-cnts[np.newaxis,:,:])**2,axis=2)
    return np.argmin(dsts,axis=1)

#discrete Hidden Markov Model implementation class
class HMM:
    def __init__(self,n_st=5,n_sym=32,m_itr=30,tl=1e-4):
        self.n_st=n_st
        self.n_sym=n_sym
        self.m_itr=m_itr
        self.tl=tl
        self.l_pi=None
        self.l_a=None
        self.l_b=None

    def _init_p(self,seqs):
        k=self.n_st
        c=self.n_sym

        #initialize strict left-to-right transition topology
        self.l_pi=np.full(k,-np.inf)
        self.l_pi[0]=0.0

        #initialize transition probability matrix
        a=np.zeros((k,k))
        for i in range(k):
            if i<k-1:
                a[i,i]=0.6
                a[i,i+1]=0.4
            else:
                a[i,i]=1.0
        self.l_a=np.log(a+1e-100)

        #initialize emission probability distributions with mixing
        b=np.random.dirichlet(np.ones(c),size=k)
        a_sym=np.concatenate(seqs)
        cnt=np.bincount(a_sym,minlength=c).astype(float)
        cnt/=(cnt.sum()+1e-100)
        b=0.5*b+0.5*cnt[np.newaxis,:]
        b/=b.sum(axis=1,keepdims=True)
        self.l_b=np.log(b+1e-100)

    def _forward(self,obs):
        t=len(obs)
        k=self.n_st
        l_al=np.full((t,k),-np.inf)
        l_al[0]=self.l_pi+self.l_b[:,obs[0]]
        for i in range(1,t):
            l_al[i]=l_s_exp(l_al[i-1][:,np.newaxis]+self.l_a,axs=0)+self.l_b[:,obs[i]]
        l_lik=l_s_exp(l_al[-1])
        return l_al,l_lik

    def _backward(self,obs):
        t=len(obs)
        k=self.n_st
        l_bt=np.full((t,k),-np.inf)
        l_bt[-1]=0.0
        for i in range(t-2,-1,-1):
            l_bt[i]=l_s_exp(self.l_a+self.l_b[:,obs[i+1]][np.newaxis,:]+l_bt[i+1][np.newaxis,:],axs=1)
        return l_bt

    def fit(self,seqs):
        self._init_p(seqs)
        k=self.n_st
        c=self.n_sym
        p_ll=-np.inf
        for itr in range(self.m_itr):
            a_n=np.zeros((k,k))
            a_d=np.zeros(k)
            b_n=np.zeros((k,c))
            t_ll=0.0
            for obs in seqs:
                t=len(obs)
                l_al,ll=self._forward(obs)
                l_bt=self._backward(obs)
                t_ll+=ll
                #gamma
                l_gm=l_al+l_bt
                l_gm-=l_s_exp(l_gm,axs=1,k_dims=True)
                gm=np.exp(l_gm)
                #xi
                l_b_nxt=self.l_b[:,obs[1:]].T
                l_xi=(l_al[:-1,:,np.newaxis]+self.l_a[np.newaxis,:,:]+l_b_nxt[:,np.newaxis,:]+l_bt[1:,np.newaxis,:])
                l_xi-=l_s_exp(l_xi.reshape(t-1,-1),axs=1)[:,np.newaxis,np.newaxis]
                xi=np.exp(l_xi)

                #accumulate sufficient statistics for parameter updates
                a_n+=np.sum(xi,axis=0)
                a_d+=np.sum(gm[:-1],axis=0)
                for i in range(t):
                    b_n[:,obs[i]]+=gm[i]

            #perform M-step update for transition parameters
            for i in range(k):
                rw=a_n[i]/(a_d[i]+1e-100)
                rw[:i]=0.0
                r_sum=np.sum(rw)
                if r_sum>0:
                    self.l_a[i]=np.log(rw/r_sum+1e-100)

            #perform M-step update for emission parameters
            b_n+=1e-6
            b_n/=np.sum(b_n,axis=1,keepdims=True)
            self.l_b=np.log(b_n)
            #check for convergence of log-likelihood
            a_ll=t_ll/len(seqs)
            if abs(a_ll-p_ll)<self.tl:
                break
            p_ll=a_ll

    def score(self,obs):
        _,ll=self._forward(obs)
        return ll
        