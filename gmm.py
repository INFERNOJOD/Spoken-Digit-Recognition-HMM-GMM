import numpy as np

#mathematical helper function for log-sum-exp computation
def l_s_exp(a,axs=None,k_dims=False):
    a_mx=np.max(a,axis=axs,keepdims=True)
    out=np.log(np.sum(np.exp(a-a_mx),axis=axs,keepdims=True)+1e-100)+a_mx
    if not k_dims:
        out=out.squeeze(axis=axs) if axs is not None else out.squeeze()
    return out

class GMM:
    def __init__(self,k=16,m_itr=100,tl=1e-4,m_vr=1e-3):
        self.k=k
        self.m_itr=m_itr
        self.tl=tl
        self.m_vr=m_vr
        self.wts=None
        self.mns=None
        self.vrs=None

    def _init_p(self,x):
        n_smp,n_fts=x.shape

        #randomly initialize Gaussian mixture model parameters
        r_idx=np.random.choice(n_smp,self.k,replace=False)
        self.mns=x[r_idx].copy()
        self.wts=np.ones(self.k)/self.k

        #initialize variance using global variance across features
        g_var=np.var(x,axis=0)
        self.vrs=np.array([g_var+self.m_vr for _ in range(self.k)])

    def _c_log_p(self,x):
        n_smp,n_fts=x.shape
        log_p=np.zeros((n_smp,self.k))
        for i in range(self.k):
            df=x-self.mns[i]

            #compute diagonal Gaussian probability density function
            m_dst=np.sum((df**2)/self.vrs[i],axis=1)
            l_det=np.sum(np.log(self.vrs[i]))
            l_pdf=-0.5*(n_fts*np.log(2*np.pi)+l_det+m_dst)
            log_p[:,i]=np.log(self.wts[i]+1e-100)+l_pdf
        return log_p

    def fit(self,x):
        self._init_p(x)
        p_log_l=-np.inf
        for itr in range(self.m_itr):

            #perform expectation step of EM algorithm
            l_p=self._c_log_p(x)
            l_mrg=l_s_exp(l_p,axs=1,k_dims=True)
            l_rsp=l_p-l_mrg
            rsps=np.exp(l_rsp)
            c_log_l=np.sum(l_mrg)

            #check for convergence of log-likelihood
            if abs(c_log_l-p_log_l)<self.tl:
                break
            p_log_l=c_log_l


            #perform maximization step of EM algorithm
            n_k=np.sum(rsps,axis=0)+1e-100
            self.wts=n_k/np.sum(n_k)
            self.mns=(rsps.T@x)/n_k[:,np.newaxis]
            for i in range(self.k):
                df=x-self.mns[i]
                self.vrs[i]=(rsps[:,i]@(df**2))/n_k[i]

                #apply minimum variance floor to prevent singularities
                self.vrs[i]=np.maximum(self.vrs[i],self.m_vr)

    def score(self,x):

        #compute average log-likelihood for the given data
        l_p=self._c_log_p(x)
        l_mrg=l_s_exp(l_p,axs=1)
        return np.sum(l_mrg)/len(x)