import numpy as np
np.random.seed(42)
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_loading import bld_data, ext_feats
from gmm import GMM
from hmm import HMM,kmeans,qnt
import pickle

def splt_val(t_dict,v_splt=0.15):

    #split training data into train and validation sets
    n_tr={}
    v_dat=[]
    for dig,seqs in t_dict.items():
        np.random.shuffle(seqs)
        s_idx=int(len(seqs)*(1-v_splt))
        n_tr[dig]=seqs[:s_idx]
        for s in seqs[s_idx:]:
            v_dat.append({"feats":s,"t_dig":int(dig)})
    return n_tr,v_dat

def eval(mdls,ts_dat,cnts=None,m_typ="GMM"):
    crt=0
    tot=len(ts_dat)
    c_mat=np.zeros((10,10),dtype=int)
    for itm in ts_dat:
        x=itm["feats"]
        y_tr=itm["t_dig"]
        if m_typ=="HMM":
            x=qnt(x,cnts)
        mx_sc=-np.inf
        prd=-1
        for d_str,mdl in mdls.items():
            sc=mdl.score(x)
            if sc>mx_sc:
                mx_sc=sc
                prd=int(d_str)
        if prd==y_tr:
            crt+=1
        c_mat[y_tr,prd]+=1
    ac=(crt/tot)*100
    return ac,c_mat,crt

def qnt_dat(t_dat,cnts):
    #convert continuous feature sequences to discrete symbol sequences
    n_dat={}
    for d in t_dat:
        n_dat[d]=[]
        for i in range(len(t_dat[d])):
            n_dat[d].append(qnt(t_dat[d][i],cnts))
    return n_dat

#predict digit from a new audio file using trained models
def predict_digit(audio_path, gmms, hmms=None, cnts=None, m_typ="GMM"):
    feats = ext_feats(audio_path)
    if m_typ == "HMM":
        if hmms is None or cnts is None:
            raise ValueError("HMM inference requires models and codebook")
        obs = qnt(feats,cnts)
        mdls = hmms
    else:
        obs = feats
        mdls = gmms

    best_score = -np.inf
    best_digit = None
    for d_str, mdl in mdls.items():
        score = mdl.score(obs)
        if score > best_score:
            best_score = score
            best_digit = int(d_str)
    return best_digit

#plot confusion matrix with color coding and annotations
def plot_cm(cm,ttl,pth):
    fg,ax=plt.subplots(figsize=(8,7))
    im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(10));ax.set_yticks(range(10))
    ax.set_xticklabels(range(10));ax.set_yticklabels(range(10))
    ax.set_xlabel("pred");ax.set_ylabel("true")
    ax.set_title(ttl)
    for i in range(10):
        for j in range(10):
            ax.text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()*0.5 else "black",fontsize=9)
    plt.colorbar(im,ax=ax)
    plt.tight_layout()
    plt.savefig(pth,dpi=150)
    plt.close()
    print(f"  saved plot: {pth}")

#print detailed per-digit classification metrics and statistics
def prt_mtr(cm,m_nam):
    print(f"\n  per digit results ({m_nam}) -- test set")
    print(f"  {'dig':>5}  {'crt':>7}  {'tot':>5}  {'prec':>10}  {'recl':>8}  {'f1':>8}")
    print("  "+"-"*56)
    for i in range(10):
        tp=cm[i,i]
        fp=np.sum(cm[:,i])-tp
        fn=np.sum(cm[i,:])-tp
        pr=tp/(tp+fp) if (tp+fp)>0 else 0.0
        rc=tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1=2*pr*rc/(pr+rc) if (pr+rc)>0 else 0.0
        tot=tp+fn
        print(f"  {i:>5}  {tp:>7}  {tot:>5}  {pr:>10.3f}  {rc:>8.3f}  {f1:>8.3f}")

if __name__=="__main__":
    d_dir="/Users/krishyadav/Desktop/AI/recordings" 
    
    print("="*49)
    print("  digit recognizer - gmm vs hmm")
    print("="*49)
    
    print("\n[1/5] load data...")
    l_strt=time.time()
    f_tr_dat,ts_dat=bld_data(d_dir)
    print(f"  took {time.time()-l_strt:.2f} sec")
    
    print("\n[2/5] val split 15%...")
    tr_dat,vl_dat=splt_val(f_tr_dat,v_splt=0.15)
    tr_tot=sum(len(v) for v in tr_dat.values())
    print(f"  train: {tr_tot} | val: {len(vl_dat)} | test: {len(ts_dat)}")
    
    print("\n[3/5] train gmm...")
    gmms={}
    g_strt=time.time()
    for d in range(10):
        d_str=str(d)
        g_dat=np.vstack(tr_dat[d_str])
        g=GMM(k=16,m_itr=100) 
        g.fit(g_dat) 
        gmms[d_str]=g
        print(f"  [gmm] dig {d_str}: {len(tr_dat[d_str])} seqs")
    print(f"  [timer] gmm took {time.time()-g_strt:.2f} sec")
    
    #evaluate GMM models on validation and test sets
    g_v_ac,_,_=eval(gmms,vl_dat,m_typ="GMM")
    g_t_ac,g_cm,g_crt=eval(gmms,ts_dat,m_typ="GMM")
    plot_cm(g_cm,"gmm confusion matrix","gmm_cm.png")
    prt_mtr(g_cm,"GMM")

    print("\n[4/5] train hmm...")
    h_strt=time.time()
    print("  building kmeans codebook...")
    a_frms=np.vstack([s for sqs in tr_dat.values() for s in sqs])
    cnts,_=kmeans(a_frms,k=64)
    print("  quantizing data...")
    tr_dat_q=qnt_dat(tr_dat,cnts)
    
    hmms={}
    for d in range(10):
        d_str=str(d)
        h=HMM(n_st=8,n_sym=64,m_itr=50)
        h.fit(tr_dat_q[d_str])
        hmms[d_str]=h
        print(f"  [hmm] dig {d_str}: {len(tr_dat_q[d_str])} seqs")
    print(f"  [timer] hmm (kmns incl) took {time.time()-h_strt:.2f} sec")

    #evaluate HMM models on validation and test sets
    h_v_ac,_,_=eval(hmms,vl_dat,cnts,m_typ="HMM")
    h_t_ac,h_cm,h_crt=eval(hmms,ts_dat,cnts,m_typ="HMM")
    plot_cm(h_cm,"hmm confusion matrix","hmm_cm.png")
    prt_mtr(h_cm,"HMM")
    
    print("\n"+"="*49)
    print("  [5/5] final results")
    print("="*49)
    print(f"  tot test files : {len(ts_dat)}\n")
    print(f"  mdl     val acc    tst acc    crt/tot")
    print(f"  ---     -------    -------    -------")
    print(f"  gmm     {g_v_ac:>6.2f}%    {g_t_ac:>6.2f}%    {g_crt}/{len(ts_dat)}")
    print(f"  hmm     {h_v_ac:>6.2f}%    {h_t_ac:>6.2f}%    {h_crt}/{len(ts_dat)}")
    print()
    btr="HMM" if h_t_ac>=g_t_ac else "GMM"
    print(f"  >>> best mdl: {btr} <<<")
    print("="*49)
    
    #saved trained GMM and HMM models to pickle files
    with open("gmms.pkl","wb") as f: pickle.dump(gmms,f)
    with open("hmms.pkl","wb") as f: pickle.dump({"mdls":hmms,"cnts":cnts},f)
    print("  saved mdls to pkl")