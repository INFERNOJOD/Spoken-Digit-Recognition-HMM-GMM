import os
import librosa
import numpy as np

def ext_feats(path,n_mfcc=13):

    #load audio natively
    y,sr=librosa.load(path,sr=None)

    #apply pre-emphasis filter to boost high frequencies
    y_filt=np.append(y[0],y[1:]-0.97*y[:-1])

    #extract mel-frequency cepstral coefficients from filtered audio
    m=librosa.feature.mfcc(y=y_filt,sr=sr,n_mfcc=n_mfcc,n_fft=400,hop_length=160)

    #compute first and second order delta features
    d1=librosa.feature.delta(m,order=1,width=5)
    d2=librosa.feature.delta(m,order=2,width=5)

    #combine MFCCs, deltas, and double deltas into feature matrix
    comb_feats=np.vstack((m,d1,d2)).T

    #apply cepstral mean and variance normalization per utterance
    mn=np.mean(comb_feats,axis=0)
    sd=np.std(comb_feats,axis=0)+1e-8
    norm_feats=(comb_feats-mn)/sd
    return norm_feats

def bld_data(d_dir):

    #initialize dictionary to store training data for each digit
    tr_dat={str(i):[] for i in range(10)} 
    ts_dat=[] 
    for fn in os.listdir(d_dir):
        if fn.endswith(".wav"):
            pth=os.path.join(d_dir,fn)
            pts=fn.split('_') 
            dig=pts[0]
            spk=pts[1] 
            feats=ext_feats(pth)
            if "speaker6" in spk:
                ts_dat.append({"feats":feats,"t_dig":int(dig)})
            else:
                tr_dat[dig].append(feats)
    return tr_dat,ts_dat