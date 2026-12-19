from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
CLASS_NAMES=list('ABCDE')

def classification_metrics(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=int)
    acc=float(accuracy_score(y,p))
    pr,rc,f1,_=precision_recall_fscore_support(y,p,labels=list(range(5)),average='macro',zero_division=0)
    pc,rr,ff,sup=precision_recall_fscore_support(y,p,labels=list(range(5)),average=None,zero_division=0)
    cm=confusion_matrix(y,p,labels=list(range(5)))
    return {
      'n':int(len(y)),'accuracy':acc,'macro_precision':float(pr),'macro_recall':float(rc),'macro_f1':float(f1),
      'per_class':{CLASS_NAMES[i]:{'precision':float(pc[i]),'recall':float(rr[i]),'f1':float(ff[i]),'support':int(sup[i])} for i in range(5)},
      'confusion_matrix':cm.tolist(),
      'average4':float((acc+pr+rc+f1)/4.0),
    }

def recording_balanced_accuracy(y,p,rid):
    y=np.asarray(y); p=np.asarray(p); rid=np.asarray(rid)
    vals=[]
    for r in sorted(set(rid.tolist())):
        q=np.where(rid==r)[0]; vals.append(float(np.mean(y[q]==p[q])))
    return float(np.mean(vals)) if vals else 0.0
