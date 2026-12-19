from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
CLASS_NAMES=['Motor1_4p5HP','Motor2_18HP','Motor3_8HP','Motor4_3p6HP']

def classification_metrics(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=int); labels=list(range(len(CLASS_NAMES)))
    acc=float(accuracy_score(y,p))
    pr,rc,f1,_=precision_recall_fscore_support(y,p,labels=labels,average='macro',zero_division=0)
    pc,rr,ff,sup=precision_recall_fscore_support(y,p,labels=labels,average=None,zero_division=0)
    cm=confusion_matrix(y,p,labels=labels)
    return {'n':int(len(y)),'accuracy':acc,'macro_precision':float(pr),'macro_recall':float(rc),'macro_f1':float(f1),
      'per_class':{CLASS_NAMES[i]:{'precision':float(pc[i]),'recall':float(rr[i]),'f1':float(ff[i]),'support':int(sup[i])} for i in labels},
      'confusion_matrix':cm.tolist(),'average4':float((acc+pr+rc+f1)/4.0)}

def group_balanced_accuracy(y,p,g):
    y=np.asarray(y);p=np.asarray(p);g=np.asarray(g);vals=[]
    for k in sorted(set(g.tolist())):
        q=np.where(g==k)[0]
        if len(q):vals.append(float(np.mean(y[q]==p[q])))
    return float(np.mean(vals)) if vals else 0.0

def recording_balanced_accuracy(y,p,rid): return group_balanced_accuracy(y,p,rid)
def vessel_balanced_accuracy(y,p,vid): return group_balanced_accuracy(y,p,vid)  # shared-code alias = configuration-balanced here
