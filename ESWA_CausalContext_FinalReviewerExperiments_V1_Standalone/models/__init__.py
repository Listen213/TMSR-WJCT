from .tmsr import TMSRNet
from .uatfsn_reimpl import UATFSNReimpl
from .lhknet_reimpl import LHKNetReimpl, lhk_loss
from .generic_baselines import CRNN, make_resnet18, make_efficientnet_b0

def build_model(name,num_classes,cfg=None):
    name=str(name).lower(); cfg=cfg or {}
    if name=='tmsr': return TMSRNet(num_classes=num_classes)
    if name=='uatfsn_reimpl':
        u=(cfg.get('modern_baselines') or {}).get('uatfsn',{})
        return UATFSNReimpl(num_classes=num_classes,base_tau=int(u.get('base_tau',32)),kernel=int(u.get('kernel',3)))
    if name=='lhknet_reimpl':
        l=(cfg.get('modern_baselines') or {}).get('lhknet',{})
        return LHKNetReimpl(num_classes=num_classes,stem_channels=int(l.get('stem_channels',32)),branch_channels=tuple(l.get('branch_channels',[52,88,144])),expansion=float(l.get('expansion',2.0)),dropout=float(l.get('dropout',0.2)))
    if name=='crnn': return CRNN(num_classes)
    if name=='resnet18': return make_resnet18(num_classes)
    if name=='efficientnet_b0': return make_efficientnet_b0(num_classes)
    raise ValueError(name)
