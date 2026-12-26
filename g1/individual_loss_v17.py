"""Supervised per-function loss with bounded attributed feedback."""
import math
from torch.nn import functional as F

DEFAULTS = {'direction_weight': 0.0, 'direction_margin': 1.0,
            'neutral_band': 0.1, 'feedback_strength': 0.0,
            'max_feedback_multiplier': 3.0}

def loss_config(spec):
    cfg = dict(DEFAULTS)
    if spec:
        if set(spec)-set(cfg): raise ValueError('unknown loss parameter')
        cfg.update(spec)
    cfg={k:float(v) for k,v in cfg.items()}
    if any(not math.isfinite(v) for v in cfg.values()): raise ValueError('nonfinite loss parameter')
    if cfg['direction_weight']<0 or cfg['direction_margin']<=0 or cfg['neutral_band']<0:
        raise ValueError('invalid direction loss parameters')
    if cfg['feedback_strength']<0 or cfg['max_feedback_multiplier']<1:
        raise ValueError('invalid feedback parameters')
    return cfg

def individual_loss(prediction,target,feedback,cfg,feedback_active):
    if prediction.shape!=target.shape or feedback.shape!=target.shape: raise ValueError('shape mismatch')
    if not prediction.isfinite().all() or not target.isfinite().all() or not feedback.isfinite().all(): raise ValueError('nonfinite input')
    if (feedback.abs()>1).any(): raise ValueError('feedback outside [-1,1]')
    base=(prediction-target).square()
    directional=target.abs()>cfg['neutral_band']
    penalty=F.relu(cfg['direction_margin']-target.sign()*prediction)*directional
    extra=(-feedback).clamp(min=0)*cfg['feedback_strength'] if feedback_active else 0.0
    if feedback_active: extra=extra.clamp(max=cfg['max_feedback_multiplier']-1)
    per_sample=base+cfg['direction_weight']*penalty
    return (per_sample*(1+extra)).mean(), {'mse':base.mean(),'direction_penalty':penalty.mean(),
        'wrong_direction_rate':((prediction*target<0)&directional).float().sum()/directional.float().sum().clamp(min=1)}
