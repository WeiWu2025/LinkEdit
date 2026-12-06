"""Independent hierarchical cone geometry; no trainer, LLM, or OPD imports."""
import math
import torch

K = .1
R_MIN = K/(.5+math.hypot(.5,K))


def exp0(v):
    n=v.norm(dim=-1,keepdim=True)
    return v/n.clamp_min(1e-12)*torch.tanh(n).clamp_max(1-1e-7)


def legal_map(v):
    """Common differentiable annulus map, independent of node role.

    Direction is unchanged; radius is R_MIN+.005 + (.85-R_MIN-.005)*tanh(||v||).
    Zero direction is undefined and rejected, never assigned a fake cone.
    """
    n=v.norm(dim=-1,keepdim=True)
    if not bool(torch.isfinite(v).all()) or not bool(torch.isfinite(n).all()) or bool((n<=1e-12).any()):
        raise ValueError('Nonfinite or zero direction cannot define legal cone mapping')
    low=R_MIN+.005
    radius=low+(.85-low)*torch.tanh(n)
    # Equivalent to exp0(atanh(radius)*v/||v||), without redundant exp/log.
    return radius*v/n


def exterior(x,y):
    """Broadcast paired exterior angle, finite derivatives at numerical endpoints."""
    x2,y2=x.square().sum(-1),y.square().sum(-1)
    dot=(x*y).sum(-1)
    d2=(x-y).square().sum(-1)
    denom=x2.clamp_min(1e-24).sqrt()*d2.clamp_min(1e-24).sqrt()*(
        d2+(1-x2)*(1-y2)).clamp_min(1e-24).sqrt()
    cosine=(dot*(1+x2)-x2*(1+y2))/denom
    a=torch.acos(cosine.clamp(-1+1e-12,1-1e-12))
    return torch.where(d2<=1e-24,torch.zeros_like(a),a)


def aperture(x):
    r=x.norm(dim=-1)
    if bool(((r<R_MIN)|(r>=1)|~torch.isfinite(r)).any()):
        raise ValueError('Illegal hierarchical cone apex')
    return torch.asin((K*(1-r.square())/r).clamp(0,1-1e-12))


def clearance(parent,child):
    return exterior(parent,child)-aperture(parent)


def score_points(g,old,new,q,exclusive, *, enabled=True,alpha=.05,beta=.20,tau=.1):
    """Same mapped nodes for anchors/queries. q[T,D], anchors[J,D]."""
    if not enabled:
        return {'corruption':torch.zeros(len(q),dtype=q.dtype,device=q.device)}
    if not (0<alpha<beta and tau>0):
        raise ValueError('Require beta>alpha>0 and tau>0')
    if g.shape!=old.shape or old.shape!=new.shape or not len(g):
        raise ValueError('General/Old/New shapes must agree and be nonempty')
    if q.ndim!=2 or q.shape[1]!=g.shape[1] or exclusive.shape!=(len(g),):
        raise ValueError('Query/mask shape mismatch')
    if not all(bool(torch.isfinite(x).all()) for x in (g,old,new,q)):
        raise ValueError('Nonfinite cone inputs')
    pg,po,pn=(aperture(x) for x in (g,old,new))
    ag=torch.relu(1-exterior(g[None],q[:,None])/pg)
    ao=torch.relu(1-exterior(old[None],q[:,None])/po)
    an=torch.relu(1-exterior(new[None],q[:,None])/pn)
    dn=torch.relu(clearance(new[None],q[:,None]))
    bn=dn/(dn+tau)
    pairs=bn*(alpha*ag+beta*exclusive*ao)
    return {'corruption':pairs.max(-1).values,'per_rewrite':pairs,
            'general_activation':ag,'old_activation':ao,'new_activation':an,
            'new_deviation':bn,'both_active':(ao>0)&(an>0),
            'old_outside_general':(ao>0)&(ag==0),
            'new_outside_general':(an>0)&(ag==0)}
