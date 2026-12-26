import pytest, torch
from g1.individual_loss_v17 import individual_loss,loss_config
from g1.feedback_v17 import build_feedback

def test_wrong_sign_has_gradient_and_feedback_cannot_remove_ground_truth():
    p=torch.tensor([-0.2,0.2],requires_grad=True); y=torch.tensor([1.,-1.])
    cfg=loss_config({'direction_weight':1.,'feedback_strength':2.,'max_feedback_multiplier':2.})
    loss,m=individual_loss(p,y,torch.tensor([-1.,1.]),cfg,True)
    loss.backward()
    assert p.grad[0]<0 and p.grad[1]>0 and m['wrong_direction_rate']==1
    plain,_=individual_loss(p,y,torch.zeros_like(y),cfg,False)
    positive,_=individual_loss(p,y,torch.ones_like(y),cfg,True)
    assert torch.equal(plain,positive) and loss>plain

def test_neutral_and_function_specific_regression():
    p=torch.tensor([-.5],requires_grad=True); y=torch.tensor([0.])
    loss,m=individual_loss(p,y,torch.zeros_like(y),loss_config({'direction_weight':2}),False)
    loss.backward()
    assert m['direction_penalty']==0 and p.grad.item()<0
    loss2,_=individual_loss(p.detach(),y,torch.zeros_like(y),loss_config({}),False)
    assert loss2.item()==.25

def evidence(**kw):
    e={'function':'F1','sample_id':'s1','method':'verified_counterfactual','source_level':'marl',
       'policy_version':'frozen-1','evidence_id':'e1','feedback_end_ms':10,
       'observed_utility':-2.,'counterfactual_utility':0.}
    e.update(kw); return e

def test_feedback_clips_and_preserves_provenance():
    r=build_feedback([evidence()],'F1',20,1.)[0]
    assert r['score']==-1 and r['source_level']=='marl' and r['evidence_id']=='e1'
    assert build_feedback([evidence(observed_utility=2.)],'F1',20,4.)[0]['score']==.5

def test_feedback_rejects_leakage_duplicates_and_unverified():
    for es in ([evidence(feedback_end_ms=20)],[evidence(),evidence()],[evidence(method='guessed')],[evidence(function='F2')]):
        with pytest.raises(ValueError): build_feedback(es,'F1',20,1.)
