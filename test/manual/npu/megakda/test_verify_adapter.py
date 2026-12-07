"""NPU adapter contract test; no SGLang process/checkpoint needed."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu

import run_mega_case as C
from _operator_loader import REPO_ROOT, load_operator

spec = importlib.util.spec_from_file_location('verify_adapter', REPO_ROOT / 'python/sglang/srt/hardware_backend/npu/attention/megakda_verify.py')
A = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = A
spec.loader.exec_module(A)

@pytest.mark.parametrize('s,b,skip', [(4,1,False),(4,3,False),(6,1,False),(6,3,False),(4,3,True),(6,3,True)])
def test_adapter(s,b,skip):
    torch.set_num_threads(4)
    module = load_operator()
    A._MEGA_MODULE = module
    args, scale, lower = C.make_case(b,s,12,613+s+b)
    args = args._replace(conv_num_accepted_tokens=torch.full((b,),s,dtype=torch.int32), num_accepted_tokens=torch.ones(b,dtype=torch.int32))
    if skip:
        args.conv_state_indices[-1] = 0
    weights_cpu = C.T.MegaRecurrentKDAWeights(*args[1:9],args[15],args[16])
    expected = C.T.run_mega_recurrent_kda_golden(C.T._GoldenCase(args[0],weights_cpu,args[9].clone(),args[10].clone(),*args[11:15],scale,lower,1e-5))
    generator = torch.Generator().manual_seed(41)
    ga = (torch.randn(128,7168,generator=generator)*.02).bfloat16()
    gb = (torch.randn(1536,128,generator=generator)*.02).bfloat16()
    gate = C.T._linear(C.T._linear(args[0],ga,torch.bfloat16),gb,torch.bfloat16).view(b,s,12,128)
    x = expected.recurrent_output
    gated = (x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*args[6].float()*torch.sigmoid(gate.float())).bfloat16()
    expected_y = C.T._linear(gated.reshape(b,s,1536),args[7],torch.bfloat16)
    actual = C.T._to_npu_arguments(args)
    weights = A.MegaKDAWeights(12,*actual[1:6],ga.npu(),gb.npu(),actual[6],actual[7],actual[8],actual[15],actual[16],1e-5)
    # Nonidentity mappings include real persistent slot zero. Scratch capacity
    # remains eight across S4/S6; sentinel rows/steps must survive unchanged.
    slots = torch.arange(b-1,-1,-1,device='npu')
    if skip:
        slots[-1] = -1
    scratch_ids = torch.arange(b,0,-1,device='npu')
    conv = torch.full((b+2,10,4608),.125,dtype=torch.bfloat16,device='npu')
    temporal = torch.full((b+2,12,128,128),.25,device='npu').transpose(-1,-2)
    scratch = torch.full((b+2,8,12,128,128),.375,device='npu').transpose(-1,-2)
    for i in range(b):
        if int(slots[i]) < 0:
            continue
        conv[slots[i],:s+2].copy_(actual[9][args[11][i]])
        temporal[slots[i]].copy_(actual[10][args[12].reshape(b,s)[i,0]])
    before_conv, before_temporal, before_scratch = conv.cpu(),temporal.cpu(),scratch.cpu()
    cache = NS(conv=[conv],temporal=temporal,intermediate_ssm=scratch)
    backend = NS(forward_metadata=NS(query_start_loc=torch.arange(0,b*s+1,s,device='npu'),mamba_cache_indices=slots),verify_intermediate_state_indices=scratch_ids,state_layer_cache=lambda _:cache)
    hidden = torch.cat((actual[0].reshape(-1,7168),torch.zeros(2,7168,device='npu',dtype=torch.bfloat16)))
    result = A.run_megakda_verify(backend,NS(layer_id=0,lower_bound=lower),NS(spec_info=NS(draft_token_num=s)),hidden,weights)
    torch.npu.synchronize()
    torch.testing.assert_close(result[:b*s].cpu().float(),expected_y.reshape(-1,7168).float(),atol=.005,rtol=.005)
    assert torch.count_nonzero(result[b*s:]).item() == 0
    torch.testing.assert_close(temporal.cpu(),before_temporal,atol=0,rtol=0)
    for i in range(b):
        slot,si=int(slots[i]),int(scratch_ids[i])
        if slot < 0:
            continue
        before_conv[slot,:s+2]=expected.conv_state[int(args[11][i])]
        before_scratch[si,:s]=expected.recurrent_state[args[12].reshape(b,s)[i].long()]
    torch.testing.assert_close(conv.cpu().float(),before_conv.float(),atol=.005,rtol=.005)
    torch.testing.assert_close(scratch.cpu(),before_scratch,atol=.005,rtol=.005)


def test_eligibility_and_fallback(monkeypatch):
    """The opt-in path is reachable; unsupported contracts fall back early."""
    monkeypatch.setenv('SGLANG_NPU_MEGAKDA_VERIFY','1')
    runtime = NS(get_lora=lambda:NS(enable_lora=False,lora_paths=None),get_forward=lambda:NS(sp_active=False))
    monkeypatch.setitem(sys.modules,'sglang.srt.runtime_context',runtime)
    backend = NS(forward_megakda_verify=lambda *a:None,forward_metadata=NS(retrieve_next_sibling=None))
    monkeypatch.setattr(A,'active_megakda_backend',lambda:backend)
    monkeypatch.setattr(A,'_MEGA_MODULE',NS())
    monkeypatch.setattr(torch.npu,'is_current_stream_capturing',lambda:False)
    model = NS(o_proj=NS(reduce_results=False,use_decode_attn_tp=False),head_dim=128,conv_size=4,hidden_size=7168,num_heads=96,local_num_heads=12,attn=NS(lower_bound=-5.,_megakda_prepared=True,_megakda_weights=NS()))
    fb = NS(forward_mode=NS(is_target_verify=lambda:True),spec_info=NS(draft_token_num=4),batch_size=1)
    hidden = torch.zeros(4,7168,dtype=torch.bfloat16,device='npu')
    assert A.megakda_verify_eligible(model,fb,hidden)
    fb.spec_info.draft_token_num=6
    assert A.megakda_verify_eligible(model,fb,hidden)
    model.o_proj.reduce_results=True
    assert not A.megakda_verify_eligible(model,fb,hidden)
    model.o_proj.reduce_results=False
    backend.forward_metadata.retrieve_next_sibling=torch.zeros(1,device='npu')
    assert not A.megakda_verify_eligible(model,fb,hidden)
    backend.forward_metadata.retrieve_next_sibling=None
    monkeypatch.setattr(torch.npu,'is_current_stream_capturing',lambda:True)
    assert not A.megakda_verify_eligible(model,fb,hidden)


def test_default_operator_loader(monkeypatch):
    monkeypatch.delenv('SGLANG_MEGAKDA_MODULE',raising=False)
    monkeypatch.setattr(A,'_MEGA_MODULE',None)
    module=A._load_mega_module()
    assert module is load_operator()
    assert Path(module.__file__).resolve() == (REPO_ROOT / 'python/sglang/srt/hardware_backend/npu/attention/cannbot/mega_recurrent_kda.py').resolve()
