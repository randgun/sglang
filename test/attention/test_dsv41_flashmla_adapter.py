"""Run without importing SGLang: python test_dsv41_flashmla_adapter.py.

Use --real-npu to exercise installed Ascend FlashMLA rather than the reference
operator double. Cache generation and the oracle remain independent of adapter
gather/repack helpers.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import torch

REAL = "--real-npu" in sys.argv
FLASHMLA_KV = "--real-npu" in sys.argv
if FLASHMLA_KV:
    if "--flashmla-kv" in sys.argv:
        sys.argv.remove("--flashmla-kv")
    assert REAL, "--flashmla-kv requires --real-npu"
if REAL:
    sys.argv.remove("--real-npu")
    import torch_npu  # noqa: F401
    import flash_mla

DEVICE = "npu:0" if REAL else "cpu"
ADAPTER = Path(__file__).resolve().parents[2] / "python/sglang/srt/hardware_backend/npu/attention/dsv41_flashmla_adapter.py"
if not ADAPTER.exists():
    ADAPTER = Path(__file__).with_name("dsv41_flashmla_adapter.py")
spec = importlib.util.spec_from_file_location("adapter", ADAPTER)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
if FLASHMLA_KV:
    name = "sglang.srt.hardware_backend.npu.dsv4.dsv41_flashmla_kv"
    source = ADAPTER.parent.parent / "dsv4/dsv41_flashmla_kv.py"
    if not source.exists():
        source = ADAPTER.with_name("dsv41_flashmla_kv.py")
    flashmla_spec = importlib.util.spec_from_file_location(name, source)
    flashmla_ops = importlib.util.module_from_spec(flashmla_spec)
    sys.modules[name] = flashmla_ops
    flashmla_spec.loader.exec_module(flashmla_ops)


def attention(q, kv, indices, lengths, sinks, scale):
    # CPU oracle also avoids depending on device matmul precision settings.
    q, kv, indices, lengths, sinks = [x.cpu() for x in (q, kv, indices, lengths, sinks)]
    out = torch.zeros_like(q)
    for t in range(q.shape[0]):
        ids = indices[t, 0, :int(lengths[t])].long()
        ids = ids[ids >= 0]
        if not ids.numel():
            continue
        values = kv[ids, 0].float()
        logits = q[t].float() @ values.T * scale
        logits = torch.cat((logits, sinks[:, None]), -1)
        weights = torch.softmax(logits, -1)[:, :-1]
        out[t] = (weights @ values).bfloat16()
    return out.to(DEVICE)


class ReferenceOperators:
    def flash_mla_sparse_fwd(self, q, kv, indices, scale, *, attn_sink, topk_length):
        return attention(q, kv, indices, topk_length, attn_sink, scale), None, None

    def get_mla_metadata(self):
        return object(), None

    def flash_mla_with_kvcache(self, **kw):
        def unpack(cache):
            cache = cache.cpu().reshape(-1, cache.shape[-1])
            if cache.shape[-1] == 528:
                v = cache[:, :512].contiguous().view(torch.float8_e4m3fn).float()
                sf = torch.exp2(cache[:, 512:].float() - 127).repeat_interleave(32, -1)
            else:
                data = cache[:, :256]
                code = torch.stack((data & 15, data >> 4), -1).flatten(1).long()
                lut = torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
                v = lut[code]
                sf = cache[:, 256:].contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
            return (v * sf).bfloat16()[:, None].to(DEVICE)
        kv = unpack(kw["k_cache"])
        ids, lengths = kw["indices"], kw["topk_length"]
        if kw["extra_k_cache"] is not None:
            extra = unpack(kw["extra_k_cache"])
            ei, el = kw["extra_indices_in_kvcache"], kw["extra_topk_length"]
            joined = torch.full((ids.shape[0], 1, ids.shape[-1] + ei.shape[-1]), -1, dtype=torch.int32, device=DEVICE)
            for t in range(ids.shape[0]):
                a, b = int(lengths[t]), int(el[t])
                joined[t, 0, :a] = ids[t, 0, :a]
                joined[t, 0, a:a+b] = ei[t, 0, :b] + kv.shape[0]
            ids, lengths = joined, lengths + el
            kv = torch.cat((kv, extra))
        out = attention(kw["q"][:, 0], kv, ids, lengths, kw["attn_sink"], kw["softmax_scale"])
        return out[:, None], None


@unittest.skipUnless(REAL, "native cache tests require Ascend; run --real-npu")
class AdapterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.module = flash_mla if REAL else ReferenceOperators()

    def cache(self, fp4):
        # Exact representable values, independent byte packing and dequant oracle.
        n, s = 4, 64
        if FLASHMLA_KV:
            values = torch.randn(n*s,512).bfloat16().to(DEVICE)
            # Include clipping, zeros and small/subnormal groups.
            values[0] = 0
            values[1] *= .001
            values[2] *= 100
            raw = torch.zeros(n,s,1,288 if fp4 else 528,dtype=torch.uint8,device=DEVICE)
            flashmla_ops.store_flashmla_kv(values, raw, torch.arange(n*s,device=DEVICE))
            layout = V41_FP4_FORMAT if fp4 else V41_FORMAT
            # Decoded cache values feed the independent attention oracle.
            decoded = flashmla_ops.load_flashmla_kv(raw,torch.arange(n*s,device=DEVICE))
            return raw, decoded.cpu()
        g = 16 if fp4 else 32
        sf = torch.exp2(torch.randint(-4, 2, (n*s, 512//g)).float()).bfloat16()
        if fp4:
            codes = torch.randint(0, 16, (n*s, 512), dtype=torch.uint8)
            payload = codes[:, 0::2] | (codes[:, 1::2] << 4)
            lut = torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
            values = lut[codes.long()]
        else:
            payload = torch.randn(n*s, 512).to(torch.float8_e4m3fn).view(torch.uint8)
            values = payload.view(torch.float8_e4m3fn).float()
        decoded = (values * sf.float().repeat_interleave(g, -1)).bfloat16()
        raw = torch.cat((payload, sf.view(torch.uint8)), -1).view(n,s,1,-1)
        return raw.to(DEVICE), decoded

    def run_case(self, cu, prefill, compressed, heads=64):
        q = (torch.randn(cu[-1], heads, 512) * .05).bfloat16().to(DEVICE)
        sink = torch.linspace(-1, 1, heads).float().to(DEVICE)
        a, av = self.cache(False)
        b, bv = self.cache(True)
        table = torch.tensor([[2,0],[3,1]], dtype=torch.int32, device=DEVICE)
        # Duplicates, internal -1, page boundary and zero-length query.
        ids = torch.tensor([0,63,-1,64,65,64,127,-1], dtype=torch.int32, device=DEVICE).repeat(cu[-1],1)[:,None]
        lengths = torch.tensor([8 if t%3 else 0 for t in range(cu[-1])], dtype=torch.int32, device=DEVICE)
        extra_lengths = torch.tensor([5 if t%2 else 0 for t in range(cu[-1])], dtype=torch.int32, device=DEVICE)
        expected = torch.zeros_like(q)
        for r in range(len(cu)-1):
            for t in range(cu[r],cu[r+1]):
                vals=[]
                for decoded, lens in ((av,lengths),(bv,extra_lengths)) if compressed else ((av,lengths),):
                    logical=ids[t,0,:int(lens[t])].cpu().long()
                    logical=logical[logical>=0]
                    phys=table[r].cpu().long()[logical//64]*64+logical%64
                    vals.append(decoded[phys])
                v=torch.cat(vals)[:,None].to(DEVICE)
                ii=torch.arange(v.shape[0],dtype=torch.int32,device=DEVICE)[None,None]
                expected[t:t+1]=attention(q[t:t+1],v,ii,torch.tensor([v.shape[0]],device=DEVICE),sink,.125)
        kw=dict(prefill=prefill,ori_kv=a,ori_block_table=table,ori_sparse_indices=ids,
                ori_topk_length=lengths,cu_seqlens_q=torch.tensor(cu,dtype=torch.int32,device=DEVICE),
                sinks=sink,softmax_scale=.125)
        if compressed:
            kw.update(cmp_kv=b,cmp_block_table=table,cmp_sparse_indices=ids,cmp_topk_length=extra_lengths)
        actual=adapter.DSV41FlashMLAAdapter(self.module).forward(q,**kw)
        torch.testing.assert_close(actual.cpu().float(),expected.cpu().float(),atol=.04 if REAL else .001,rtol=.02 if REAL else .001)

    def test_four_modes(self):
        for mode, cu, prefill in (("prefill",[0,2,5],True),("chunkprefill",[0,3,5],True),
                                  ("decode",[0,1,2],False),("target_verify",[0,2,5],False)):
            for compressed in (False,True):
                for heads in (64,128):
                    with self.subTest(mode=mode,compressed=compressed,heads=heads):
                        self.run_case(cu,prefill,compressed,heads)

    def test_multiple_adapter_chunks(self):
        # More than 32 rows crosses the adapter's chunk boundary; request 1
        # begins inside a chunk so mapping must use global query positions.
        for prefill in (True,False):
            with self.subTest(prefill=prefill):
                self.run_case([0,17,35],prefill,True)



if __name__ == "__main__":
    unittest.main()
