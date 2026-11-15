#!/usr/bin/env python3
"""SUTRADHAR 266: isolated cyclic weight-precision training feasibility.

Four matched training arms per seed: fixed ternary (2-bit storage class),
4-bit fake quantization, 8-bit fake quantization and cyclic 8->4->2.
Uses SUTRADHAR BitNet base architecture and procedural data from Script 264.
Does NOT implement/validate integrated patented LABS/PQH cycling, native packed
kernels, full-scale 1B training, or any natural-language quality benefit.
No previously trained model, unapproved corpus, or original code is modified.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT = ROOT / 'runs/sutradhar_266_synthetic_cyclic_precision_gpu_v1'
GENERATOR = ROOT / 'external_sources/sutradhar_264_synthetic_matched_train_ablation_v1.py'
ORIGINAL_MODEL = ROOT / 'scripts/sutradhar_bitnet_model_v2.py'
STEPS = 120
BATCH = 8
VOCAB = 512
SEQ = 64
SEEDS = (2026, 2027)
LR = 3e-4
PRECISIONS = (2, 4, 8)
ARMS = ('fixed_ternary', 'fixed_4bit', 'fixed_8bit', 'cyclic_8_4_2')
CYCLE_BLOCK = 10


def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path,data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def import_local(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec is not None and spec.loader is not None
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj


def precision_forward(self, x):
    """Weight fake quantization with STE; original 8-bit activation STE."""
    import torch
    import torch.nn.functional as F
    w=self.weight
    bits=self._sutradhar_weight_bits
    if bits==2:
        # Identical b1.58 AbsMean quantization formula from original BitLinear.
        scale=w.detach().abs().mean().clamp_min(1e-5)
        quant=(w/scale).round().clamp(-1,1)*scale
    elif bits in (4,8):
        qmax=(1 << (bits-1))-1
        scale=(w.detach().abs().amax()/qmax).clamp_min(1e-5)
        quant=(w/scale).round().clamp(-qmax,qmax)*scale
    else:
        raise AssertionError('Unexpected fake precision mode')
    wq=w+(quant-w).detach()
    x=self.norm(x)
    xs=x.detach().abs().amax(dim=-1,keepdim=True).clamp_min(1e-5)/127.0
    xq=(x/xs).round().clamp(-128,127)*xs
    xq=x+(xq-x).detach()
    return F.linear(xq,wq)


def set_precision(model,bits):
    for layer in model.modules():
        if hasattr(layer,'_sutradhar_weight_bits'):
            layer._sutradhar_weight_bits=bits


def param_hash(model):
    h=hashlib.sha256()
    for name,param in model.named_parameters():
        h.update(name.encode('utf-8'))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def selected_bits(arm,step):
    if arm=='fixed_ternary': return 2
    if arm=='fixed_4bit': return 4
    if arm=='fixed_8bit': return 8
    assert arm=='cyclic_8_4_2'
    return (8,4,2)[((step-1)//CYCLE_BLOCK)%3]


def main():
    assert Path.cwd().resolve()==ROOT, 'Run from DGX project root'
    assert not OUT.exists(), 'Output directory exists; refusing overwrite'
    for p in (GENERATOR,ORIGINAL_MODEL):
        assert p.is_file(), f'Missing source {p}'
    os.umask(0o077)
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available(), 'CUDA GPU is required'
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark=False
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet,BitLinear
    generator=import_local(GENERATOR,'sutradhar264_for266')
    assert (generator.VOCAB,generator.SEQ)==(VOCAB,SEQ)
    assert len(SEEDS)==2 and set(PRECISIONS)=={2,4,8}

    config=Config(vocab_size=VOCAB,hidden_size=256,intermediate_size=768,
                  num_layers=4,num_heads=8,num_kv_heads=2)
    source_stat=(ORIGINAL_MODEL.stat().st_size,ORIGINAL_MODEL.stat().st_mtime_ns)
    OUT.mkdir(parents=True,exist_ok=False)
    report={
        'experiment':'266_synthetic_cyclic_precision_gpu_v1',
        'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'gpu':torch.cuda.get_device_name(0),
        'source_model_sha256':checksum(ORIGINAL_MODEL),
        'synthetic_generator_sha256':checksum(GENERATOR),
        'config':vars(config),'steps':STEPS,'batch':BATCH,'seq':SEQ,
        'seeds':list(SEEDS),'arms':list(ARMS),'cycle_block_steps':CYCLE_BLOCK,
        'cyclic_order':[8,4,2],
        'activation_fake_precision_bits':8,
        'weight_quantization':{
            '2':'b1.58 AbsMean {-1,0,+1} fake weight quantization STE',
            '4':'symmetric signed +/-7 per-tensor max fake quantization STE',
            '8':'symmetric signed +/-127 per-tensor max fake quantization STE',
        },
        'historical_corpus_accessed':False,'historical_checkpoint_accessed':False,
        'training_performed_on_procedural_data_only':True,
        'integrated_labs_pqh_cyclic_training_validated':False,
        'full_scale_training_validated':False,
        'native_packed_kernel_implemented':False,
        'limitations':[
            'Artificial repeated motifs with disjoint exact training/validation sequences, not real language.',
            'Only scaled-down BitNet core; LABS/PQH special weight rules are not integrated in this isolated feasibility test.',
            '4-/8-bit modes are fake-quantized PyTorch tensors, not actual packed low-bit compute.',
            'Training/cyclic precision changes forward and gradient estimators, not actual training compute precision.',
            'Only two seeds and 120 updates per run; no statistical conclusion or natural-language claim.',
            'Evaluation always includes a hard ternary 2-bit mode even for 4-/8-bit trained weights.',
            'Full patented cyclical multi-precision system not independently verified.',
        ],'results':[]
    }
    atomic_json(OUT/'progress.json',report)
    began=time.perf_counter()

    for seed in SEEDS:
        train_np,valid_np=generator.synthetic_corpus(seed+100,512,128)
        assert not ({tuple(row) for row in train_np}&{tuple(row) for row in valid_np})
        train=torch.from_numpy(train_np).to('cuda')
        val=torch.from_numpy(valid_np).to('cuda')
        g=torch.Generator(device='cpu')
        g.manual_seed(seed+1000)
        selections=torch.randint(0,train.shape[0],(STEPS,BATCH),generator=g).tolist()
        first_hash=None

        for arm in ARMS:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model=SutradharBitNet(config).to('cuda')
            model.train()
            layers=[x for x in model.modules() if isinstance(x,BitLinear)]
            assert len(layers)==16
            init_digest=param_hash(model)
            if first_hash is None: first_hash=init_digest
            assert first_hash==init_digest, 'Paired arms did not begin identically'

            # Validation that replacing original 2-bit forward is numerically
            # equivalent before altering any model parameters.
            with torch.no_grad():
                probe=torch.randn(2,3,config.hidden_size,device='cuda')
                baseline_output=layers[0](probe)
                layers[0]._sutradhar_weight_bits=2
                layers[0].forward=types.MethodType(precision_forward,layers[0])
                replaced_output=layers[0](probe)
                max_abs_diff=float((baseline_output-replaced_output).abs().max().item())
                assert torch.allclose(baseline_output,replaced_output,rtol=1e-6,atol=1e-6), (
                    '2-bit patched forward not equivalent to original',max_abs_diff)
            for layer in layers[1:]:
                layer._sutradhar_weight_bits=2
                layer.forward=types.MethodType(precision_forward,layer)
            set_precision(model,2)
            optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
            print('START',seed,arm,'PARAMETERS',sum(p.numel() for p in model.parameters()),
                  'LAYERS',len(layers),'TERNARY_EQUIVALENCE_MAX_DIFF',max_abs_diff,flush=True)

            def evaluate(bits):
                model.eval()
                set_precision(model,bits)
                total=0.0;n=0;correct=0
                with torch.inference_mode():
                    for mini in val.split(BATCH):
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            output=model(mini[:,:-1])
                        scores=output.float().reshape(-1,VOCAB)
                        target=mini[:,1:].reshape(-1)
                        total+=float(F.cross_entropy(scores,target,reduction='sum').item())
                        correct+=int((scores.argmax(-1)==target).sum().item())
                        n+=int(target.numel())
                model.train()
                return {'ce':total/n,'token_accuracy':correct/n,'tokens':n}

            initial=evaluate(2)
            counts={str(b):0 for b in PRECISIONS}
            track=[]
            for step,indices in enumerate(selections,1):
                bits=selected_bits(arm,step)
                counts[str(bits)]+=1
                set_precision(model,bits)
                ids=train[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(ids[:,:-1])
                loss=F.cross_entropy(logits.float().reshape(-1,VOCAB),ids[:,1:].reshape(-1))
                assert bool(torch.isfinite(loss).item()),'Nonfinite loss'
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                assert bool(torch.isfinite(grad).item()),'Nonfinite grad'
                optimizer.step()
                if step%20==0:
                    track.append({'step':step,'bits':bits,'train_ce':float(loss.item())})
                    print('TRAIN',seed,arm,'STEP',step,'BITS',bits,
                          'CE',round(float(loss.item()),5),flush=True)
            if arm=='cyclic_8_4_2':
                assert counts=={'2':40,'4':40,'8':40},counts
                assert selected_bits(arm,STEPS)==2,'Cycle must end in ternary mode'
            final={str(bits):evaluate(bits) for bits in PRECISIONS}
            row={'seed':seed,'arm':arm,'initial_parameter_sha256':init_digest,
                 'initial_validation_ternary':initial,
                 'training_updates_by_weight_bits':counts,
                 'final_validation_by_weight_bits':final,
                 'train_trace':track,
                 'model_parameter_count':sum(p.numel() for p in model.parameters()),
                 'source_2bit_forward_equivalence_max_abs_diff':max_abs_diff}
            weight_path=OUT/f'{arm}_seed{seed}_synthetic_weights.pt'
            assert not weight_path.exists()
            torch.save({'format':'SUTRADHAR_266_SYNTHETIC_BITNET_WEIGHTS_NOT_1B',
                        'seed':seed,'arm':arm,'config':vars(config),
                        'model':{k:v.detach().cpu() for k,v in model.state_dict().items()}},
                       weight_path)
            row['weights_file']=weight_path.name
            row['weights_sha256']=checksum(weight_path)
            report['results'].append(row)
            atomic_json(OUT/'progress.json',report)
            print('RESULT',seed,arm,'INITIAL_HARD_CE',round(initial['ce'],5),
                  'FINAL_HARD_CE',round(final['2']['ce'],5),
                  'FINAL_4BIT_CE',round(final['4']['ce'],5),
                  'FINAL_8BIT_CE',round(final['8']['ce'],5),flush=True)
            del model,optimizer,logits,loss
            gc.collect();torch.cuda.empty_cache()
        del train,val

    assert source_stat==(ORIGINAL_MODEL.stat().st_size,ORIGINAL_MODEL.stat().st_mtime_ns)
    report['original_model_source_unchanged']=True
    report['complete']=True
    report['duration_seconds']=round(time.perf_counter()-began,3)
    atomic_json(OUT/'report.json',report)
    for seed in SEEDS:
        sub={x['arm']:x for x in report['results'] if x['seed']==seed}
        def hard(arm): return sub[arm]['final_validation_by_weight_bits']['2']['ce']
        print('PAIRED_FINAL_HARD_CE',seed,'FIXED2',round(hard('fixed_ternary'),5),
              'FIXED4',round(hard('fixed_4bit'),5),
              'FIXED8',round(hard('fixed_8bit'),5),
              'CYCLIC842',round(hard('cyclic_8_4_2'),5),flush=True)
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_266_SYNTHETIC_CYCLIC_PRECISION_COMPLETE',flush=True)

if __name__=='__main__': main()
