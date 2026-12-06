"""One-host synchronous data parallel training of the single-image WM."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist

from .data import Replay
from .model import Coverage, IDM, ImageDynamics
from .paths import DATA
from .train import action_loss, corrupt, frozen, load, metrics


class ResidentReplay(Replay):
    def __init__(self, directory, device, resident):
        super().__init__(directory)
        self.pixels = torch.from_numpy(self.frames).to(device) if resident else None
        if resident:
            del self.frames

    def images(self, ids, device):
        if self.pixels is None:
            return super().images(ids, device)
        return self.pixels[torch.as_tensor(ids,device=device)].float()


class Objective(nn.Module):
    def __init__(self, models, inverse_weight, four_weight):
        super().__init__()
        self.parts=nn.ModuleDict(models)
        self.inverse_weight=inverse_weight
        self.four_weight=four_weight

    def forward(self, batch, four_idx, four_target, four_actions):
        m=self.parts
        z,real,a=batch
        teacher=m['teacher']
        kv,_=teacher.context(z)
        t,x,want=corrupt(real)
        one=F.mse_loss(teacher.velocity(kv,x,t,a),want)
        if self.inverse_weight:
            prediction=teacher.generate(kv,a,torch.randn_like(z))
            one=one+self.inverse_weight*action_loss(m['idm'],z,real,prediction,a)
        if len(four_idx):
            sub_kv=[(k.index_select(0,four_idx),v.index_select(0,four_idx)) for k,v in kv]
            t,x,want=corrupt(four_target)
            # Use the full minibatch denominator; terminal rows have no +4 label.
            four=F.mse_loss(teacher.velocity(sub_kv,x,t,four_actions),want)*len(four_idx)/len(real)
            one=one+self.four_weight*four
        return one


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out','aux','init','resume'):
        p.add_argument('--'+k,type=Path,required=k in ('out','aux'),default=DATA if k == 'data' else None)
    p.add_argument('--batch',type=int,default=32,help='per GPU')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--steps',type=int)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--warmup',type=int,default=300)
    p.add_argument('--seed',type=int,default=4271)
    p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--keep-every',type=int,default=0)
    p.add_argument('--log-every',type=int,default=50)
    p.add_argument('--eval-rows',type=int,default=128)
    p.add_argument('--eval-split',type=int,default=1,choices=(1,2))
    p.add_argument('--nfe',type=int,default=8)
    p.add_argument('--inverse-weight',type=float,default=.1)
    p.add_argument('--four-weight',type=float,default=.25)
    p.add_argument('--resident',action='store_true')
    a = p.parse_args(argv)
    a.stage = 'teacher'
    if not (a.init or a.resume):
        p.error('--init requires the original pretrained physics FM EMA checkpoint')
    return a


def train_teacher(argv):
    a=arguments(argv)
    rank=int(os.getenv('RANK','0'));world=int(os.getenv('WORLD_SIZE','1'))
    local=int(os.getenv('LOCAL_RANK','0'))
    torch.cuda.set_device(local)
    a.device=f'cuda:{local}'
    if world>1:
        dist.init_process_group('nccl',device_id=torch.device(a.device))
    try:
        execute(a,rank,world,local)
    finally:
        if world>1 and dist.is_initialized(): dist.destroy_process_group()


def execute(a,rank,world,local):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'latest.pt').exists() and a.resume is None:
        raise FileExistsError('choose an empty run directory or resume its checkpoint')
    ck=load(a.resume) if a.resume else None
    data=ResidentReplay(a.data,a.device,a.resident)
    models=dict(idm=IDM(),coverage=Coverage(),teacher=ImageDynamics())
    aux=load(a.aux)
    for key in ("idm", "coverage"):
        models[key].load_state_dict(aux[key])
        frozen(models[key])
    del aux
    init_record=None if ck else models["teacher"].load_old_trunk(a.init)
    spec={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(a).items()}
    spec.update(world=world,global_batch=a.batch*world)
    if ck:
        for k in ('stage','world','data','batch','inverse_weight','four_weight','seed','lr','warmup','aux'):
            if ck['config'][k]!=spec[k]:raise ValueError(f'incompatible resume: {k}')
        models["teacher"].load_state_dict(ck["model"])
        init_record=ck['init_record']
    active=Objective(models,a.inverse_weight,a.four_weight).to(a.device)
    runner=DistributedDataParallel(active,device_ids=[local],broadcast_buffers=False,
                                   gradient_as_bucket_view=True) if world>1 else active
    params=[p for p in runner.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,fused=True)
    rng=np.random.default_rng([a.seed,rank,1])
    torch.cuda.manual_seed(a.seed+2719*(rank+1))
    step=0
    if ck:
        step=ck['step'];opt.load_state_dict(ck['optimizer'])
        states=ck['rank_rng'][rank]
        rng.bit_generator.state=states['numpy'];torch.cuda.set_rng_state(states['cuda'],a.device)
        del ck
    rows=data.single[0]
    spe=math.ceil(len(rows)/spec['global_batch'])
    if len(rows)//spe<world:raise ValueError('more ranks than available examples in an update')
    stop=a.steps or a.epochs*spe
    resumed=step
    if rank==0:
        (a.out/'config.json').write_text(json.dumps(dict(spec,steps_per_epoch=spe,total_steps=stop),indent=2)+'\n')
    begin=time.monotonic()
    while step<stop:
        epoch,slot=divmod(step,spe)
        if slot==0 or step==resumed:order=np.random.default_rng(a.seed+epoch).permutation(rows)
        full=order[slot*len(rows)//spe:(slot+1)*len(rows)//spe]
        ids=full[rank::world]
        batch=data.batch(ids,1,a.device)
        rows4=data.chains[ids]
        ind=np.flatnonzero(rows4[:,3]<len(data.obs))
        fidx=torch.as_tensor(ind,device=a.device)
        ftarget=factions=None
        if len(ind):
            chain=rows4[ind]
            ftarget=data.images(data.nxt[chain[:,-1]],a.device)
            factions=torch.as_tensor(data.actions[chain],device=a.device)
        lr=a.lr*min(1.,(step+1)/max(a.warmup,1))
        for group in opt.param_groups:group['lr']=lr
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=runner(batch,fidx,ftarget,factions)*len(ids)*world/len(full)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();opt.zero_grad(set_to_none=True)
        step+=1
        if step==1 or step%a.log_every==0 or step==stop:
            torch.cuda.synchronize()
            stats=loss.detach().clone()
            if world>1:dist.all_reduce(stats)
            if rank==0:
                elapsed=time.monotonic()-begin
                row=dict(step=step,epoch=step/spe,real_training_env_steps=0,loss=stats.item()/world,
                         grad_norm=norm.item(),lr=lr,elapsed=elapsed,s_per_update=elapsed/(step-resumed),
                         rows_per_second=(step-resumed)*len(rows)/spe/elapsed,
                         peak_gpu_mib=torch.cuda.max_memory_reserved()/2**20)
                with (a.out/'train.jsonl').open('a') as fp:fp.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(row),flush=True)
        if step%a.save_every==0 or step==stop:
            lrng=dict(numpy=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(a.device))
            allrng=[None for _ in range(world)]
            if world>1:dist.all_gather_object(allrng,lrng)
            else:allrng=[lrng]
            if rank==0:
                with torch.random.fork_rng(devices=[local]),torch.autocast('cuda',dtype=torch.bfloat16):
                    torch.cuda.manual_seed(a.seed+95)
                    measure=metrics(a,data,models)
                weights=models["teacher"].state_dict()
                state=dict(teacher=weights,model=weights,step=step,rank_rng=allrng,
                           optimizer=opt.state_dict(),config=spec,init_record=init_record)
                tmp=a.out/'latest.tmp';torch.save(state,tmp);os.replace(tmp,a.out/'latest.pt')
                if (a.keep_every and (step%a.keep_every==0 or step==stop)):
                    named=a.out/f'step_{step:07d}.pt'
                    if not named.exists():os.link(a.out/'latest.pt',named)
                if step == stop:
                    os.link(a.out/'latest.pt', a.out/'teacher.pt')
                with (a.out/'metrics.jsonl').open('a') as fp:
                    fp.write(json.dumps(dict(stage=a.stage,step=step,**measure),allow_nan=False)+'\n')
                print(json.dumps(dict(step=step,validation=measure)),flush=True)
            if world>1:dist.barrier()
