"""Standalone official-data fine-tuning; no experiment checkout required."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DeepSpeedPlugin, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from ..asset_compat import ADAPTER_FILENAME, adapter_path, read_metadata
from ..checkpoint import resolve_assets
from .data import VLADataset, VLADataCollator, configure_era0_dataloader_worker
from .history_dropout import dropout_history_batch
from .model import TrainingPolicy
from .prepare import inspect

def lr_multiplier(step, cfg):
    if step < cfg.warmup_steps:return step / max(1,cfg.warmup_steps)
    fraction=min(1.,(step-cfg.warmup_steps)/(cfg.steps-cfg.warmup_steps))
    floor=cfg.min_lr/cfg.lr
    return floor+(1-floor)*.5*(1+math.cos(math.pi*fraction))

def dataset_config(cfg, root, norm):
    result=OmegaConf.create(dict(dataset=OmegaConf.to_container(cfg.dataset,resolve=True)))
    result.dataset.lerobot_dirs=[str(root)];result.dataset.mean_std_path=str(norm)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bench');p.add_argument('name');p.add_argument('robot');p.add_argument('action')
    p.add_argument('seed',type=int);p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--dataset',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.yaml'))
    p.add_argument('--resume',type=Path,help='A completed checkpoint directory from this trainer')
    p.add_argument('--validation-dataset',type=Path)
    p.add_argument('--validation-indices',type=Path,help='Optional fixed indices for that dataset')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--check-data',action='store_true')
    p.add_argument('--stop-after',type=int,help='Short qualification run without changing the LR horizon')
    p.add_argument('overrides',nargs='*')
    args, extra=p.parse_known_args()
    if any("=" not in v or v.startswith("--") for v in extra):p.error("Unknown options: "+str(extra))
    args.overrides += extra
    if (args.bench,args.robot,args.action)!=('RoboDojo','arx_x5','ee'):p.error('Supported: RoboDojo / arx_x5 / ee')
    if args.validation_indices and not args.validation_dataset:p.error('--validation-indices needs --validation-dataset')
    cfg=OmegaConf.merge(OmegaConf.load(args.config),OmegaConf.from_dotlist(args.overrides));c=cfg.training;c.seed=args.seed
    if c.steps<=c.warmup_steps or not 0<c.min_lr<=c.lr or min(c.batch_size,c.save_every,c.log_every)<1:p.error('Invalid training schedule')
    if c.num_workers<0 or c.gradient_accumulation_steps<1:p.error('Invalid loader/accumulation')
    if args.stop_after is not None and args.stop_after<1:p.error('--stop-after must be positive')
    assets=resolve_assets({'ckpt_name':str((args.resume or args.checkpoint).resolve())})
    if assets['config'].get('vlm_lora') or assets['config'].get('qwen_current_visual_bypass') or assets['config'].get('qwen_far_aux'):
        raise ValueError('This recipe requires a plain full-parameter Era0 model')
    inventory=inspect(args.dataset)
    if (inventory['episodes'],inventory['frames'])!=(3500,1856102):raise ValueError('Reference training requires the complete 3500-episode official export')
    if cfg.dataset.act_type!='relative_chunk_ee_RT' or cfg.dataset.action_chunk_size!=25 or list(cfg.dataset.img_history_size_per_view)!=[9,1,1]:raise ValueError('Unsupported action/history contract')
    world=int(os.environ.get('WORLD_SIZE',1))
    resume_meta=None
    if args.resume:
        resume_meta=json.loads((args.resume/'SAVE_COMPLETE.json').read_text())
        if resume_meta['world_size']!=world:raise ValueError('Full-state resume requires matching GPU topology')
        if resume_meta['dataset']!=inventory['root']:raise ValueError('Resume dataset differs')
    data_cfg=dataset_config(cfg,inventory['root'],assets['norm'])
    plan=dict(policy='Era0',dataset=inventory,checkpoint=str(assets['model']),output=str(args.output),
              global_batch=c.batch_size*c.gradient_accumulation_steps*world,world_size=world,
              training=OmegaConf.to_container(c),validation='explicit dataset' if args.validation_dataset else 'disabled',
              dry_run=args.dry_run)
    print(json.dumps(plan,indent=2),flush=True)
    if args.check_data:
        ds=VLADataset(data_cfg);batch=VLADataCollator()([ds[400]])
        print('Sample tensors:',{k:list(v.shape) for k,v in batch.items() if torch.is_tensor(v)},flush=True)
    if args.dry_run:return
    if not torch.cuda.is_available():raise RuntimeError('Training requires CUDA; use --dry-run --check-data for CPU preflight')
    if args.output.exists():raise FileExistsError('Use a new output directory, even for resume')
    ds_cfg=json.loads(Path(__file__).with_name('zero2.json').read_text());ds_cfg['gradient_clipping']=c.max_grad_norm
    accelerator=Accelerator(mixed_precision='bf16',gradient_accumulation_steps=c.gradient_accumulation_steps,
                            deepspeed_plugin=DeepSpeedPlugin(hf_ds_config=ds_cfg),
                            dataloader_config=DataLoaderConfiguration(dispatch_batches=False))
    torch.backends.cudnn.benchmark=False
    set_seed(args.seed)
    if accelerator.is_main_process:
        args.output.mkdir(parents=True,exist_ok=False)
        OmegaConf.save(cfg,args.output/'training_config.yaml')
        (args.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        shutil.copy2(assets['norm'],args.output/'norm_stats.pkl')
    accelerator.wait_for_everyone()
    load_model=args.resume/'model' if args.resume else assets['model']
    policy=TrainingPolicy.from_pretrained(str(load_model),local_files_only=True,num_actions=25,domain_id=16,
                 inference_steps=10,action_loss_mode='flow_matching',action_loss_profile='era0_normalized_mse',
                 action_representation='relative_chunk_ee_RT',action_normalization='zscore',
                 random_init_action_head=False,cross_emb_action_transfer='pretrained',detach_vlm_to_expert=False,
                 flow_time_distribution='beta',beta_a=c.beta_a,beta_b=c.beta_b)
    policy.era0.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    policy.to(dtype=torch.bfloat16)
    dataset=VLADataset(data_cfg)
    loader=DataLoader(dataset,batch_size=c.batch_size,shuffle=True,num_workers=c.num_workers,
                      pin_memory=True,persistent_workers=c.num_workers>0,
                      collate_fn=VLADataCollator(),
                      worker_init_fn=configure_era0_dataloader_worker,
                      **({'prefetch_factor':2} if c.num_workers else {}))
    optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=c.lr,betas=tuple(c.betas),eps=c.eps,
                                 weight_decay=c.weight_decay,fused=True)

    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_multiplier(step,c))
    policy,optimizer,loader=accelerator.prepare(policy,optimizer,loader)
    accelerator.register_for_checkpointing(scheduler)
    completed=0
    if args.resume:
        saved=OmegaConf.load(args.resume/'training_config.yaml')
        if OmegaConf.to_container(saved)!=OmegaConf.to_container(cfg):raise ValueError('Resume configuration differs')
        accelerator.load_state(str(args.resume/'state'));completed=int(resume_meta['completed_updates'])
    validation=None
    if args.validation_dataset:
        vcfg=dataset_config(cfg,args.validation_dataset.resolve(),assets['norm']);vcfg.dataset.image_aug=False
        vds=VLADataset(vcfg)
        indices=np.load(args.validation_indices) if args.validation_indices else np.random.default_rng(args.seed).choice(len(vds),min(512,len(vds)),replace=False)
        validation=accelerator.prepare(DataLoader(Subset(vds,indices.tolist()),batch_size=c.batch_size,
            collate_fn=VLADataCollator(),num_workers=0))
        if accelerator.is_main_process:np.save(args.output/'validation_indices.npy',indices)

    def validate():
        if validation is None:return
        policy.eval();values=[];errors=[]
        with torch.no_grad():
            for batch in validation:
                batch={k:v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v for k,v in batch.items()}
                values.append(accelerator.gather(policy(batch).detach().float()).mean())
                output=accelerator.unwrap_model(policy).forward_evaluate(batch)
                l1=(output["pred"][...,:20]-output["gt"][...,:20]).float().abs().mean()
                errors.append(accelerator.gather(l1).mean())
        if accelerator.is_main_process:
            with (args.output/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=completed,flow_loss=torch.stack(values).mean().item(), normalized_action_l1=torch.stack(errors).mean().item()))+'\n')
        policy.train()

    def save():
        dest=args.output/f'{completed-1:05d}'
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:dest.mkdir(exist_ok=False)
        accelerator.wait_for_everyone();accelerator.save_state(str(dest/'state'))
        state=accelerator.get_state_dict(policy)
        if accelerator.is_main_process:
            raw=accelerator.unwrap_model(policy);model_dir=dest/'model'
            raw.era0.save_pretrained(model_dir,state_dict={k.removeprefix('era0.'):v for k,v in state.items() if k.startswith('era0.')})
            raw.processor.save_pretrained(model_dir)
            metadata=read_metadata(adapter_path(assets['model']))
            (model_dir/ADAPTER_FILENAME).write_text(json.dumps(metadata,indent=2)+'\n')
            shutil.copy2(assets['norm'],dest/'norm_stats.pkl');OmegaConf.save(cfg,dest/'training_config.yaml')
            (dest/'SAVE_COMPLETE.json').write_text(json.dumps(dict(completed_updates=completed,world_size=world,dataset=inventory['root']),indent=2)+'\n')
        accelerator.wait_for_everyone()

    policy.train();validate();iterator=iter(loader);limit=min(c.steps,args.stop_after or c.steps)
    while completed<limit:
        try:batch=next(iterator)
        except StopIteration:iterator=iter(loader);batch=next(iterator)
        batch=dropout_history_batch(batch,full_probability=c.history_dropout_full,
                                    partial_probability=c.history_dropout_partial,rank=accelerator.process_index)
        with accelerator.accumulate(policy):
            batch={k:v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v for k,v in batch.items()}
            loss=policy(batch)
            if accelerator.reduce((~torch.isfinite(loss.detach())).int(),reduction='sum').item():raise FloatingPointError('Nonfinite training loss')
            accelerator.backward(loss)
            optimizer.step();optimizer.zero_grad()
        if not accelerator.sync_gradients:continue
        scheduler.step();completed+=1
        if completed%c.log_every==0:
            value=accelerator.reduce(loss.detach().float(),reduction='mean').item()
            if accelerator.is_main_process:
                row=dict(step=completed,loss=value,lr=scheduler.get_last_lr()[0])
                grad_norm=policy.get_global_grad_norm()
                if grad_norm is not None:row['grad_norm']=float(grad_norm)
                with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(row,flush=True)
        if completed%c.save_every==0 or completed==limit:save();validate()
    accelerator.end_training()

if __name__=='__main__':main()
