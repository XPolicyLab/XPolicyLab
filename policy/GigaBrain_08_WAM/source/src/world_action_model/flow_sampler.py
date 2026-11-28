"""Discrete shifted flow training on the original GWP trainer path."""
import math
import torch


def schedule(shift=5., steps=1000, device="cpu"):
    sigma = torch.linspace(1.,0.,steps+1,device=device)[:-1]
    sigma = shift*sigma/(1+(shift-1)*sigma)
    timestep = sigma*1000
    y = torch.exp(-2*((timestep-500)/1000)**2)
    weight = (y-y.min())*(steps/(y-y.min()).sum()) if steps>1 else torch.ones_like(y)
    return timestep,sigma,weight


def sample_schedule(batch,ndim,dtype,device,shift=5.,ids=None):
    # Draw integer table IDs, not continuous sigma then rounding.
    times,sigmas,weights=schedule(shift,device="cpu")
    if ids is None:ids=torch.randint(0,1000,(batch,))
    if ids.shape!=(batch,) or ids.dtype!=torch.long:raise ValueError("Invalid timestep IDs")
    ids=ids.cpu()
    t=times[ids].to(device=device,dtype=dtype)
    sigma=sigmas[ids].to(device=device,dtype=dtype).reshape(batch,*([1]*(ndim-1)))
    return t,sigma,weights[ids].to(device),ids


def per_sample_action_loss(prediction,target,mask,weight):
    if mask.shape==prediction.shape[:1]+prediction.shape[2:]:
        mask=mask[:,None,:].expand_as(prediction)
    if mask.shape!=prediction.shape or mask.dtype!=torch.bool:
        raise ValueError("Action loss requires its exact boolean element mask")
    denom=mask.flatten(1).sum(1)
    if (denom==0).any():raise ValueError("No valid action elements")
    return ((prediction.float()-target.float()).square()*mask).flatten(1).sum(1)/denom*weight


def per_sample_video_loss(prediction,target,weight):
    if prediction.shape!=target.shape or prediction.shape[2]<2:
        raise ValueError("Video objective requires future latent frames")
    return (prediction[:,:,1:].float()-target[:,:,1:].float()).square().flatten(1).mean(1)*weight


def cosine_factor(step,total,warmup_ratio=.05,min_ratio=.01,world_size=1):
    warmup=int(total*warmup_ratio)
    initial=1./max(warmup*int(world_size),1)
    if step<warmup:return initial+(1-initial)*float(step)/max(1,warmup)
    progress=min(max((step-warmup)/max(1,total-warmup),0.),1.)
    return min_ratio+(1-min_ratio)*.5*(1+math.cos(math.pi*progress))


def masked_flow_step(sample,velocity,sigma,sigma_next,initial_noise,active_mask):
    if (sample.shape!=velocity.shape or sample.shape!=initial_noise.shape
        or active_mask.dtype!=torch.bool or active_mask.shape!=(sample.shape[-1],)):
        raise ValueError("Invalid denoising shapes or task action mask")
    result=sample+velocity*(sigma_next-sigma)
    return torch.where(active_mask,result,initial_noise*float(sigma_next))
