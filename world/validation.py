"""Score the original 95 matched H8 validation windows with FM or DMD."""
import json
import time

import numpy as np
import torch

from data.codec import FrameCodec
from agent.model import AgentTeacher
from agent.rgb_metrics import flow_sample, locate, measure, noises, read_recorded_rgb, t_geometry
from data.targets import rank as milestone_rank
from world.model import ImageDynamics


GROUPS = {"ordinary": "uniform", "near_threshold": "hard_negative", "success_end": "true_success"}
PANEL_LIMITS = {"smoke": (1, 1, 1), "quick": (32, 16, None), "full": (None, None, None)}
NOISE_SEED = 72337
HORIZON = 8
def panel(split, size, index, data):
    source = json.loads(index.read_text())
    if source["split"] != split:
        raise ValueError("Milestone archive split disagrees with its panel")
    archive = source["horizons"][str(HORIZON)]
    original_roots = np.asarray(archive["rows"], dtype=np.int64)
    groups = {}
    for (name, key), limit in zip(GROUPS.items(), PANEL_LIMITS[size], strict=True):
        indices = np.asarray(archive["groups_by_row"][key], dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= len(original_roots)):
            raise ValueError(f"Archive group {key} references an invalid window")
        expected = {"uniform": 256, "hard_negative": 128, "true_success": 47 if split == "validation" else 49}
        if len(indices) != expected[key]:
            raise ValueError(f"Unexpected number of archived windows for {key}")
        # Keep groups disjoint for interpretation; enrichments remain complete.
        if key == "uniform":
            enrichments = np.r_[archive["groups_by_row"]["hard_negative"], archive["groups_by_row"]["true_success"]]
            indices = indices[~np.isin(indices, enrichments)]
        if limit is not None:
            rng = np.random.default_rng([523832, HORIZON, int(split == "blind")])
            indices = np.sort(rng.choice(indices, size=limit, replace=False))
        groups[name] = original_roots[indices]

    roots = np.unique(np.concatenate(list(groups.values())))
    # The original successful RGB verifier uses root + offset. Verify this
    # against the archived consecutive episode/tick/image alignment for every group.
    paths = roots[:, None] + np.arange(HORIZON)
    with np.load(data / "rows.npz", allow_pickle=False) as replay:
        obs, nxt = (replay[key] for key in ("obs", "nxt"))
        if paths.min() < 0 or paths.max() >= len(obs):
            raise ValueError("Archived window exceeds replay")
        ended, cut, truncated = (replay[key][paths] for key in ("terminal", "collection_cut", "truncated"))
        expected_split = 1 if split == "validation" else 2
        success = np.isin(roots, groups["success_end"])
        if (not np.all(replay["split"][paths] == expected_split)
                or not np.all(replay["episode"][paths] == replay["episode"][roots, None])
                or not np.all(replay["tick"][paths] == replay["tick"][roots, None] + np.arange(HORIZON))
                or not np.array_equal(nxt[paths[:, :-1]], obs[paths[:, 1:]])
                or (ended | cut | truncated)[:, :-1].any()
                or not np.array_equal(ended[:, -1], success)):
            raise ValueError("Archived IDs do not identify the expected contiguous held-out trajectories")
        image_ids = np.column_stack((obs[roots], nxt[paths]))
        coverage = replay["coverage"][image_ids[:, 1:]]
        kind = replay["coverage_kind"][image_ids[:, 1:]]
        near = np.isin(roots, groups["near_threshold"])
        if not np.all((kind[near, -1] == 1) & (coverage[near, -1] >= .90) & (coverage[near, -1] <= .95)):
            raise ValueError("Archived near-threshold windows disagree with their exact endpoint coverage")
        if not np.array_equal(kind[:, -1] == 2, success):
            raise ValueError("Archived success labels disagree with right-censored endpoint coverage")
        truth = np.where(kind == 1, milestone_rank(coverage), np.where(kind == 2, 5, -1))
        actions = replay["actions"][paths]
        seeds = replay["seed"][roots]
    if actions.shape != (len(roots), HORIZON, 2) or actions.dtype != np.float32 or not np.isfinite(actions).all():
        raise ValueError("Expected finite float32 relative32 controls for all eight actions")
    if len(roots) != sum(map(len, groups.values())):
        raise ValueError("Archived group selection contains duplicate roots")
    groups = {name: np.searchsorted(roots, ids) for name, ids in groups.items()}
    return roots, groups, image_ids, actions, seeds, truth


@torch.inference_mode()
def compare_student(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    began=time.monotonic()
    roots,groups,ids,actions,seeds,_=panel("validation","quick",args.panel,args.data)
    with np.load(args.physics) as p:
        idx=np.searchsorted(p["frame_id"], ids)
        if (idx >= len(p["frame_id"])).any() or not np.array_equal(p["frame_id"][idx],ids):
            raise ValueError("Physical coverage is missing from the fixed rollout panel")
        truth=p["coverage"][idx]
        rid=np.searchsorted(p["row_id"],roots[:,None]+np.arange(8))
        if (rid >= len(p["row_id"])).any() or not np.array_equal(p["row_id"][rid],roots[:,None]+np.arange(8)):
            raise ValueError("Motion rows do not match the fixed panel")
        moved=(p["motion_px"][rid]>=1.).any(1)
    frames=np.load(args.data/"frames.npy",mmap_mode="r")
    raw=read_recorded_rgb(args.data,ids[:,-1])
    geometry=[(locate(im),t_geometry(im)) for im in raw]
    raw1=read_recorded_rgb(args.data,ids[:,1])
    geometry1=[(locate(im),t_geometry(im)) for im in raw1]
    ck=torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    teacher=AgentTeacher().cuda().eval();teacher.load_state_dict(ck["teacher"])
    cov=torch.nn.Linear(512,1).cuda().eval();cov.load_state_dict(ck["coverage"])
    student=None
    if args.student:
        saved=torch.load(args.student,map_location="cpu",mmap=True,weights_only=False)
        if "teacher_step" in saved and saved["teacher_step"] != ck["step"]:
            raise ValueError("Student and frozen context have different source updates")
        student=ImageDynamics().cuda().eval();student.load_state_dict(saved["student"])
        student_step=saved["step"]
        del saved
    if args.nfe<=0:raise ValueError("Expected positive integration steps")
    codec=FrameCodec(device="cuda:0", weight=args.vae)
    if args.visual_quality:
        perceptual=load_lpips()
    if args.baselines:raw0=read_recorded_rgb(args.data,ids[:,0])
    quality={}
    real_cls=[]; imagined_cls=[]; rgb_metrics=[]; rgb_metrics1=[]
    torch.set_float32_matmul_precision("high")
    for i in range(0,len(roots),16):
        sl=slice(i,i+16); ctrl=torch.as_tensor(actions[sl],device="cuda")
        z=torch.as_tensor(frames[ids[sl,0]],device="cuda").float(); pred=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for j in range(8):
                kv,_=teacher.context(z)
                noise=noises(NOISE_SEED,roots[sl],j,"cuda")
                z=(student.generate(kv,ctrl[:,j],noise) if student is not None
                   else flow_sample(teacher,kv,ctrl[:,j],noise,args.nfe))
                if j==0:first_z=z
                pred.append(teacher.agent_state(z))
            target=torch.as_tensor(frames[ids[sl,1:]],device="cuda").float()
            true_h=teacher.agent_state(target.flatten(0,1)).reshape(len(z),8,-1)
        real_cls.extend(cov(true_h.float()).sigmoid().squeeze(-1).cpu().tolist())
        imagined_cls.extend(cov(torch.stack(pred,1).float()).sigmoid().squeeze(-1).cpu().tolist())
        for j,latent,target_rgb,gt_geometry,measures in ((1,first_z,raw1,geometry1,rgb_metrics1),(8,z,raw,geometry,rgb_metrics)):
            decoded=codec.decode_rgb(latent)
            measures.extend(measure(gt,im,j==8) for gt,im in zip(gt_geometry[sl],decoded,strict=True))
            if args.visual_quality:
                target_z=target[:,j-1]
                quality.setdefault(f"h{j}_model",[]).extend(score(perceptual,latent,target_z,decoded,target_rgb[sl]))
                if args.baselines:
                    z0=torch.as_tensor(frames[ids[sl,0]],device="cuda").float()
                    quality.setdefault(f"h{j}_copy",[]).extend(score(perceptual,z0,target_z,raw0[sl],target_rgb[sl]))
                    quality.setdefault(f"h{j}_vae",[]).extend(score(perceptual,target_z,target_z,codec.decode_rgb(target_z),target_rgb[sl]))
    real=np.asarray(real_cls);imagine=np.asarray(imagined_cls)
    summary={}
    for group,members in dict(all=np.arange(len(roots)),moving_t=np.flatnonzero(moved),**groups).items():
        x=members
        if not len(x): continue
        row=dict(windows=len(x),real_h8_cov_mae_pp=float(100*np.abs(real[x,-1]-truth[x,-1]).mean()),
                 imagined_h8_cov_mae_pp=float(100*np.abs(imagine[x,-1]-truth[x,-1]).mean()),
                 imagined_h1_cov_mae_pp=float(100*np.abs(imagine[x,0]-truth[x,1]).mean()))
        for k in ("pusher_center_px","t_center_px","t_angle_deg"):
            measured=[rgb_metrics[j][k] for j in x if rgb_metrics[j][k] is not None]
            row[k]=dict(n=len(measured),mean=float(np.mean(measured)) if measured else None)
        summary[group]=row
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if quality:
        quality={k:np.asarray(v) for k,v in quality.items()}
        np.savez_compressed(args.out.with_name(args.out.stem+"_quality.npz"),root=roots,seed=seeds,moving_t=moved,**quality)
        score_groups={}
        for group,ix in dict(all=np.arange(len(roots)),moving_t=np.flatnonzero(moved),**groups).items():
            score_groups[group]={k:dict(n=len(ix),latent_mse=float(v[ix,0].mean()),lpips=float(v[ix,1].mean()))
                                 for k,v in quality.items()}
        args.out.with_name(args.out.stem+"_quality.json").write_text(json.dumps(dict(metric="LPIPS AlexNet v0.1; 224x224 RGB [-1,1]; MSE on 16x28x28 native Wan latents",groups=score_groups),indent=2,allow_nan=False)+"\n")
    pixel_rows=[dict(root=int(roots[i]),seed=int(seeds[i]),frame=int(ids[i,j]),step=j,moving_t=bool(moved[i]),**m)
                for j,measured in ((1,rgb_metrics1),(8,rgb_metrics)) for i,m in enumerate(measured)]
    args.out.with_name(args.out.stem+"_pixels.json").write_text(json.dumps(pixel_rows,allow_nan=False)+"\n")
    np.savez_compressed(args.out.with_suffix(".npz"),root=roots,seed=seeds,frame=ids,truth=truth,
                        real_prediction=real,imagined_prediction=imagine,moving_t=moved)
    args.out.write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),step=ck["step"],
                        summary=summary,noise_seed=NOISE_SEED,seconds=time.monotonic()-began,
                        nfe=1 if student is not None else args.nfe,
                        student_path=str(args.student.resolve()) if args.student else None,
                        student_step=student_step if student is not None else None),
                        indent=2,allow_nan=False)+"\n")
    print(summary["all"])


def load_lpips():
    import lpips

    return lpips.LPIPS(net="alex", version="0.1", verbose=False).cuda().eval().requires_grad_(False)


def score(metric,z,truth,rgb,raw):
    def image(batch):
        return torch.from_numpy(np.ascontiguousarray(batch)).to(z.device).permute(0,3,1,2).float().div_(127.5).sub_(1.)
    mse=(z.float()-truth.float()).square().flatten(1).mean(1)
    distance=metric(image(rgb),image(raw)).reshape(-1)
    if not (torch.isfinite(mse).all() and torch.isfinite(distance).all()):
        raise ValueError("Nonfinite image-quality result")
    return np.column_stack((mse.cpu().numpy(),distance.cpu().numpy()))
