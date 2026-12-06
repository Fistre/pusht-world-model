"""Recorded RGB access and fixed-panel geometry metrics."""
import cv2
import numpy as np
import torch

from data.codec import IMAGE_SHAPE, LATENT_SHAPE
from data.encode_frames import FrameSources, read_locations


def read_recorded_rgb(directory, ids):
    """Use the compact validation bundle when it contains every requested frame."""
    shape = ids.shape
    ids, inverse = np.unique(ids, return_inverse=True)
    panel = directory / "validation_rgb.npz"
    if panel.is_file():
        with np.load(panel, allow_pickle=False) as frames:
            frame_ids = frames["frame_id"]
            positions = np.searchsorted(frame_ids, ids)
            if np.all(positions < len(frame_ids)) and np.array_equal(frame_ids[positions], ids):
                return frames["rgb"][positions][inverse].reshape(*shape, *IMAGE_SHAPE)
    source, ref, files = read_locations(directory)
    sources = FrameSources(files, source[ids], ref[ids])
    images = sources.get(source[ids], ref[ids])
    return images[inverse].reshape(*shape, *IMAGE_SHAPE)


def locate(frame):
    r,g,b = frame.astype(np.int16).transpose(2,0,1)
    blue = np.uint8((b-r>65) & (b-g>45) & (b>=140))
    _, _, stats, center = cv2.connectedComponentsWithStats(blue,connectivity=8)
    keep = np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=12)+1
    if len(keep)!=1:
        return ("missing" if len(keep)==0 else "multiple"),None
    j=keep[0]
    x,y,w,h,area=stats[j]
    if x==0 or y==0 or x+w==frame.shape[1] or y+h==frame.shape[0]:
        return "clipped",None
    if not (40<=area<=300 and w<=26 and h<=26):
        return "malformed",None
    return "full",center[j]


def t_mask(rgb):
    rgb = rgb.astype(np.int32)
    # Fill and lighter debug-draw highlight of the visible official T object.
    colors = ((119,136,153),(143,163,184))
    near = np.minimum(*[np.square(rgb - c).sum(-1) for c in colors]) <= 30**2
    return near & (rgb[:,:,2]-rgb[:,:,0] >= 16) & (rgb[:,:,2]-rgb[:,:,1] >= 3) & (rgb[:,:,1]-rgb[:,:,0] >= 2)


def t_geometry(rgb):
    mask = t_mask(rgb).astype(np.uint8)
    _, labels, components, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # As in the blue pusher detector, ignore detached noise smaller than 12 pixels.
    keep = np.flatnonzero(components[1:, cv2.CC_STAT_AREA] >= 12) + 1
    if not len(keep):
        return 'missing', None, mask
    if len(keep) > 1:
        return 'multiple', None, np.isin(labels, keep).astype(np.uint8)
    index = keep[0]
    mask = (labels == index).astype(np.uint8)
    x, y, w, h, _ = components[index]
    if x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
        return 'clipped', None, mask
    return 'full', centers[index], mask


def rotation_error(real_mask, real_xy, synth_mask, synth_xy):
    """Relative angle aligning silhouettes about their visible centroids, 2-degree grid."""
    radius = 0.
    for mask, xy in ((real_mask, real_xy), (synth_mask, synth_xy)):
        pixels = np.column_stack(mask.nonzero())[:, ::-1]
        radius = max(radius, np.linalg.norm(pixels - xy, axis=1).max())
    mid = int(np.ceil(radius)) + 3
    size = (2*mid + 1, 2*mid + 1)
    # Cropping the reference on its integer grid avoids a second resampling of its outline.
    origin = np.floor(real_xy) - mid
    center = real_xy - origin
    crop = np.float32([[1, 0, -origin[0]], [0, 1, -origin[1]]])
    target = cv2.warpAffine(real_mask, crop, size, flags=cv2.INTER_NEAREST)
    n_target = cv2.countNonZero(target)
    best_iou, best_angle = -1., 0
    for degrees in sorted(range(-178, 181, 2), key=abs):
        rotate = cv2.getRotationMatrix2D(tuple(synth_xy), degrees, 1.)
        rotate[:, 2] += center - synth_xy
        rotated = cv2.warpAffine(synth_mask, rotate, size, flags=cv2.INTER_NEAREST)
        intersection = cv2.countNonZero(cv2.bitwise_and(target, rotated))
        iou = intersection / (n_target + cv2.countNonZero(rotated) - intersection)
        if iou > best_iou:
            best_iou, best_angle = iou, abs(degrees)
    return best_angle, best_iou


def measure(real, candidate, endpoint):
    p_real, t_real = real
    p_pred = locate(candidate)
    t_pred = t_geometry(candidate)
    row = {}
    for name, observed, predicted in [('pusher', p_real, p_pred), ('t', t_real, t_pred)]:
        for label, (status, xy, *_) in [('real', observed), ('pred', predicted)]:
            row[f'{name}_{label}_status'] = status
            row[f'{name}_{label}_x'] = float(xy[0]) if xy is not None else None
            row[f'{name}_{label}_y'] = float(xy[1]) if xy is not None else None
        row[f'{name}_center_px'] = (float(np.linalg.norm(predicted[1]-observed[1]))
                                    if predicted[1] is not None and observed[1] is not None else None)
    a, b = t_real[2], t_pred[2]
    union = cv2.countNonZero(cv2.bitwise_or(a, b))
    row['t_mask_iou'] = cv2.countNonZero(cv2.bitwise_and(a, b)) / union if union else None
    row['t_angle_deg'], row['t_aligned_iou'] = None, None
    if endpoint and row['t_center_px'] is not None:
        row['t_angle_deg'], row['t_aligned_iou'] = rotation_error(a, t_real[1], b, t_pred[1])
    return row


def stats(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not values.size:
        return dict(n=0, mean=None, median=None, p90=None)
    return dict(n=int(values.size), mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)))


def noises(seed, starts, step, device):
    # Key noise by diagnostic seed, row ID and physical offset. This survives
    # changes in batch partition and horizon selection.
    stack = []
    for row in starts:
        rng = np.random.Generator(np.random.Philox(np.random.SeedSequence([seed, int(row), step])))
        stack.append(rng.standard_normal(LATENT_SHAPE, dtype=np.float32))
    return torch.from_numpy(np.stack(stack)).to(device)


def flow_sample(teacher, kv, actions, noise, nfe):
    result = noise
    for j in range(nfe):
        t = result.new_full((len(result),), 1 - j / nfe)
        result = result - teacher.velocity(kv, result, t, actions) / nfe
    return result
