"""Action-conditioned flow matching on single-frame Wan image latents."""
import torch
from torch import nn
from torch.nn import functional as F


def rotation(head_dim, tick):
    y, x = torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij")
    spatial = head_dim // 6 * 2
    widths = [head_dim - 2 * spatial, spatial, spatial]
    positions = [torch.full_like(x, tick), y, x]
    angle = torch.cat([pos.reshape(-1, 1) * 10000 ** (-torch.arange(0, w, 2) / w)
                       for pos, w in zip(positions, widths)], -1)
    return torch.stack([angle.cos(), angle.sin()], -1)[None, None]


def rotate(x, rot):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    c, s = rot.unbind(-1)
    return torch.stack([a*c-b*s, b*c+a*s], -1).flatten(-2).to(x.dtype)


class Layer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3*d)
        self.q_norm = nn.RMSNorm(d, eps=1e-5)
        self.k_norm = nn.RMSNorm(d, eps=1e-5)
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(approximate="tanh"), nn.Linear(4*d, d))
        self.mod = nn.Parameter(torch.randn(1, 1, 6, d) / d**.5)

    def forward(self, x, emb, rot, prior):
        shift, scale, gate, s2, c2, g2 = (emb + self.mod[:, 0]).to(x.dtype).unbind(1)
        q, k, v = self.qkv(self.ln1(x)*(1+scale[:, None])+shift[:, None]).chunk(3, -1)
        def heads(a):
            return a.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        q = rotate(heads(self.q_norm(q).to(v.dtype)), rot)
        k = rotate(heads(self.k_norm(k).to(v.dtype)), rot)
        v = heads(v)
        if prior is not None:
            k = torch.cat((prior[0], k), 2)
            v = torch.cat((prior[1], v), 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + gate[:, None] * self.out(y)
        return x + g2[:, None] * self.ff(self.ln2(x)*(1+c2[:, None])+s2[:, None]), (k, v)


class ImageDynamics(nn.Module):
    def __init__(self, d=512, depth=12, heads=8):
        super().__init__()
        self.d = d
        self.patch = nn.Conv3d(16, d, (1,2,2), stride=(1,2,2))
        self.time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(d, 6*d))
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.bias = nn.Parameter(torch.randn(1,1,2,d) / d**.5)
        self.head = nn.Linear(d, 64)
        # Fixed positions preserve the order of relative controls. An explicit
        # validity bit distinguishes padded controls from a physical zero action.
        self.controls = nn.Sequential(nn.Linear(12, d), nn.SiLU(), nn.Linear(d, d))
        for i in (0,1,4):
            self.register_buffer(f"rot{i}", rotation(d//heads, i), persistent=False)
        self.register_buffer("freq", 10000 ** (-torch.arange(128, dtype=torch.float64)/128), persistent=False)

    def load_old_trunk(self, path):
        old = torch.load(path, map_location="cpu", weights_only=True)
        skipped = sorted(k for k in old if k.startswith(("action.", "reward_")))
        inc = self.load_state_dict({k:v for k,v in old.items() if k not in skipped}, strict=False)
        if inc.unexpected_keys or set(inc.missing_keys) != {k for k in self.state_dict() if k.startswith("controls.")}:
            raise ValueError(f"Unexpected old trunk keys: {inc}")
        return dict(path=str(path), matched=sorted(set(old)-set(skipped)), discarded=skipped, fresh=inc.missing_keys)

    def _tokens(self, z):
        if z.ndim != 4 or z.shape[1:] != (16,28,28):
            raise ValueError(f"Expected [B,16,28,28], got {z.shape}")
        return self.patch(z.unsqueeze(2)).flatten(2).transpose(1,2)

    def _time(self, t):
        phase = 1000 * t.reshape(-1,1).double() * self.freq
        return self.time(torch.cat((phase.cos(), phase.sin()), 1).float())

    def context(self, z):
        x = self._tokens(z)
        emb = self.condition(self._time(z.new_zeros(len(z)))).reshape(len(z), 6, self.d)
        cache = []
        for layer in self.layers:
            x, kv = layer(x, emb, self.rot0, None)
            cache.append(kv)
        return cache, x

    def velocity(self, kv, noisy, t, actions):
        b = len(noisy)
        if actions.ndim == 2:
            actions = actions[:, None]
        if actions.shape not in ((b,1,2),(b,4,2)) or t.numel() != b or len(kv) != len(self.layers):
            raise ValueError("Bad action, timestep or KV shape")
        h = actions.size(1)
        controls = F.pad(F.pad(actions, (0,1), value=1.), (0,0,0,4-h)).flatten(1)
        e = self._time(t) + self.controls(controls)
        emb = self.condition(e).reshape(b, 6, self.d)
        x = self._tokens(noisy)
        for layer, prior in zip(self.layers, kv):
            x, _ = layer(x, emb, getattr(self, f"rot{h}"), prior)
        shift, scale = (self.bias[:,0] + e[:,None]).to(x.dtype).unbind(1)
        y = self.head(self.norm(x)*(1+scale[:,None])+shift[:,None])
        return y.reshape(b,14,14,2,2,16).permute(0,5,1,3,2,4).reshape_as(noisy).float()

    def generate(self, kv, action, noise):
        return noise - self.velocity(kv, noise, noise.new_ones(len(noise)), action)


def image_head(channels, outputs):
    return nn.Sequential(nn.Conv2d(channels, 64, 3, 2, 1), nn.GroupNorm(8,64), nn.SiLU(),
                         nn.Conv2d(64, 96, 3, 2, 1), nn.GroupNorm(8,96), nn.SiLU(),
                         nn.Flatten(), nn.Linear(96*7*7, 256), nn.SiLU(), nn.Linear(256, outputs))


class Coverage(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = image_head(16, 1)

    def forward(self, z):
        return self.net(z).flatten().float().sigmoid()


class IDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = image_head(32, 2)

    def forward(self, z, z_next):
        return self.net(torch.cat((z, z_next-z), 1)).tanh()
