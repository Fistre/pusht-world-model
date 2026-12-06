"""Single-frame FM teacher with a one-way Dreamer 4 agent token."""
import torch
from torch import nn
from torch.nn import functional as F

from world.model import ImageDynamics

from .heads import CategoricalPolicyHead, ContinueHead, RewardHead, twohot_encode


def actor_head(mtp_length=8):
    return CategoricalPolicyHead(latent_dim=512, action_dim=2, num_bins=41,
                                 hidden_dim=512, num_layers=4, mtp_length=mtp_length)


def reward_head(mtp_length=8):
    return RewardHead(latent_dim=512, hidden_dim=512, num_bins=255, num_layers=4,
                      mtp_length=mtp_length)


def continue_head(mtp_length=8):
    return ContinueHead(latent_dim=512, hidden_dim=512, num_layers=4, mtp_length=mtp_length)


def project_offsets(head, h):
    """Evaluate the reference head's independent projections in one GEMM."""
    layers = head.output_heads
    weights = torch.cat([layer.weight for layer in layers])
    biases = torch.cat([layer.bias for layer in layers])
    return F.linear(head.backbone(h), weights, biases).reshape(len(h), len(layers), -1).float()


class AgentTeacher(ImageDynamics):
    def __init__(self, d=512, depth=12, heads=8):
        super().__init__(d=d, depth=depth, heads=heads)
        self.agent_cls = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.agent_norm = nn.RMSNorm(d, eps=1e-6)

    def agent_context(self, z):
        image = self._tokens(z)
        emb = self.condition(self._time(z.new_zeros(len(z)))).reshape(len(z), 6, self.d)
        cls = self.agent_cls.expand(len(z), -1, -1)
        cache = []
        for layer in self.layers:
            image, kv = layer(image, emb, self.rot0, None)
            cls, _ = layer(cls, emb, self.rot0[:, :, :1], kv)
            cache.append(kv)
        return cache, self.agent_norm(cls[:, 0]).float()

    def agent_state(self, z):
        return self.agent_context(z)[1]
