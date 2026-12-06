from types import SimpleNamespace

import torch

from .distill import TEACHER_T_MAX, align_student_time_boundary, fake_score_loss, student_objective
from .distributed import Objective
from .model import IDM, ImageDynamics
from .train import frozen


def _batch():
    torch.manual_seed(2)
    current = torch.randn(2, 16, 28, 28)
    next_frame = torch.randn_like(current)
    fourth = torch.randn_like(current)
    actions = torch.rand(2, 4, 2) - 0.5
    return (current, next_frame, actions[:, :1]), fourth, actions


def _finite_gradient(model):
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(torch.count_nonzero(g) for g in grads)


def test_flow_matching_has_four_action_gradient():
    batch, fourth, actions = _batch()
    teacher = ImageDynamics(64, 1, 2)
    idm = frozen(IDM())
    net = Objective(dict(teacher=teacher, idm=idm), 0.1, 0.25)
    net(batch, torch.arange(2), fourth, actions).backward()
    _finite_gradient(teacher)
    assert all(p.grad is None for p in idm.parameters())


def test_two_timescale_dmd_alignment_and_gradient_isolation():
    batch, _, _ = _batch()
    cfg = SimpleNamespace(paired_nfe=2, paired_every=4, paired_weight=0.0)
    teacher = frozen(ImageDynamics(64, 1, 2))
    student, fake = ImageDynamics(64, 1, 2), ImageDynamics(64, 1, 2)
    student.load_state_dict(teacher.state_dict())
    align_student_time_boundary(student, teacher)
    with torch.no_grad():
        assert torch.allclose(
            student._time(torch.tensor([1.0])),
            teacher._time(torch.tensor([TEACHER_T_MAX])),
            atol=1e-5,
        )

    # 1. Fake-score tracking step updates ONLY `fake`
    student.requires_grad_(False)
    floss = fake_score_loss(teacher, student, fake, batch)
    floss.backward()
    _finite_gradient(fake)
    assert all(p.grad is None for module in (student, teacher) for p in module.parameters())
    fake.zero_grad(set_to_none=True)

    # 2. Pure DMD2 student step updates ONLY `student`
    student.requires_grad_(True)
    fake.requires_grad_(False)
    loss, (dmd_part, pair_part) = student_objective(cfg, teacher, student, fake, batch)
    assert pair_part.item() == 0.0 and torch.allclose(loss.detach(), dmd_part.detach())
    loss.backward()
    _finite_gradient(student)
    assert all(p.grad is None for module in (fake, teacher) for p in module.parameters())
