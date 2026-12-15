"""Auxiliary SE(3) regression head for moved objects (``MODEL.SE3_HEAD``).

For each moved object whose ``describe`` entry gives a ``distance_m``, the head reads the LLM's
final hidden state at the position that predicts the first token of that value (teacher forced)
and regresses the object's exact relative transform: the world-frame translation of its origin
(3, metres) and its rotation as 6D (the first two columns of ``R1 R0^T``, ``[r00, r10, r20,
r01, r11, r21]``; ``datasets/vlm_cd_se3.py``). The loss is smooth-L1 on the translation plus
the Frobenius distance between the Gram-Schmidt rotation matrices. The head runs in fp32.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

TRANSLATION_BETA = 0.1  # metres: smooth-L1 switches from quadratic to linear here
IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def rot6d_to_matrix(r6, eps=1e-6):
    """Gram-Schmidt rotation matrices of 6D rotations (the dataset's column convention).

    Parameters
    ----------
    r6 : torch.Tensor
        ``(..., 6)``: first column, then second column.
    eps : float

    Returns
    -------
    torch.Tensor
        ``(..., 3, 3)`` with columns ``a``, ``b``, ``a x b``.
    """
    a = F.normalize(r6[..., :3], dim=-1, eps=eps)
    b = r6[..., 3:6]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1, eps=eps)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], dim=-1)


def rotation_angle_deg(R):
    """Total rotation angle of ``(..., 3, 3)`` matrices, degrees in ``[0, 180]``."""
    cos = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


class SE3Head(nn.Module):
    """MLP from an LLM hidden state to ``(translation 3, rotation 6D 6)``, in fp32.

    The last layer starts near zero with the identity rotation as its bias, so the first
    predictions are "no move" and the Gram-Schmidt step is well conditioned.

    Parameters
    ----------
    in_dim : int
        LLM hidden size.
    hidden_dim : int
    """

    def __init__(self, in_dim, hidden_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 9))
        last = self.mlp[-1]
        nn.init.normal_(last.weight, std=1e-3)
        with torch.no_grad():
            last.bias.copy_(torch.tensor((0.0, 0.0, 0.0) + IDENTITY_6D))

    def forward(self, hidden):
        """``(N, in_dim)`` hidden states -> ``(N, 9)`` fp32 ``[t (3), r6 (6)]``."""
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.mlp(hidden.float())

    @staticmethod
    def loss(pred, target):
        """Smooth-L1 translation loss + Frobenius rotation-matrix distance, each averaged.

        Parameters
        ----------
        pred, target : torch.Tensor
            ``(N, 9)``.

        Returns
        -------
        tuple of torch.Tensor
            ``(total, translation, rotation)`` scalars.
        """
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float()
            trans = F.smooth_l1_loss(pred[:, :3], target[:, :3], beta=TRANSLATION_BETA)
            rot = torch.linalg.matrix_norm(rot6d_to_matrix(pred[:, 3:]) - rot6d_to_matrix(target[:, 3:])).mean()
            return trans + rot, trans, rot

    @staticmethod
    def decode(pred):
        """Per row: ``(translation [3], distance_m, rotation_deg)`` as Python floats."""
        pred = pred.detach().float()
        t = pred[:, :3]
        dist = t.norm(dim=-1)
        rot = rotation_angle_deg(rot6d_to_matrix(pred[:, 3:]))
        out = []
        for ti, d, r in zip(t.tolist(), dist.tolist(), rot.tolist()):
            if all(math.isfinite(v) for v in ti + [d, r]):
                out.append((ti, d, r))
            else:
                out.append(None)
        return out
