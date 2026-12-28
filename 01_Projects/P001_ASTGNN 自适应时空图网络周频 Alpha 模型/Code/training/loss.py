import torch
from torch.nn import functional as F

#用额外的计算换取显存空间
class _SigmoidRank(torch.autograd.Function):
    """按行分块计算降序软名次。反传重算比较概率，避免保存多个 N×N 矩阵。"""

    block_size = 512

    @staticmethod #软排序前向计算
    def forward(ctx, x, temperature):
        ctx.save_for_backward(x)
        ctx.temperature = temperature
        ranks = torch.empty_like(x)
        for start in range(0, x.numel(), _SigmoidRank.block_size):
            rows = slice(start, start + _SigmoidRank.block_size)
            p = (x[None, :] - x[rows, None]).div_(temperature).sigmoid_()
            # 自身比较贡献 0.5，补 0.5 后名次从 1 开始。
            ranks[rows] = p.sum(dim=1) + 0.5
        return ranks

    @staticmethod #软排序反向传播
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        for start in range(0, x.numel(), _SigmoidRank.block_size):
            rows = slice(start, start + _SigmoidRank.block_size)
            p = (x[None, :] - x[rows, None]).div_(ctx.temperature).sigmoid_()
            # 每对股票对两个名次的贡献方向相反，权重 p(1-p) 对称。
            delta = grad[None, :] - grad[rows, None]
            dx[rows] = (delta * p * (1 - p)).sum(dim=1) / ctx.temperature
        return dx, None

#Sigmoid 软排序的计算方法
def soft_rank(values, temperature):
    centered = values - values.mean()
    scale = values.std(unbiased=False).clamp_min(1e-8)
    return _SigmoidRank.apply(centered / scale, temperature)


def _unit_centered(values):
    return F.normalize(values - values.mean(), dim=0, eps=1e-8)


def prepare_prediction_loss(target, valid, objective="mse", rankic_temperature=0.1):
    """同一交易日的正常预测、I-FGSM 各步及对抗预测共用标签及其软排名。(Y的软排名,对抗训练中不用重复算) """
    labels = target[valid]
    if objective == "mse":
        return lambda scores: F.mse_loss(scores[valid], labels)
    if objective == "rankic":
        labels = soft_rank(labels, rankic_temperature)
    elif objective != "ic":
        raise ValueError(f"Unknown prediction objective: {objective}")
    unit_labels = _unit_centered(labels)

    def loss(scores):
        values = scores[valid]
        if objective == "rankic":
            values = soft_rank(values, rankic_temperature)
        return -torch.dot(_unit_centered(values), unit_labels)

    return loss


def prediction_loss(scores, target, valid, objective="mse", rankic_temperature=0.1):
    return prepare_prediction_loss(target, valid, objective, rankic_temperature)(scores)


# 正交项在完整截面上计算，保留 Gram 矩阵对角线。
def orthogonality_loss(factors):
    num_stocks, num_factors = factors.shape
    gram = factors.T @ factors
    return torch.linalg.matrix_norm(gram, ord="fro") / (num_stocks * num_factors**2)
