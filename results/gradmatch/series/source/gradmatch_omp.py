"""Static PerClassPerGradient selector; OMP adapted from CORDS (MIT).

Source: decile-team/cords @ 8d10c7f5d96e071f98c20e4e9ff4c41c2c4ea2af,
cords/selectionstrategies/helpers/omp_solvers.py, OrthogonalMP_REG_Parallel_V1.
See CORDS-LICENSE. Deliberate boundary fixes are described in docs/gradmatch.md.
"""
import numpy as np
import torch


def class_gradients(logits, features, labels):
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError('Expected the pooled input of the final linear classifier')
    residual = logits.softmax(-1).gather(1, labels[:, None]) - 1
    return residual * torch.cat((torch.ones_like(features[:, :1]), features), dim=1)


def omp_v1(A, b, budget, lam, eps):
    if A.ndim != 2 or b.shape != (A.shape[0],) or not 0 <= budget <= A.shape[1]:
        raise ValueError('Invalid OMP dimensions/budget')
    if lam < 0 or eps < 0 or not torch.isfinite(A).all() or not torch.isfinite(b).all():
        raise ValueError('Invalid/nonfinite OMP input')
    x = torch.zeros(A.shape[1], device=A.device, dtype=A.dtype)
    residual = b.detach().clone()
    normb = b.norm().item()
    indices, iterations = [], 0
    if normb == 0:
        return x, dict(stop='zero_target', iterations=0, relative_residual=0.)
    stop = 'budget'
    for iteration in range(budget):
        if residual.norm().item() / normb < eps:
            stop = 'tolerance'
            break
        projections = A.T @ residual
        if not torch.isfinite(projections).all():
            raise ValueError('Nonfinite OMP projections')
        index = int(torch.argmax(projections))
        if index in indices:
            stop = 'repeated_candidate'
            break
        indices.append(index)
        iterations = iteration + 1
        if len(indices) == 1:
            row = A[:, index]
            coefficients = (projections[index] / torch.dot(row, row)).reshape(1, 1)
            active = row.reshape(1, -1)
        else:
            active = torch.cat((active, A[:, index].reshape(1, -1)), dim=0)
            def solve(rows):
                gram = rows @ rows.T + lam * torch.eye(len(rows), device=A.device, dtype=A.dtype)
                return torch.linalg.lstsq(gram, (rows @ b).reshape(-1, 1)).solution
            coefficients = solve(active)
            while len(indices) and coefficients.min().item() < 0:
                drop = int(coefficients.argmin())
                del indices[drop]
                active = torch.cat((active[:drop], active[drop + 1:]), dim=0)
                if not indices:
                    break
                coefficients = solve(active)
        if not indices:
            stop = 'empty_support'
            residual = b.detach().clone()
            break
        if not torch.isfinite(coefficients).all():
            raise ValueError('Nonfinite OMP coefficients')
        residual = b - (active.T @ coefficients).reshape(-1)
    if indices:
        x[indices] = coefficients.reshape(-1)
    return x, dict(stop=stop, iterations=iterations, relative_residual=residual.norm().item() / normb)


def quotas(labels, k):
    classes, counts = np.unique(labels, return_counts=True)
    if k < 1 or k > len(labels):
        raise ValueError('Invalid selection budget')
    # Integer remainders avoid rounding ambiguities at class ties.
    sizes = counts * k // len(labels)
    remainder = counts * k % len(labels)
    order = sorted(range(len(classes)), key=lambda i: (-int(remainder[i]), int(classes[i])))
    for i in order[:k - int(sizes.sum())]:
        sizes[i] += 1
    return [(int(c), int(size)) for c, size in zip(classes, sizes)]


def select(ids, labels, gradients, k, seed, cfg):
    ids, labels = np.asarray(ids), np.asarray(labels)
    if len(ids) != len(set(ids.tolist())) or len(ids) != len(labels) or len(ids) != len(gradients):
        raise ValueError('Invalid selection alignment')
    rng = np.random.default_rng(seed)
    chosen, weights, diagnostics = [], [], []
    positive_total = 0
    for cls, budget in quotas(labels, k):
        positions = np.flatnonzero(labels == cls)
        A = torch.as_tensor(np.asarray(gradients[positions]).T.copy(), device=cfg['device'])
        b = A.sum(1)
        w, meta = omp_v1(A, b, budget, cfg['lam'], cfg['eps'])
        support = torch.where(w > 0)[0].cpu().numpy()
        positive_total += len(support)
        remaining = np.setdiff1d(np.arange(len(positions)), support)
        fill = rng.choice(remaining, budget - len(support), replace=False)
        selected = np.concatenate((support, fill))
        values = np.concatenate((w[support].cpu().numpy(), np.ones(len(fill), dtype=np.float32)))
        final = torch.zeros_like(w)
        final[torch.as_tensor(selected, device=A.device)] = torch.as_tensor(values, device=A.device)
        denominator = b.norm().item()
        meta.update(label=cls, quota=budget, omp_support=len(support), fill=len(fill),
                    relative_residual_after_fill=(b - A @ final).norm().item() / denominator if denominator else 0.)
        diagnostics.append(meta)
        chosen.extend(ids[positions[selected]].tolist()); weights.extend(values.tolist())
        print(f'class={cls} quota={budget} support={len(support)} stop={meta["stop"]}', flush=True)
    if positive_total == 0:
        raise ValueError('OMP produced no positive support; target training is prohibited')
    w = np.asarray(weights, dtype=np.float64)
    if len(chosen) != k or len(set(chosen)) != k or not np.isfinite(w).all() or not (w > 0).all():
        raise ValueError('Invalid final selection/weights')
    return chosen, weights, dict(classes=diagnostics, omp_support=positive_total,
        fill_fraction=(k-positive_total)/k, weight_min=float(w.min()), weight_max=float(w.max()),
        weight_sum=float(w.sum()), effective_size=float(w.sum()**2 / (w @ w)))
