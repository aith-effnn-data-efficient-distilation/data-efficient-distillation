"""SemDeDup keep_hard, with a train-only threshold for an exact sample budget.

Algorithm reference: facebookresearch/SemDeDup at
6b4194511202c29b0e1ac8c730996777449ea2a4 (semdedup.py).
This implementation computes maxima in blocks; every predecessor participates.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_io import dump, sha256


def normalized(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError('Zero or nonfinite embeddings')
    return np.ascontiguousarray(x / norms)


def predecessor_scores(embeddings, block_size, device):
    """max(0, max earlier cosine); equivalent to triu(similarity, 1).max(0)."""
    import numpy as np
    import torch
    if block_size < 1:
        raise ValueError('block_size must be positive')
    n = len(embeddings)
    scores = np.zeros(n, dtype=np.float32)
    for j in range(0, n, block_size):
        end = min(j + block_size, n)
        right = torch.as_tensor(embeddings[j:end], device=device)
        maximum = torch.zeros(end-j, dtype=torch.float32, device=device)
        for i in range(0, end, block_size):
            left = torch.as_tensor(embeddings[i:min(i+block_size,end)], device=device)
            sim = left @ right.T
            preceding = torch.arange(i, i+len(left), device=device)[:,None] < torch.arange(j,end,device=device)[None,:]
            sim.masked_fill_(~preceding, 0.)
            maximum = torch.maximum(maximum, sim.max(dim=0).values)
        scores[j:end] = maximum.cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite similarity scores')
    return scores


def exact_budget(ids, scores, k, seed):
    import numpy as np
    scores = np.asarray(scores)
    if len(ids) != len(scores) or len(set(ids)) != len(ids) or not 1 <= k <= len(ids) or not np.isfinite(scores).all():
        raise ValueError('Invalid exact-budget input')
    threshold = float(np.partition(scores, k-1)[k-1])
    below = np.flatnonzero(scores < threshold)
    below = below[np.argsort(scores[below], kind='stable')]
    boundary = np.flatnonzero(scores == threshold)
    # Input order is the original train order. Only boundary choices consume this RNG.
    tie = np.random.default_rng(seed).permutation(boundary)
    selected = np.concatenate((below, tie[:k-len(below)]))
    return [int(ids[i]) for i in selected], dict(threshold=threshold, epsilon=1-threshold,
        below_threshold=len(below), boundary_size=len(boundary), boundary_selected=k-len(below))


def score_clusters(embeddings, assignments, centers, block_size, device):
    import numpy as np
    n = len(embeddings)
    scores, distances = np.zeros(n,np.float32), np.zeros(n,np.float32)
    ranks = np.zeros(n,np.int64)
    for cluster in range(len(centers)):
        pos = np.flatnonzero(assignments == cluster)
        if not len(pos):
            continue
        distance = 1 - embeddings[pos] @ centers[cluster]
        order = np.lexsort((pos, -distance))
        ordered = pos[order]
        distances[pos] = distance
        ranks[ordered] = np.arange(len(pos))
        scores[ordered] = predecessor_scores(embeddings[ordered], block_size, device)
    return scores, distances, ranks


def atomic_numpy(path, array):
    import numpy as np
    with TemporaryDirectory(dir=path.parent, prefix='.pending-') as work:
        pending = Path(work) / path.name
        with pending.open('wb') as stream:
            np.save(stream, array, allow_pickle=False)
        pending.replace(path)


def embeddings(cfg, data, out, report):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    inputs = hashlib.sha256()
    for idx, sentence in zip(data['idx'], data[cfg['text_column']], strict=True):
        inputs.update((json.dumps([idx,sentence], ensure_ascii=False)+'\n').encode())
    identity = {k:cfg[k] for k in ('encoder','encoder_revision','max_length','dtype','attention','batch_sizes')}
    identity.update(input_sha256=inputs.hexdigest(), code_sha256=sha256(__file__), pooling='last_nonpad',
                    padding_side='right', add_special_tokens=True, normalization='L2')
    cache = Path(cfg['cache_dir']) if cfg.get('cache_dir') else out
    cache.mkdir(parents=True, exist_ok=True)
    meta_path, array_path = cache/'embeddings.json', cache/'embeddings.npy'
    if meta_path.exists() and array_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta['identity'] == identity and sha256(array_path) == meta['sha256']:
            x = np.load(array_path, allow_pickle=False)
            if len(x) == len(data['idx']) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5):
                report.update(embedding_cache_hit=True, embedding_metadata=meta)
                if cache != out:
                    atomic_numpy(out/'embeddings.npy',x)
                    dump(out/'embeddings.json',meta)
                return x
    start = time.monotonic()
    model_path = snapshot_download(cfg['encoder'], revision=cfg['encoder_revision'],
        allow_patterns=['*.json','*.txt','*.safetensors','pytorch_model.bin'])
    report['encoder_download_s'] = time.monotonic()-start
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side='right')
    model = AutoModel.from_pretrained(model_path, local_files_only=True,
        dtype=getattr(torch,cfg['dtype']), attn_implementation=cfg['attention']).to(cfg['device']).eval()
    attempts = []
    for batch_size in cfg['batch_sizes']:
        try:
            rows = []
            with torch.inference_mode():
                for offset in range(0,len(data['idx']),batch_size):
                    tokens = tok(data[cfg['text_column']][offset:offset+batch_size], padding=True,
                                 truncation=True,max_length=cfg['max_length'],add_special_tokens=True,return_tensors='pt').to(cfg['device'])
                    hidden = model(**tokens).last_hidden_state
                    last = tokens['attention_mask'].sum(dim=1)-1
                    rows.append(hidden[torch.arange(len(last),device=cfg['device']),last].float().cpu().numpy())
            x = normalized(np.concatenate(rows))
            torch.cuda.synchronize()
            break
        except torch.cuda.OutOfMemoryError:
            attempts.append(dict(batch_size=batch_size,status='oom'))
            rows = []
            tokens = hidden = None
            torch.cuda.empty_cache()
    else:
        raise RuntimeError(f'Encoder OOM for configured batch sizes: {attempts}')
    report.update(embedding_s=time.monotonic()-start, embedding_cache_hit=False, oom_attempts=attempts,
                  embedding_batch_size=batch_size)
    atomic_numpy(array_path,x)
    meta = dict(identity=identity,effective_batch_size=batch_size,sha256=sha256(array_path),shape=list(x.shape))
    dump(meta_path,meta)
    report['embedding_metadata'] = meta
    if cache != out:
        atomic_numpy(out/'embeddings.npy',x)
        dump(out/'embeddings.json',meta)
    del model
    torch.cuda.empty_cache()
    return x


def run(cfg, out, report):
    import faiss
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    if cfg['dtype'] != 'float32':
        raise ValueError('This implementation requires FP32 embeddings')
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name(cfg['device'])!=cfg['expected_gpu']:
        raise ValueError('Unexpected GPU profile')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    def stage(value):
        report['stage']=value
        dump(out/'run.json',report)
    stage('data')
    start=time.monotonic()
    path=hf_hub_download(cfg['dataset'],cfg['train_file'],repo_type='dataset',revision=cfg['dataset_revision'])
    # Labels and validation are deliberately never loaded by the selector.
    data=pq.read_table(path,columns=['idx',cfg['text_column']]).to_pydict()
    if len(data['idx'])!=cfg['expected_train_size']:
        raise ValueError('Unexpected train size')
    if cfg['limit'] is not None:
        data={k:v[:cfg['limit']] for k,v in data.items()}
    n=len(data['idx']); k=int(n*cfg['fraction'])
    if len(set(data['idx']))!=n or not 1 <= k <= n or not 1 <= cfg['num_clusters'] <= n:
        raise ValueError('Invalid data/budget/clusters')
    report.update(data_download_s=time.monotonic()-start,n=n,k=k,data_sha256=sha256(path))
    stage('embeddings')
    x=embeddings(cfg,data,out,report)
    faiss.omp_set_num_threads(cfg['threads'])
    report['seeds']={}
    for seed in cfg['seeds']:
        target=out/str(seed);target.mkdir(exist_ok=False)
        stage(f'clustering:{seed}');start=time.monotonic()
        km=faiss.Kmeans(x.shape[1],cfg['num_clusters'],niter=cfg['niter'],nredo=cfg['nredo'],
                        spherical=True,seed=seed,gpu=False,max_points_per_centroid=n)
        km.train(x)
        _, assignment=km.index.search(x,1)
        assignment=assignment[:,0]
        centers=normalized(km.centroids)
        atomic_numpy(target/'centers.npy',centers)
        clustering_s=time.monotonic()-start
        stage(f'selection:{seed}');start=time.monotonic()
        scores, distances, ranks=score_clusters(x,assignment,centers,cfg['block_size'],cfg['device'])
        selected, threshold=exact_budget(data['idx'],scores,k,seed)
        torch.cuda.synchronize()
        selection_s=time.monotonic()-start
        with TemporaryDirectory(dir=target,prefix='.pending-') as work:
            pending=Path(work)/'scores.csv'
            with pending.open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['idx','cluster','rank','distance','M'])
                writer.writerows(zip(data['idx'],assignment.tolist(),ranks.tolist(),distances.tolist(),scores.tolist()))
            pending.replace(target/'scores.csv')
        dump(target/'selected_ids.json',selected)
        result=dict(seed=seed,selected=len(selected),clustering_s=clustering_s,selection_s=selection_s,
            threshold=threshold,cluster_sizes=np.bincount(assignment,minlength=cfg['num_clusters']).tolist(),
            selected_ids_sha256=sha256(target/'selected_ids.json'),scores_sha256=sha256(target/'scores.csv'))
        dump(target/'selection.json',result);report['seeds'][str(seed)]=result
    report.update(status='ok',stage='complete',peak_cuda_bytes=torch.cuda.max_memory_allocated(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    cfg_path, out = map(Path, sys.argv[1:3])
    cfg = json.loads(cfg_path.read_text())
    out.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg['visible_device']
    report = dict(status='running',stage='startup',config=cfg,runner_sha256=sha256(__file__))
    start = time.monotonic()
    try:
        run(cfg,out,report)
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        raise
    finally:
        report['elapsed_s']=time.monotonic()-start
        dump(out/'run.json',report)


if __name__=='__main__':
    main()
