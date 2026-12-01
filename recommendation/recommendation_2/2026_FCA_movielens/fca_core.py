import os
import ot
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import argparse
import time
from scipy.spatial import distance
from sklearn.cluster import KMeans




class NumpyDataset:
    def __init__(self, data, colors):
        self.data = data
        self.colors = colors

    def __getitem__(self, index):
        return self.data[index], self.colors[index]

    def __len__(self):
        return len(self.data)


class NumpyDataLoader:
    def __init__(self, dataset, batch_size, shuffle=True, drop_last=False, output_ids=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.output_ids = output_ids

    def __iter__(self):
        self.indices = np.arange(len(self.dataset))
        if self.shuffle:
            np.random.shuffle(self.indices)
        if self.drop_last:
            self.indices = self.indices[:len(self.indices) - len(self.indices) % self.batch_size]
        return self

    def __next__(self):
        if len(self.indices) == 0:
            raise StopIteration
        
        indices = self.indices[:self.batch_size]
        self.indices = self.indices[self.batch_size:]
        
        if self.output_ids:
            batch = []
            for i in indices:
                batch.append((i, self.dataset[i][0], self.dataset[i][1]))
            ids, data, labels = zip(*batch)
            return np.array(ids), np.array(data), np.array(labels)
        else:
            batch = [self.dataset[i] for i in indices]
            data, labels = zip(*batch)
            return np.array(data), np.array(labels)


def optimize_coupling(xs, centers, numItermax=5000, numThreads=3):

    # only for binary sensitive attribute
    n_colors = 2
    assert n_colors == len(xs)
    ns = [len(xs_i) for xs_i in xs]
    pis = np.array(ns) / np.sum(ns)
    pi_0, pi_1 = pis[0], pis[1]

    n_0, n_1 = ns[0], ns[1]
    w_0, w_1 = np.ones(n_0) / n_0, np.ones(n_1) / n_1
    
    D_01 = 2 * pi_0 * pi_1 * ot.dist(xs[0], xs[1])
    
    Taxs_0_1 = pi_0 * np.repeat(xs[0], n_1, 0) + pi_1 * np.tile(xs[1], (n_0, 1))
    mid_distances = distance.cdist(Taxs_0_1, centers, metric='minkowski', p=2)
    mid_assignments = np.argmin(mid_distances, axis=1)
    C_01 = (mid_distances[np.arange(mid_distances.shape[0]), mid_assignments]**2)
    # C_mami = C_mami.reshape(n_1, n_0).T
    C_01 = C_01.reshape(n_0, n_1)
    
    Coupling_0_1 = ot.emd(w_0, w_1, D_01+C_01, numItermax=numItermax, numThreads=numThreads)

    return Taxs_0_1, Coupling_0_1.flatten(), n_0, n_1



def optimize_center(Taxs, gammas, centers, centers_module, centers_optimizer, K, seed=2024, gradient_descent=False, use_cuda=False):
    if gradient_descent:
        Taxs = torch.from_numpy(Taxs).float().cuda() if use_cuda else torch.from_numpy(Taxs).float()
        gammas = torch.from_numpy(gammas).float().cuda() if use_cuda else torch.from_numpy(gammas).float()
        for _ in range(20):
            distances = torch.cdist(Taxs, centers_module.weight, p=2)
            assignments = torch.argmin(distances, dim=1)
            energy = (gammas * (distances[torch.arange(distances.shape[0]), assignments]**2)).sum()
            centers_optimizer.zero_grad()
            energy.backward()
            centers_optimizer.step()
        new_centers = centers_module.weight.data.cpu().detach().numpy()
    else:
        kmeans = KMeans(n_clusters=K, init=centers, random_state=seed)
        # kmeans = KMeans(n_clusters=K, random_state=seed)
        kmeans.fit(X=Taxs, sample_weight=gammas)
        new_centers = kmeans.cluster_centers_
    return new_centers



def random_hard_assigning(arr):
    max_values = np.max(arr, axis=1)
    max_mask = arr == max_values[:, None]
    chosen_indices = np.array([np.random.choice(np.where(row)[0]) for row in max_mask])
    return chosen_indices



def assigning(xs, Taxs, gammas, centers, K):
    """
    xs: (n, d) # n = n0 + n1
    colors: (n, )
    Taxs: (n0 * n1, d)
    gammas: (n0 * n1, )
    n_majors: (B, ) # B = batch_size
    n_minors: (B, ) # B = batch_size
    centers: (K, d)
    K: int
    """
    
    color_xs = [[], []]
    color_assignments = [[], []]
    for sub_xs, sub_Taxs, sub_gammas in zip(xs, Taxs, gammas):
        
        n_0, n_1 = sub_xs[0].shape[0], sub_xs[1].shape[0]
        
        sub_distances = distance.cdist(sub_Taxs, centers, metric='minkowski', p=2)
        sub_assignments = np.argmin(sub_distances, axis=1)
        
        # shape: (n0, n1)
        sub_gammas_i_j = sub_gammas.reshape(n_0, n_1)
        sub_assignments_i_j = sub_assignments.reshape(n_0, n_1)

        # for s = 0
        prob_assignments_0 = np.zeros(shape=(n_0, K))
        for row in range(n_0):
            for k in range(K):
                prob_assignments_0[row, k] = n_0 * np.sum(sub_gammas_i_j[row][sub_assignments_i_j[row] == k])

        # for s = 1
        prob_assignments_1 = np.zeros(shape=(n_1, K))
        for col in range(n_1):
            for k in range(K):
                prob_assignments_1[col, k] = n_1 * np.sum(sub_gammas_i_j.T[col][sub_assignments_i_j.T[col] == k])

        color_xs[0].append(sub_xs[0])
        color_xs[1].append(sub_xs[1])
        color_assignments[0].append(random_hard_assigning(prob_assignments_0))
        color_assignments[1].append(random_hard_assigning(prob_assignments_1))
    
    color_xs[0] = np.concatenate(color_xs[0])
    color_xs[1] = np.concatenate(color_xs[1])
    color_assignments[0] = np.concatenate(color_assignments[0])
    color_assignments[1] = np.concatenate(color_assignments[1])

    return color_xs, color_assignments



def evaluation(color_xs, color_assignments, centers, n_color, K):
    
    # objectives
    cluster_cnts = []
    objective = 0.0
    for xs_i, assignments_i in zip(color_xs, color_assignments):
        distances_i = distance.cdist(xs_i, centers, metric='minkowski', p=2)
        objective += (distances_i[np.arange(distances_i.shape[0]), assignments_i]**2).sum()
        
        sub_cluster_cnts = []
        for k in range(K):
            sub_cluster_cnts.append((assignments_i == k).sum())
        cluster_cnts.append(sub_cluster_cnts)
    
    # balance
    all_cluster_cnts = np.array(cluster_cnts).sum(axis=0)
    k_ratio = all_cluster_cnts / all_cluster_cnts.sum()
    s_balances = []
    for color in range(n_color):
        s_balances.append((np.array(cluster_cnts[color]) / np.sum(cluster_cnts[color])) / k_ratio)
    balance = np.array(s_balances).min(axis=1).min()

    return objective, balance


def run_fca(np_data, np_colors, seed):
    """FCA 클러스터링. 반환: color_xs, color_assignments, centers"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    full_batch=True
    batch_size= 4096
    gradient_descent = True
    use_cuda = torch.cuda.is_available()
    iters = 10
    numItermax = 1000
    l2_normalize = True
    K = 5
    d = np_data.shape[1]
    n_color = 2
    xs = []
    for color in range(n_color):
        xs.append(np_data[np_colors == color])
        print(f'[Info] Data shape for {color}th color: {np_data[np_colors == color].shape}')
    colors = [i*np.ones(xs_i.shape[0]) for i, xs_i in enumerate(xs)]
    dset = NumpyDataset(np.concatenate(xs), np.concatenate(colors))
    batch_size = batch_size
    if full_batch:
        batch_size = len(np.concatenate(xs))
    dloader = NumpyDataLoader(dset, batch_size=batch_size,
                                shuffle=True, drop_last=False)
    centers = np.random.normal(0, 1, (K, d))
    centers_module = None
    centers_optimizer = None
    if gradient_descent:
        lr = 5e-3 
        centers_module = nn.Linear(d, K, bias=False)
        centers_optimizer = torch.optim.Adam(centers_module.parameters(), lr=lr)
        if use_cuda:
            centers_module = centers_module.cuda()
    elapsed_times = []
    best_it, best_original_energy, best_energy, best_balance = 0, 1e+10, 1e+10, 0.0
    subbest_it, subbest_original_energy, subbest_energy, subbest_balance = 0, 1e+10, 1e+10, 0.0
    for it in range(iters):
        start_time = time.time()
        it += 1
        if gradient_descent:
            centers = centers_module.weight.data.cpu().detach().numpy()
        all_xs, all_Taxs, all_gammas, all_colors = [], [], [], []
        all_n_0, all_n_1 = [], []
        for batch_xs, batch_colors in dloader:
            sub_batch_xs = []
            for color in range(n_color):
                sub_batch_xs.append(batch_xs[batch_colors == color])
            sub_batch_colors = [i*np.ones(sub_batch_xs_i.shape[0]) for i, sub_batch_xs_i in enumerate(sub_batch_xs)]
            sub_Tax_i_j, sub_gamma_i_j, sub_n_0, sub_n_1 = optimize_coupling(sub_batch_xs, centers, numItermax=numItermax)
            all_xs.append(sub_batch_xs)
            all_Taxs.append(sub_Tax_i_j)
            all_gammas.append(sub_gamma_i_j)
            all_colors.append(np.concatenate(sub_batch_colors))
            all_n_0.append(sub_n_0)
            all_n_1.append(sub_n_1)
        all_colors = np.concatenate(all_colors)
        flat_all_Taxs = np.concatenate(all_Taxs)
        flat_all_gammas = np.concatenate([sub_gamma / sub_gamma.shape[0] for sub_gamma in all_gammas])
        centers = optimize_center(flat_all_Taxs, flat_all_gammas,
                                    centers, centers_module, centers_optimizer, K, seed=seed,
                                    gradient_descent=gradient_descent, use_cuda=use_cuda)
        elapsed_times.append(time.time() - start_time)
        color_xs, color_assignments = assigning(all_xs, all_Taxs, all_gammas, centers, K)
        objective, balance = evaluation(color_xs, color_assignments, centers, n_color, K)
        print(f'[{it}/{iters}] Energy / Balance: {objective:.3f} / {balance:.3f}')
        if balance > best_balance:
            best_it = it
            best_balance = balance
            best_energy = objective
            best_original_energy = objective
        if objective < subbest_energy:
            subbest_it = it
            subbest_balance = balance
            subbest_energy = objective
            subbest_original_energy = objective
    elapsed_time_per_iter = np.mean(elapsed_times)
    elapsed_time_total = np.sum(elapsed_times)
    results = {'type': [type],
                'seed':[seed],
                'gradient_descent': [gradient_descent],
                'iters': [iters],
                'full_batch': [f'real_{full_batch}'],
                'batch_size': [batch_size],
                'l2_normalize': [l2_normalize],
                'elapsed_time_per_iter': [elapsed_time_per_iter],
                'elapsed_time_total': [elapsed_time_total],
                'best_it': [best_it],
                'best_original_energy': [best_original_energy],
                'best_energy': [best_energy],
                'best_balance': [best_balance],
                'subbest_it': [subbest_it],
                'subbest_original_energy': [subbest_original_energy],
                'subbest_energy': [subbest_energy],
                'subbest_balance': [subbest_balance]
                }
    columns = list(results.keys())
    df_results = pd.DataFrame(results, columns=columns)
    print(f'[BEST balance/{iters}] Energy / Balance: {best_energy:.3f} / {best_balance:.3f}')
    print(f'[BEST energy/{iters}] Energy / Balance: {subbest_energy:.3f} / {subbest_balance:.3f}')
    return color_xs, color_assignments, np.asarray(centers, dtype=np.float64)


def run_kmeans(np_data, np_colors, seed, K=5):
    """k-means 클러스터링. 반환: color_xs, color_assignments, centers"""
    xs = [np_data[np_colors == color] for color in range(2)]
    kmeans = KMeans(n_clusters=K, random_state=seed).fit(np.concatenate(xs))
    a = kmeans.predict(np.concatenate(xs))
    return xs, [a[:len(xs[0])], a[len(xs[0]):]], kmeans.cluster_centers_


# ── 추천과 평가: 뒤 18열(장르별 평균 평점)만 사용 ──
def top2_table(color_xs, color_assignments, K=5):
    """클러스터마다 평점이 가장 높은 장르로 많이 꼽힌 1, 2위 장르."""
    x = np.concatenate(color_xs)[:, 18:]
    a = np.concatenate(color_assignments)
    top2 = []
    for k in range(K):
        order = pd.DataFrame(x[a == k].argmax(axis=1)).value_counts()
        top2.append((order.index[0][0], order.index[1][0]))
    return np.array(top2)


def evaluate(color_xs, color_assignments, K=5):
    """정확도는 평점 3.0 초과, 남녀 공정성은 3.0 이상을 성공으로 본다."""
    top2 = top2_table(color_xs, color_assignments, K)
    over, atleast = [], []
    for x, a in zip(color_xs, color_assignments):
        r, rec = x[:, 18:], top2[a]
        idx = np.arange(len(r))
        g0, g1 = r[idx, rec[:, 0]], r[idx, rec[:, 1]]
        over.append((g0 > 3.0) | (g1 > 3.0))
        atleast.append((g0 >= 3.0) | (g1 >= 3.0))
    m, w = atleast[0].mean(), atleast[1].mean()
    return {"정확도": float(np.concatenate(over).mean()), "남": float(m), "여": float(w),
            "공정성(DP)": float(abs(m - w))}


# ── 시간: 사람마다 가장 가까운 center를 찾아 그 클러스터의 1, 2위 추천 ──
def infer(x, centers, top2):
    d2 = (x ** 2).sum(1)[:, None] - 2 * x @ centers.T + (centers ** 2).sum(1)
    return top2[d2.argmin(1)]


def paired_time_increase_pct(base_fn, fair_fn, repeat=30, warmup=3):
    """unfair(base)와 fair 추천을 번갈아 repeat번 재고, 쌍마다 |fair 시간 / base 시간 - 1| x 100을 구해 시간 증가율을 낸다."""
    for _ in range(warmup):
        base_fn(); fair_fn()
    diffs, base_ts, fair_ts = [], [], []
    for _ in range(repeat):
        t0 = time.perf_counter(); base_fn()
        t1 = time.perf_counter(); fair_fn()
        t2 = time.perf_counter()
        base_ts.append(t1 - t0)
        fair_ts.append(t2 - t1)
        diffs.append(abs((t2 - t1) / (t1 - t0) - 1.0) * 100.0)
    return float(np.percentile(diffs, 25)), float(np.median(base_ts)), float(np.median(fair_ts))