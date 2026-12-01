# FCA(Fair Clustering via Alignment) 사람 단위 추천.
# 클러스터링 함수는 recommendation_2/1028_Fair_Recommender의 test_fair.ipynb와 같음.
# unfair는 같은 코드에서 성별 가중치 pi를 (0.99, 0.01)로 고정 (test_unfair.ipynb와 같음).
import os
import warnings
import ot
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import argparse
import time
from scipy.spatial import distance
from sklearn.cluster import KMeans

# ot.emd의 numThreads deprecation 경고, numItermax 미달성 경고만 타겟으로 숨김 (다른 warning은 그대로 노출)
warnings.filterwarnings("ignore", message="The 'numThreads' parameter is deprecated.*")
warnings.filterwarnings("ignore", message="numItermax reached before optimality.*")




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


# ── 클러스터링 1회 실행 ──
def run_clustering(np_data, np_colors, seed, batch_size, K=5, iters=10, numItermax=1000,
                   gradient_descent=True, verbose=True):
    """FCA 클러스터링.
    반환: color_xs, color_assignments(성별별 데이터와 클러스터), centers"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    use_cuda = torch.cuda.is_available()

    d = np_data.shape[1]
    n_color = 2
    xs = [np_data[np_colors == color] for color in range(n_color)]
    colors = [i*np.ones(xs_i.shape[0]) for i, xs_i in enumerate(xs)]
    if verbose:
        for color in range(n_color):
            print(f'[Info] Data shape for {color}th color: {xs[color].shape}')
    dset = NumpyDataset(np.concatenate(xs), np.concatenate(colors))
    dloader = NumpyDataLoader(dset, batch_size=batch_size, shuffle=True, drop_last=False)

    centers = np.random.normal(0, 1, (K, d))
    centers_module = None
    centers_optimizer = None
    if gradient_descent:
        centers_module = nn.Linear(d, K, bias=False)
        centers_optimizer = torch.optim.Adam(centers_module.parameters(), lr=5e-3)
        if use_cuda:
            centers_module = centers_module.cuda()

    for it in range(1, iters + 1):
        if gradient_descent:
            centers = centers_module.weight.data.cpu().detach().numpy()
        all_xs, all_Taxs, all_gammas = [], [], []
        for batch_xs, batch_colors in dloader:
            sub_batch_xs = [batch_xs[batch_colors == color] for color in range(n_color)]
            sub_Tax_i_j, sub_gamma_i_j, _, _ = optimize_coupling(sub_batch_xs, centers, numItermax=numItermax)
            all_xs.append(sub_batch_xs)
            all_Taxs.append(sub_Tax_i_j)
            all_gammas.append(sub_gamma_i_j)
        flat_all_Taxs = np.concatenate(all_Taxs)
        flat_all_gammas = np.concatenate([g / g.shape[0] for g in all_gammas])
        centers = optimize_center(flat_all_Taxs, flat_all_gammas, centers, centers_module, centers_optimizer,
                                  K, seed=seed, gradient_descent=gradient_descent, use_cuda=use_cuda)
        color_xs, color_assignments = assigning(all_xs, all_Taxs, all_gammas, centers, K)
        objective, balance = evaluation(color_xs, color_assignments, centers, n_color, K)
        if verbose:
            print(f'[{it}/{iters}] Energy / Balance: {objective:.3f} / {balance:.3f}')

    return color_xs, color_assignments, np.asarray(centers, dtype=np.float64)


def run_kmeans(np_data, np_colors, seed, K=5):
    """비교용 k-means. 반환: color_xs, color_assignments(성별별 데이터와 클러스터)"""
    xs = [np_data[np_colors == color] for color in range(2)]
    a = KMeans(n_clusters=K, random_state=seed).fit_predict(np.concatenate(xs))
    return xs, [a[:len(xs[0])], a[len(xs[0]):]]


# ── 추천과 평가: 앞 n_items열(0/1)만 사용 ──
def recommend_top2(group_all):
    """클러스터 안에서 1인 사람이 많은 1, 2위 항목."""
    order = np.argsort(-group_all.sum(axis=0), kind="stable")
    return order[0], order[1]


def top2_table(color_xs, color_assignments, K=5, n_items=18):
    x = np.concatenate(color_xs)[:, :n_items]
    a = np.concatenate(color_assignments)
    return np.array([recommend_top2(x[a == k]) for k in range(K)])


def evaluate(color_xs, color_assignments, K=5, n_items=18):
    """클러스터마다 1, 2위 항목을 전원에게 추천. 둘 중 하나라도 1이면 성공."""
    top2 = top2_table(color_xs, color_assignments, K, n_items)
    hits = []
    for x, a in zip(color_xs, color_assignments):
        x = x[:, :n_items]
        rec = top2[a]
        idx = np.arange(len(x))
        hits.append((x[idx, rec[:, 0]] == 1) | (x[idx, rec[:, 1]] == 1))
    m, w = hits[0].mean(), hits[1].mean()
    total = np.concatenate(hits).mean()
    return {"성공률": float(total), "남": float(m), "여": float(w), "남녀 차이": float(abs(m - w))}


def cluster_table(color_xs, color_assignments, names, K=5, n_items=18):
    top2 = top2_table(color_xs, color_assignments, K, n_items)
    rows = []
    for k in range(K):
        gm = color_xs[0][color_assignments[0] == k][:, :n_items]
        gw = color_xs[1][color_assignments[1] == k][:, :n_items]
        g0, g1 = top2[k]
        rows.append({"클러스터": k, "남": len(gm), "여": len(gw),
                     "추천 1위": names[g0], "추천 2위": names[g1],
                     "남 성공률": round(float(((gm[:, g0] == 1) | (gm[:, g1] == 1)).mean()), 3),
                     "여 성공률": round(float(((gw[:, g0] == 1) | (gw[:, g1] == 1)).mean()), 3)})
    return pd.DataFrame(rows)
