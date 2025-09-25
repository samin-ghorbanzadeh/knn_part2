import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.datasets import mnist

def load_and_prepare(normalize=True):
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.reshape(len(X_train), -1).astype(np.float32)
    X_test  = X_test.reshape(len(X_test), -1).astype(np.float32)
    if normalize:
        X_train /= 255.0
        X_test  /= 255.0
    return X_train, y_train, X_test, y_test

def take_subset(X, y, n):
    idx = np.random.RandomState(42).choice(len(X), size=n, replace=False)
    return X[idx], y[idx]

def pairwise_l2(XA, XB):
    XA_sq = np.sum(XA*XA, axis=1, keepdims=True)       # (m,1)
    XB_sq = np.sum(XB*XB, axis=1, keepdims=True).T     # (1,n)
    d2 = np.clip(XA_sq + XB_sq - 2.0*(XA @ XB.T), 0.0, None)
    return np.sqrt(d2).astype(np.float32)

def batched_distances(X_test, X_train, batch_size=256):
    n_test = len(X_test)
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        D = pairwise_l2(X_test[start:end], X_train)
        yield start, end, D

def topk_neighbors(dist_block, k):
    idx_part = np.argpartition(dist_block, kth=k-1, axis=1)[:, :k]
    part_sorted = np.take_along_axis(dist_block, idx_part, axis=1)
    order_in_k = np.argsort(part_sorted, axis=1)
    idx_sorted = np.take_along_axis(idx_part, order_in_k, axis=1)
    dists_sorted = np.take_along_axis(dist_block, idx_sorted, axis=1)
    return idx_sorted, dists_sorted

def majority_vote_fast(nei_labels_row, nei_dists_row, n_classes=10):
    counts = np.bincount(nei_labels_row, minlength=n_classes)
    maxc = counts.max()
    candidates = np.flatnonzero(counts == maxc)
    if len(candidates) == 1:
        return int(candidates[0])
    sums_all = np.bincount(nei_labels_row, weights=nei_dists_row, minlength=n_classes)
    best = candidates[np.argmin(sums_all[candidates])]
    return int(best)

def predict_batch(idx_sorted, dists_sorted, y_train, n_classes=10):
    nei_labels = y_train[idx_sorted]
    b = idx_sorted.shape[0]
    preds = np.empty(b, dtype=np.int64)
    for i in range(b):
        preds[i] = majority_vote_fast(nei_labels[i], dists_sorted[i], n_classes)
    return preds

def knn_predict_numpy(X_train, y_train, X_test, k=5, batch_size=256, n_classes=10):
    preds = np.empty(len(X_test), dtype=np.int64)
    for s, e, dist_block in batched_distances(X_test, X_train, batch_size=batch_size):
        idx_sorted, dists_sorted = topk_neighbors(dist_block, k)
        preds[s:e] = predict_batch(idx_sorted, dists_sorted, y_train, n_classes)
    return preds

def run_knn_numpy(X_train, y_train, X_test, y_test, k=5, batch_size=256):
    y_pred = knn_predict_numpy(X_train, y_train, X_test, k=k, batch_size=batch_size, n_classes=10)
    report = classification_report(y_test, y_pred, digits=4)
    acc = accuracy_score(y_test, y_pred)
    return y_pred, report, acc

