from knn_numpy import load_and_prepare, take_subset, run_knn_numpy
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np


def main():
    Xtr, ytr, Xte, yte = load_and_prepare()
    Xtr_sub, ytr_sub = take_subset(Xtr, ytr, 10000)

    k = 5
    y_pred, report, acc = run_knn_numpy(Xtr_sub, ytr_sub, Xte, yte, k=k, batch_size=256)

    print(f"Accuracy: {acc:.4f}")
    print(report)

    idx_te = np.random.RandomState(0).choice(len(Xte), 500, replace=False)
    Xte_small, yte_small = Xte[idx_te], yte[idx_te]
    y_np, rep_np, acc_np = run_knn_numpy(Xtr_sub, ytr_sub, Xte_small, yte_small, k=5, batch_size=256)
    print(f"[NumPy] acc={acc_np:.4f}")

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(Xtr_sub, ytr_sub)
    y_sk = knn.predict(Xte_small)
    acc_sk = accuracy_score(yte_small, y_sk)
    print(f"[sklearn] acc={acc_sk:.4f}")


if __name__ == "__main__":
    main()
