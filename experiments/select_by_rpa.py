"""
Thí nghiệm A: chọn checkpoint theo RPA F1 trên tập val, thay vì val loss nhỏ nhất.
Tương ứng dòng đang bị comment trong models/CutAddPaste/trainer/early_stopping.py:45
    # elif score.f1(ScoreType.RevisedPointAdjusted) < self.best_score.f1(...) + self.delta:

Không sửa code gốc: install() monkeypatch trước khi cutAddPaste.py chạy (gọi từ run_seeds.py --select-by-rpa).

- Tập val giữ NGUYÊN như code gốc (cùng train_test_split, cùng random_state); chỉ ghi lại chỉ số gốc
  của từng cửa sổ val để xếp lại theo thời gian khi tính RPA (RPA cần thứ tự thời gian để nhận ra các đoạn).
- Val RPA được tính bằng cách chạy lại model (eval, no_grad) trên val theo thứ tự thời gian, nên KHÔNG
  tiêu thụ random state: quá trình train giống hệt baseline, chỉ khác epoch được chọn.
- RPA tính bằng numpy theo đúng công thức Merlion 1.1.1 (đã đối chiếu khớp 10/10 seed SWaT):
      precision = TP_đoạn / (TP_đoạn + FP_cửa_sổ), recall = TP_đoạn / số_đoạn
  ngưỡng: z-score, quét np.arange(-3, 3, 0.01) như ad_floating.
- LƯU Ý: val là 20% cửa sổ lấy từ CHÍNH tập test, nên đây là tái hiện giao thức của tác giả,
  không phải kết quả chính (dùng nhãn test để chọn checkpoint).

Đầu ra thêm: results/epoch_history_seed<SEED>.csv  (epoch, val_loss, val_rpa_f1, test_rpa_f1, selected)
"""
import csv
import os
import sys

import numpy as np
import torch

NU_GRID = np.arange(-3, 3, 0.01)
_STASH = {}


def _segments(y):
    y = np.r_[0, np.asarray(y).astype(int), 0]
    d = np.diff(y)
    return np.where(d == 1)[0], np.where(d == -1)[0]  # [start, end)


def best_rpa_f1(labels, scores):
    """RPA F1 lớn nhất trên lưới ngưỡng của ad_floating (giống Merlion RevisedPointAdjusted)."""
    labels = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=float)
    std = s.std()
    z = (s - s.mean()) / std if std != 0 else s
    starts, ends = _segments(labels)
    n_seg = len(starts)
    if n_seg == 0:
        return 0.0
    normal = labels == 0
    # max z trong từng đoạn: đoạn được phát hiện ở ngưỡng nu khi max z > nu
    seg_max = np.array([z[a:b].max() for a, b in zip(starts, ends)])
    z_normal = np.sort(z[normal])
    best = 0.0
    for nu in NU_GRID:
        tp = int((seg_max > nu).sum())
        fp = len(z_normal) - int(np.searchsorted(z_normal, nu, side="right"))
        if tp == 0:
            continue
        f1 = 2 * tp / (2 * tp + fp + (n_seg - tp))
        if f1 > best:
            best = f1
    return best


def _scores_in_order(model, x, device, batch_size=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            logits = model(x[i:i + batch_size].float().to(device))
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def _seed():
    argv = sys.argv
    return argv[argv.index("--seed") + 1] if "--seed" in argv else "NA"


def install():
    import dataloader.dataset as DS
    import models.CutAddPaste.trainer.trainer as T

    # 1) Ghi lại chỉ số gốc của các cửa sổ val. Thêm một mảng index vào train_test_split không đổi
    #    cách chia (chỉ phụ thuộc n_samples, stratify, random_state) và không đổi thứ tự trả về.
    orig_split = DS.train_test_split

    def split_with_index(*arrays, **kw):
        idx = np.arange(len(arrays[0]))
        res = orig_split(*arrays, idx, **kw)
        _STASH["val_idx"] = res[-1]
        return res[:-2]

    DS.train_test_split = split_with_index

    # 2) Lấy val (xếp theo thời gian) và nhãn test từ DataLoader mà data_generator tạo ra.
    orig_gen = DS.data_generator

    def data_generator(*a, **k):
        train_dl, val_dl, test_dl, n_anom = orig_gen(*a, **k)
        order = np.argsort(_STASH["val_idx"])
        ds = val_dl.dataset
        _STASH["val_x"] = ds.x_data[torch.as_tensor(order)]
        _STASH["val_y"] = ds.y_data.cpu().numpy()[order]
        _STASH["test_y"] = test_dl.dataset.y_data.cpu().numpy()
        return train_dl, val_dl, test_dl, n_anom

    DS.data_generator = data_generator
    import dataloader
    dataloader.data_generator = data_generator  # cutAddPaste.py làm `from dataloader import *`

    # 3) EarlyStopping chọn theo val RPA F1 (bằng nhau thì lấy epoch sau, như code gốc với delta=0).
    Base = T.EarlyStopping

    class RPAEarlyStopping(Base):
        def __init__(self, *a, **k):
            Base.__init__(self, *a, **k)
            self.epoch = 0
            self.history = []

        def __call__(self, score_reasonable, affiliation, score, indicator, predict1, predict2, model):
            self.epoch += 1
            device = next(model.parameters()).device
            val_scores = _scores_in_order(model, _STASH["val_x"], device)
            val_rpa = best_rpa_f1(_STASH["val_y"], val_scores)
            test_rpa = best_rpa_f1(_STASH["test_y"], predict2)
            Base.__call__(self, score_reasonable, affiliation, score, val_rpa, predict1, predict2, model)
            selected = self.counter == 0  # Base đặt counter = 0 mỗi khi cập nhật checkpoint tốt nhất
            self.history.append((self.epoch, -indicator, val_rpa, test_rpa, int(selected)))
            print(f"[select-by-rpa] epoch {self.epoch}: val loss {-indicator:.4f} | val RPA F1 {val_rpa:.4f}"
                  f" | test RPA F1 {test_rpa:.4f} | best val RPA {self.best_indicator:.4f}")
            os.makedirs("results", exist_ok=True)
            with open(os.path.join("results", f"epoch_history_seed{_seed()}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "val_loss", "val_rpa_f1", "test_rpa_f1", "is_best_so_far"])
                w.writerows(self.history)

    T.EarlyStopping = RPAEarlyStopping
