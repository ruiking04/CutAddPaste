"""Chấm lại score đã lưu (results/scores/*.npz) với các cách đặt ngưỡng khác, KHÔNG train lại.

Dùng đúng z_score của tác giả (models/anomaly_predict.py) và đúng metric Merlion (accumulate_tsad_score),
nên 'floating_orig' phải ra đúng RPA/PA đã báo cáo (kiểm tra tính tương đương).

Các cách đặt ngưỡng:
  floating_orig   như ad_floating của tác giả: z-score, thử ngưỡng trong [-3, 3) bước 0.01, lấy ngưỡng tốt nhất
                  trên nhãn test (RPA và PA chọn ngưỡng riêng)
  floating_ext    giống hệt nhưng nới khoảng tới z lớn nhất của score (bước 0.01)
  fix_<nu>        như ad_fix của tác giả: ngưỡng = phân vị 100*(1-nu) của z-score (nu=0.001 là giá trị trong config)
  direct          như ad_direct của tác giả: xác suất > 0.5

Bỏ affiliation (chậm, không cần cho RPA/PA).
    python rescore_thresholds.py --npz <file.npz> --out <file.json>
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from merlion.evaluate.anomaly import ScoreType, accumulate_tsad_score
from merlion.utils import TimeSeries

from models.anomaly_predict import z_score

FIX_NUS = [0.001, 0.005, 0.01, 0.02]


def metrics(target_ts, predict):
    s = accumulate_tsad_score(ground_truth=target_ts, predict=TimeSeries.from_pd(pd.DataFrame(predict)))
    return {"rpa": s.f1(ScoreType.RevisedPointAdjusted), "pa": s.f1(ScoreType.PointAdjusted),
            "pw": s.f1(ScoreType.Pointwise), "n_pred": int(predict.sum())}


def sweep(target_ts, z, grid):
    rows = []
    for nu in grid:
        m = metrics(target_ts, np.int64(z > nu))
        m["thr"] = float(nu)
        rows.append(m)
    return rows


def best(rows, key):
    vals = np.nan_to_num([r[key] for r in rows], nan=-1.0)
    i = int(np.argmax(vals))  # argmax lấy chỉ số đầu tiên, giống np.nanargmax của tác giả
    return rows[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = np.load(a.npz)
    scores = np.array(d["test_score"])
    target = np.array(d["test_label"])
    target_ts = TimeSeries.from_pd(pd.DataFrame(target))
    z = z_score(scores)
    zmax = float(np.max(z))

    base = sweep(target_ts, z, np.arange(-3, 3, 0.01))          # đúng lưới của ad_floating
    ext_grid = np.arange(3, zmax + 0.01, 0.01) if zmax >= 3 else np.array([])
    ext = sweep(target_ts, z, ext_grid)
    out = {"npz": a.npz, "n": int(len(z)), "n_anomaly_windows": int(target.sum()), "z_max": zmax,
           "z_p999": float(np.percentile(z, 99.9)), "results": {}}
    rb, pb = best(base, "rpa"), best(base, "pa")
    out["results"]["floating_orig"] = {"rpa": rb["rpa"], "rpa_thr": rb["thr"], "pa": pb["pa"], "pa_thr": pb["thr"],
                                       "n_pred_at_rpa_thr": rb["n_pred"]}
    re_, pe = best(base + ext, "rpa"), best(base + ext, "pa")
    out["results"]["floating_ext"] = {"rpa": re_["rpa"], "rpa_thr": re_["thr"], "pa": pe["pa"], "pa_thr": pe["thr"],
                                      "n_pred_at_rpa_thr": re_["n_pred"]}
    for nu in FIX_NUS:
        thr = np.percentile(z, 100 * (1 - nu))
        m = metrics(target_ts, np.int64(z > thr))
        out["results"][f"fix_{nu}"] = {"rpa": m["rpa"], "pa": m["pa"], "pw": m["pw"], "thr": float(thr),
                                       "n_pred": m["n_pred"]}
    m = metrics(target_ts, np.int64(scores > 0.5))
    out["results"]["direct"] = {"rpa": m["rpa"], "pa": m["pa"], "pw": m["pw"], "n_pred": m["n_pred"]}
    # đường cong RPA theo ngưỡng (để vẽ/kiểm tra sau)
    out["curve"] = [{"thr": r["thr"], "rpa": r["rpa"], "pa": r["pa"], "n_pred": r["n_pred"]} for r in base + ext]
    out["sec"] = time.time() - t0
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    r = out["results"]
    print(f"orig RPA {r['floating_orig']['rpa']:.4f}@{r['floating_orig']['rpa_thr']:.2f} | ext RPA "
          f"{r['floating_ext']['rpa']:.4f}@{r['floating_ext']['rpa_thr']:.2f} | zmax {zmax:.2f} | {out['sec']:.0f}s")


if __name__ == "__main__":
    main()
