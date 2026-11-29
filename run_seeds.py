"""
Chạy cutAddPaste.py lần lượt cho nhiều seed rồi tổng hợp mean ± std, so sánh với paper.
Không sửa code gốc: mỗi seed được chạy đúng bằng lệnh
    python -u cutAddPaste.py --selected_dataset <DATASET> --seed <SEED> --device <DEVICE>

Chạy từ THƯ MỤC GỐC của repo:
    python run_seeds.py                       # SWaT, seed 0-9, bỏ qua seed đã có kết quả
    python run_seeds.py --seeds 0 1 3         # chỉ chạy các seed chỉ định
    python run_seeds.py --report-only         # không chạy, chỉ tổng hợp từ kết quả đã có
    python run_seeds.py --force               # chạy lại cả seed đã có kết quả
    python run_seeds.py --set weight=5e-4 --workdir artifacts/exp_A_wd5e-4
    python run_seeds.py --select-by-rpa --workdir artifacts/select_by_rpa
                                              # thí nghiệm A: checkpoint theo RPA F1 trên val
                                              # biến thể: ghi đè config trong bộ nhớ, kết quả ghi riêng vào workdir

Đầu ra:
    logs/<dataset>-full-<seed>-<ngày>-seeds.log     log từng seed
    results/CutAddPaste_<DATASET>_seeds_report.md   bảng tổng hợp (paper | kết quả | chênh lệch) + từng seed
    results/CutAddPaste_<DATASET>_seeds_report.csv  điểm từng seed (%)

Std là độ lệch chuẩn mẫu (ddof=1). Paper không nêu rõ cách tính std.
"""
import argparse
import datetime
import os
import subprocess
import sys

import numpy as np
import pandas as pd

METHOD = "CutAddPaste"
# Hàng (tên trong summary.csv, tên hiển thị)
METRICS = [("RPA F1", "RPA F1"), ("PA F1", "PA F1"),
           ("Point-wise F1", "Point-wise F1"), ("Affiliation F1", "Affiliation F1")]
# Paper (KDD'24), hàng CutAddPaste: Table 3 (RPA, PA) và Table 5 (PW, Affiliation), 10 runs, đơn vị %
PAPER = {
    "SWaT": {"RPA F1": (45.86, 2.64), "PA F1": (92.35, 1.03),
             "Point-wise F1": (77.92, 1.05), "Affiliation F1": (76.30, 2.28)},
}
# Biến thể ablation (paper Mục 4.4, Table 3): tên -> lời gọi hàm CÓ SẴN của tác giả trong
# dataloader/generate_negative.py, thay cho cut_add_paste_outlier(x, c) trong dataset.py.
VARIANTS = {
    "cutout": "G.cut_outliers(x)",
    "pointadd": "G.point_outliers(x, c)",
    "trendadd": "G.collective_trend_outliers(x, c)",
    "same_cutpaste": "G.cut_paste_outliers_same(x)",
    "diff_cutpaste": "G.cut_paste_outliers_other(x)",
    "samecap": "G.cut_paste_outliers_same_trend(x, c)",
}
# Paper Table 3, cột SWaT (RPA F1, PA F1). Paper không báo Point-wise/Affiliation cho biến thể.
PAPER_VARIANTS = {
    "SWaT": {
        "cutout": {"RPA F1": (34.24, 3.63), "PA F1": (87.12, 1.24)},
        "pointadd": {"RPA F1": (24.31, 5.42), "PA F1": (85.15, 1.68)},
        "trendadd": {"RPA F1": (25.32, 3.29), "PA F1": (84.96, 2.30)},
        "same_cutpaste": {"RPA F1": (26.95, 3.51), "PA F1": (84.86, 1.73)},
        "diff_cutpaste": {"RPA F1": (44.23, 3.59), "PA F1": (92.30, 1.20)},
        "samecap": {"RPA F1": (33.90, 10.03), "PA F1": (87.97, 5.80)},
    },
}


def run_info_path(dataset, seed):
    return os.path.join("results", f"{METHOD}_{dataset}_seed{seed}_run_info.json")


REPO = os.path.dirname(os.path.abspath(__file__))


def build_cmd(dataset, seed, device, overrides, last_epoch=False, variant=None, select_by_rpa=False):
    """Không có override: chạy đúng `cutAddPaste.py`. Có override: tạm ghi đè thuộc tính Config
    trong bộ nhớ rồi chạy cutAddPaste.py như script chính (không sửa file config).
    last_epoch=True: EarlyStopping luôn giữ kết quả của epoch mới nhất (delta = -inf), nên dùng
    model của epoch cuối thay vì epoch có Valid loss thấp nhất (giống nhánh AIOps/UCR).
    select_by_rpa=True: thí nghiệm A, chọn checkpoint theo RPA F1 trên val (experiments/select_by_rpa.py)."""
    script = os.path.join(REPO, "cutAddPaste.py")
    argv = ["--selected_dataset", dataset, "--seed", str(seed), "--device", device]
    if not overrides and not last_epoch and not variant and not select_by_rpa:
        return [sys.executable, "-u", script] + argv
    patch = ""
    if variant:
        # dataset.py làm `from .generate_negative import *`, nên data_generator tra tên
        # cut_add_paste_outlier trong module dataloader.dataset: gán lại ở đó là đủ.
        patch += (
            "import dataloader.dataset as DS, dataloader.generate_negative as G; "
            f"DS.cut_add_paste_outlier = lambda x, c: {VARIANTS[variant]}; "
        )
    if last_epoch:
        patch += (
            "import models.CutAddPaste.trainer.trainer as T; B = T.EarlyStopping; "
            "T.EarlyStopping = type('LastEpochEarlyStopping', (B,), {'__init__': "
            "lambda s, *a, **k: (B.__init__(s, *a, **k), setattr(s, 'delta', float('-inf')))[0]}); "
        )
    if select_by_rpa:
        patch += "import experiments.select_by_rpa as SBR; SBR.install(); "
    code = (
        "import sys, runpy, importlib; "
        f"sys.path.insert(0, {REPO!r}); "
        + patch +
        f"m = importlib.import_module('conf.cut_add_paste.{dataset}_Configs'); O = m.Config.__init__; "
        f"OV = {overrides!r}; "
        "m.Config.__init__ = lambda s: (O(s), [setattr(s, k, v) for k, v in OV.items()])[0]; "
        f"sys.argv = ['cutAddPaste.py'] + {argv!r}; "
        f"runpy.run_path({script!r}, run_name='__main__')"
    )
    return [sys.executable, "-u", "-c", code]


def prepare_workdir(dataset):
    """Thư mục kết quả riêng: cần data/<dataset>/ vì cutAddPaste.py đọc dữ liệu theo đường dẫn tương đối.
    Dùng hard link (không tốn thêm dung lượng), nếu không được thì copy."""
    import shutil
    src_dir = os.path.join(REPO, "data", dataset.lower())
    dst_dir = os.path.join("data", dataset.lower())
    os.makedirs(dst_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        if not name.endswith(".csv"):
            continue
        dst = os.path.join(dst_dir, name)
        if not os.path.exists(dst):
            try:
                os.link(os.path.join(src_dir, name), dst)
            except OSError:
                shutil.copy2(os.path.join(src_dir, name), dst)


def run_one(dataset, seed, device, overrides=None, last_epoch=False, variant=None, select_by_rpa=False):
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"{dataset.lower()}-full-{seed}-{datetime.date.today():%Y%m%d}-seeds.log")
    cmd = build_cmd(dataset, seed, device, overrides, last_epoch, variant, select_by_rpa)
    shown = f"cutAddPaste.py --selected_dataset {dataset} --seed {seed} --device {device}"
    if variant:
        shown += f"  [variant: {variant}]"
    if overrides:
        shown += f"  [config overrides: {overrides}]"
    if last_epoch:
        shown += "  [checkpoint: last epoch]"
    if select_by_rpa:
        shown += "  [checkpoint: best val RPA F1]"
    print(f"\n========== seed {seed}: {shown}\n           log: {os.path.abspath(log_path)}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace")
            log.write(line)
            log.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        return proc.wait()


def collect(dataset, seeds):
    """Lấy điểm từng seed từ summary.csv. Nếu một seed có nhiều cột, lấy cột mới nhất (bên phải nhất)."""
    path = os.path.join("results", f"{METHOD}_{dataset}_summary.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0)
    rows = {}
    for col in df.columns:
        try:
            s = int(float(df.loc["seed", col]))
        except (KeyError, ValueError):
            continue
        if s in seeds:
            rows[s] = {name: float(df.loc[key, col]) * 100 for key, name in METRICS}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def vn(x, sign=False):
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu trừ '−'."""
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return s.replace(".", ",").replace("-", "−")


def report(dataset, seeds, overrides=None, last_epoch=False, variant=None, tag="", select_by_rpa=False):
    per_seed = collect(dataset, seeds)
    missing = [s for s in seeds if s not in per_seed.index]
    if per_seed.empty:
        print("Chưa có kết quả nào để tổng hợp.")
        return
    n = len(per_seed)
    seed_label = f"seed {min(per_seed.index)}–{max(per_seed.index)}" if not missing else \
        f"{n} seed: {', '.join(map(str, per_seed.index))}"
    paper = PAPER_VARIANTS.get(dataset, {}).get(variant, {}) if variant else PAPER.get(dataset, {})

    title = f"# {variant or METHOD} trên {dataset}: {n} seed"
    if overrides:
        title += "  (ghi đè config: " + ", ".join(f"{k} = {v}" for k, v in overrides.items()) + ")"
    if last_epoch:
        title += "  (checkpoint: epoch cuối)"
    if select_by_rpa:
        title += "  (checkpoint: RPA F1 cao nhất trên val, val lấy từ tập test)"
    lines = [title, "",
             f"| Chỉ số | Paper | Kết quả ({seed_label}) | Chênh lệch trung bình |",
             "|---|---:|---:|---:|"]
    ascii_rows = []
    for _, name in METRICS:
        v = per_seed[name].values
        mean = v.mean()
        std = v.std(ddof=1) if n > 1 else float("nan")
        ours = f"{vn(mean)} ± {vn(std)}%" if n > 1 else f"{vn(mean)}%"
        ours_a = f"{mean:.2f} +/- {std:.2f}%" if n > 1 else f"{mean:.2f}%"
        if name in paper:
            pm, ps = paper[name]
            p_txt, d_txt = f"{vn(pm)} ± {vn(ps)}%", f"{vn(mean - pm, sign=True)} đpt"
            p_a, d_a = f"{pm:.2f} +/- {ps:.2f}%", f"{mean - pm:+.2f} pp"
        else:
            p_txt = d_txt = p_a = d_a = "-"
        bold = "**" if name == "RPA F1" else ""
        lines.append(f"| {bold}{name}{bold} | {bold}{p_txt}{bold} | {bold}{ours}{bold} | {bold}{d_txt}{bold} |")
        ascii_rows.append((name, p_a, ours_a, d_a))

    lines += ["", "Std: độ lệch chuẩn mẫu (ddof=1). đpt: điểm phần trăm.", "",
              "## Từng seed (%)", "",
              "| Seed | " + " | ".join(name for _, name in METRICS) + " |",
              "|---:|" + "---:|" * len(METRICS)]
    for s, r in per_seed.iterrows():
        lines.append(f"| {s} | " + " | ".join(vn(r[name]) for _, name in METRICS) + " |")
    if missing:
        lines += ["", f"Chưa có kết quả cho seed: {', '.join(map(str, missing))}"]

    md_path = os.path.join("results", f"{METHOD}_{dataset}_seeds_report{tag}.md")
    csv_path = os.path.join("results", f"{METHOD}_{dataset}_seeds_report{tag}.csv")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    per_seed.round(5).to_csv(csv_path, index_label="seed")

    # In ra console bằng ASCII để không lỗi bảng mã trên Windows
    print(f"\n{METHOD} on {dataset}: {n} seeds {list(per_seed.index)}")
    print(f"{'Metric':<16}{'Paper':>18}{'Ours':>20}{'Diff':>12}")
    for name, p, o, d in ascii_rows:
        print(f"{name:<16}{p:>18}{o:>20}{d:>12}")
    print("\nPer seed (%):")
    print(per_seed.round(2).to_string())
    if missing:
        print(f"\nMissing seeds: {missing}")
    print(f"\nSaved: {md_path}\n       {csv_path}")


def main():
    # Console Windows (cp1252) không in được ký tự như '█' của tqdm: thay bằng '?' thay vì crash
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="SWaT")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="chạy lại cả seed đã có kết quả")
    ap.add_argument("--report-only", action="store_true", help="chỉ tổng hợp, không chạy")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="ghi đè thuộc tính Config trong bộ nhớ, ví dụ --set weight=5e-4 (không sửa file config)")
    ap.add_argument("--workdir", default=None,
                    help="thư mục chứa results/ và logs/ của lần chạy này (tách khỏi kết quả chính)")
    ap.add_argument("--last-epoch", action="store_true",
                    help="dùng model của epoch cuối thay vì epoch có Valid loss thấp nhất (không sửa trainer)")
    ap.add_argument("--select-by-rpa", action="store_true",
                    help="thí nghiệm A: chọn checkpoint theo RPA F1 trên val thay vì Valid loss (không sửa trainer)")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                    help="biến thể ablation của paper (dùng hàm có sẵn trong generate_negative.py)")
    ap.add_argument("--report-tag", default="", help="hậu tố tên file báo cáo, ví dụ _seed10-19")
    args = ap.parse_args()

    import ast
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            overrides[k.strip()] = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            overrides[k.strip()] = v.strip()
    if args.select_by_rpa and args.last_epoch:
        ap.error("--select-by-rpa và --last-epoch là hai cách chọn checkpoint khác nhau, chỉ dùng một")
    if (overrides or args.last_epoch or args.variant or args.select_by_rpa) and not args.workdir:
        ap.error("--set / --last-epoch / --variant / --select-by-rpa cần đi kèm --workdir để không ghi đè kết quả chính")
    if args.workdir:
        os.makedirs(args.workdir, exist_ok=True)
        os.chdir(args.workdir)
        prepare_workdir(args.dataset)
        print(f"workdir: {os.getcwd()} | overrides: {overrides}")

    failed = []
    if not args.report_only:
        for seed in args.seeds:
            if os.path.exists(run_info_path(args.dataset, seed)) and not args.force:
                print(f"seed {seed}: already has results ({run_info_path(args.dataset, seed)}), skip")
                continue
            code = run_one(args.dataset, seed, args.device, overrides, args.last_epoch, args.variant,
                           args.select_by_rpa)
            if code != 0:
                print(f"!! seed {seed} failed (exit code {code}), see log")
                failed.append(seed)
    report(args.dataset, args.seeds, overrides, args.last_epoch, args.variant, args.report_tag,
           args.select_by_rpa)
    if failed:
        print(f"\nFailed seeds: {failed}")


if __name__ == "__main__":
    main()
