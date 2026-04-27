# what_am_i_training_win.py
import os
from pathlib import Path
import sqlite3

def show_db_info(db_path: str):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    print("DB:", db_path)
    print("\n[表结构] api_wifidata 列：")
    for cid, name, typ, notnull, dflt, pk in cur.execute("PRAGMA table_info(api_wifidata)"):
        print(f" - {name} ({typ})")

    print("\n[data_type 计数] 0=train, 1=val, 2=test")
    for t in (0, 1, 2):
        n, = cur.execute("SELECT COUNT(*) FROM api_wifidata WHERE data_type=?", (t,)).fetchone()
        print(f"  {t}: {n}")

    try:
        rows = cur.execute("SELECT label, COUNT(*) FROM api_wifidata GROUP BY label").fetchall()
        print("\n[label 分布]：", dict(rows))
    except Exception:
        print("\n(未发现 label 列，可能是回归任务)")

    con.close()

def main():
    # 1) 自动定位后端数据库
    DB = str(Path(__file__).resolve().parents[2] / "db.sqlite3")
    show_db_info(DB)

    # 2) 延迟导入，避免 worker 导入时执行顶层代码
    import torch
    from WiFiRSSIDataModule import WiFiRSSIDataModule
    from WiFiRSSICNNModel  import WiFiRSSICNNModel

    # 3) 准备 DataModule（保持与你训练相近：num_workers>0）
    dm = WiFiRSSIDataModule(batch_size=4, num_workers=2, db_path=DB)
    dm.setup()

    # 4) 取一个 batch 看形状
    train_loader = dm.train_dataloader()
    xb, yb = next(iter(train_loader))
    print("\n[Batch 信息]")
    print("X shape:", tuple(xb.shape), "dtype:", xb.dtype)
    print("y shape:", tuple(yb.shape), "dtype:", yb.dtype)

    # 5) 前向跑一次模型，看看输出
    model = WiFiRSSICNNModel(output_size=2, learning_rate=1e-3)
    model.eval()
    with torch.no_grad():
        out = model(xb[:2])

    print("model output shape:", tuple(out.shape), "dtype:", out.dtype)
    print("first output row:", out[0].detach().cpu().numpy())

    # 6) 粗判任务类型
    print("\n[判定]")
    if torch.is_floating_point(yb):
        dim = yb.shape[-1] if yb.ndim > 1 else 1
        print(f"推断为【回归】任务，目标维度={dim}（常见损失：MSE 或 SmoothL1）。")
    else:
        n_cls = int(yb.max().item()) + 1
        print(f"推断为【分类】任务，共 {n_cls} 类（常见损失：CrossEntropyLoss）。")

if __name__ == "__main__":
    # Windows 下开启子进程必须放在这下面
    import multiprocessing as mp
    mp.freeze_support()
    try:
        import torch.multiprocessing as tmp
        tmp.set_start_method("spawn", force=True)
    except Exception:
        pass
    main()
