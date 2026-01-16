# ocr_batch.py
import os, glob, cv2, json, time, multiprocessing as mp

# ---------- top-level worker & feeder (picklable) ----------

def feeder(paths, in_q, num_gpus):
    for p in paths:
        in_q.put(p)
    # one poison pill per worker
    for _ in range(num_gpus):
        in_q.put(None)

def gpu_worker(gpu_id, in_q, out_q, args):
    # set env BEFORE importing paddle
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["FLAGS_selected_gpus"] = "0"   # index 0 inside the mask
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import paddle
    from paddleocr import PaddleOCR
    import numpy as np

    paddle.device.set_device("gpu:0")

    ocr = PaddleOCR(
        use_gpu=True,
        use_tensorrt=args.get("use_tensorrt", False),  # start False; enable after stable
        precision=args.get("precision", "fp16"),
        lang=args.get("lang", "en"),
        use_textline_orientation=args.get("use_textline_orientation", True),
        rec_batch_num=args.get("rec_batch_num", 64),
        det_limit_side_len=args.get("det_limit_side_len", 1536),
        det_limit_type="max",
        drop_score=args.get("drop_score", 0.5),
        show_log=False,
    )

    # warmup
    for _ in range(3):
        dummy = (np.random.rand(64, 64, 3) * 255).astype("uint8")
        _ = ocr.ocr(dummy, cls=True)

    while True:
        path = in_q.get()
        if path is None:
            break
        img = cv2.imread(path)
        res = ocr.ocr(img, cls=True)
        texts = []
        if res and res[0]:
            for line in res[0]:
                texts.append(line[1][0])
        out_q.put((path, texts))

    out_q.put(("__FIN__", gpu_id))

# ---------- orchestration ----------

def run_multigpu(image_dir, num_gpus=2, args=None):
    args = args or {}

    # collect paths (convert to str for pickling safety)
    paths = sorted(
        str(p) for p in glob.glob(os.path.join(image_dir, "**", "*.*"), recursive=True)
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )

    # use a spawn context for everything (queues, processes)
    ctx = mp.get_context("spawn")
    in_q  = ctx.Queue(maxsize=8 * num_gpus)
    out_q = ctx.Queue(maxsize=16 * num_gpus)

    # start feeder
    feeder_p = ctx.Process(target=feeder, args=(paths, in_q, num_gpus))
    feeder_p.start()

    # start GPU workers
    workers = []
    for gid in range(num_gpus):
        p = ctx.Process(target=gpu_worker, args=(gid, in_q, out_q, args))
        p.start()
        workers.append(p)

    # drain outputs
    finished = 0
    t0 = time.time()
    results = {}
    while finished < num_gpus:
        item = out_q.get()
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__FIN__":
            finished += 1
            continue
        path, texts = item
        # simple filter example
        filtered = [t.lower().strip() for t in texts if len(t.strip()) >= 2]
        results[path] = filtered

    feeder_p.join()
    for p in workers:
        p.join()

    dt = time.time() - t0
    print(f"Processed {len(results)} images in {dt:.2f}s "
          f"(~{len(results)/(dt+1e-6):.1f} imgs/s)")

    return results

# ---------- main ----------

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # ensure spawn on Linux

    results = run_multigpu(
        "/home/hlmquan/beer/data/global/all_images",
        num_gpus=2,
        args=dict(
            use_tensorrt=False,   # set True after confirming stability
            precision="fp16",
            rec_batch_num=64,
            det_limit_side_len=1536,
            use_textline_orientation=True,
            drop_score=0.5,
            lang="en",
        )
    )

    with open("ocr_results.jsonl", "w") as f:
        for p, texts in results.items():
            f.write(json.dumps({"path": p, "texts": texts}, ensure_ascii=False) + "\n")
