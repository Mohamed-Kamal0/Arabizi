import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def start(work, gpu, tag, **options):
    job = work/(tag+".json")
    write_json(job, options)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = str(gpu) if visible is None else (visible.split(",")[gpu] if visible else "")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=selected, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.Popen([sys.executable, "-u", str(HERE/"run.py"), "--job", str(job)], env=env)


def stop(children):
    for p in children:
        if p.poll() is None:
            p.kill()
    for p in children:
        p.wait()


def finish(children, until):
    try:
        while any(p.poll() is None for p in children) and time.time() < until:
            time.sleep(.5)
    finally:
        stop(children)
    return [p.returncode for p in children]


def worker(job):
    cfg = json.loads(job.read_text(encoding="utf8"))
    if cfg["task"] == "train":
        from fit import train
        train(cfg["ckpt"], job.parent, Path(cfg["out"]), cfg["kind"], cfg["until"],
              max_steps=3 if cfg["smoke"] else None, tokens=600 if cfg["smoke"] else None,
              val_size=8 if cfg["smoke"] else None, initial=cfg.get("initial",False))
    else:
        from decode import predict
        predict(cfg["ckpt"], cfg["sources"], cfg["pack"], cfg["beam"], cfg["file"],
                cfg["until"], previous=cfg["old"], block=cfg["block"])


def decode_jobs(work, gpus, tag, ckpt, texts, pack, until, old=None, beam=3, block=384):
    keys = list(texts)
    paths, children = [], []
    for rank in range(min(gpus, len(keys))):
        path = work/f"{tag}_{rank}.jsonl"
        part = keys[rank::gpus]
        previous = {k: old[k] for k in part} if old is not None else None
        paths.append(path)
        children.append(start(work, rank, f"job_{tag}_{rank}", task="decode", ckpt=str(ckpt),
                              sources={k: texts[k] for k in part}, file=str(path),
                              pack=pack, beam=beam, until=until, old=previous, block=block))
    return children, paths


def decode(work, gpus, tag, ckpt, texts, pack, until, **kw):
    from decode import gather
    children, paths = decode_jobs(work, gpus, tag, ckpt, texts, pack, until, **kw)
    status = finish(children, until)
    if any(status):
        print(tag, "worker exits", status)
    return gather(paths)


def average(paths, dest):
    import torch
    from fit import checkpoint
    # All members descended from the same checkpoint without reindexing any characters.
    first = torch.load(paths[0], map_location="cpu", weights_only=True)
    weights = first["model_state_dict"]
    for count, path in enumerate(paths[1:], 2):
        other = torch.load(path, map_location="cpu", weights_only=True)
        if other["tokenizer"] != first["tokenizer"] or other["model_config"] != first["model_config"]:
            raise ValueError("Incompatible continuation")
        # Out-of-place so tied input and output weights are each averaged exactly once.
        weights = {k: v.lerp(other["model_state_dict"][k], 1/count) if v.is_floating_point() else v
                   for k, v in weights.items()}
    checkpoint(first, weights, "stage2_mean", dest, members=[p.name for p in paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    worker(parser.parse_args().job)
