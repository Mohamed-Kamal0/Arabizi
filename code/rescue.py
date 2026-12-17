"""Continue saved Kaggle weights and compare packed decoding in every round."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import zipfile

from formats import read_csv, valid, save
from run import average, decode, decode_jobs, finish, start, stop

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE/"manifest.json").read_text())
KINDS = ("rare", "matched")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(file, obj):
    partial = file.with_suffix(".json.part")
    partial.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(partial, file)


def atomic_copy(src, dst):
    temp = dst.with_suffix(dst.suffix+".part")
    shutil.copyfile(src, temp)
    os.replace(temp, dst)


def stage_files(root, work):
    """Accept either Kaggle's expanded dataset or the original zip. Use pinned file hashes."""
    found = sorted(root.rglob("franco10_manifest.json"))
    archive = None
    if found:
        source = found[0].parent
    else:
        choices = sorted(root.rglob("franco_resume10*.zip"))
        if not choices:
            raise FileNotFoundError("Attach the private franco_resume10.zip dataset.")
        archive = zipfile.ZipFile(choices[0])
        member = next(n for n in archive.namelist() if n.split("/")[-1] == "franco10_manifest.json")
        prefix = member[:-len("franco10_manifest.json")]
    try:
        for filename, checksum in EXPECTED["files"].items():
            src = archive.open(prefix+filename) if archive else (source/filename).open("rb")
            dst = work/filename
            with src, dst.open("wb") as f:
                shutil.copyfileobj(src, f, length=4*1024*1024)
            if digest(dst) != checksum:
                raise ValueError(f"{filename} has changed. Attach the original recovery ZIP.")
    finally:
        if archive:
            archive.close()
    print("Input checks passed.", EXPECTED["cache"], flush=True)


def valid_csv(file, ids):
    values = read_csv(file, "Egyptian")
    if list(values) != list(ids) or not all(map(valid, values.values())):
        raise ValueError(f"Invalid submission: {file}")
    return values


def progressive_decode(work, out, gpus, tag, weights, pack, test, ids, old, until, tiny=False):
    """Never publish partial predictions. The explicitly named live file fills pending IDs from old."""
    from decode import gather
    jobs, paths = decode_jobs(work, gpus, tag, weights, test, pack, until, beam=3, block=2 if tiny else 224)
    seen = 0
    previous_sizes = None
    try:
        while True:
            running = any(p.poll() is None for p in jobs)
            sizes = tuple(p.stat().st_size if p.exists() else 0 for p in paths)
            if not running or sizes != previous_sizes:
                previous_sizes = sizes
                try:
                    predictions, _, _, _ = gather(paths)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if not running:
                        raise
                    time.sleep(.4)
                    previous_sizes = None
                    continue
                if len(predictions) > seen:
                    if not predictions.keys() <= test.keys() or not all(map(valid, predictions.values())):
                        raise ValueError("Invalid model output")
                    seen = len(predictions)
                    if seen < len(test):
                        save(out/"submission_live.csv", ids, old | predictions, "indic")
                        print(f"LIVE {tag}: {seen}/{len(test)} updated. Other IDs retain prior predictions.", flush=True)
            if not running or time.time() > until:
                break
            time.sleep(.7)
    finally:
        stop(jobs)
    result, _, _, _ = gather(paths)
    if result.keys() != test.keys():
        print(f"Stopped at {len(result)}/{len(test)}. Previous full submission retained.", flush=True)
        return None
    return result


def export_model(src, dst, info):
    import torch
    p = torch.load(src, map_location="cpu", weights_only=True)
    p["decoding_config"] = dict(beam_size=3, pack_context=info["packed"], max_chunk_chars=240,
                                length_penalty=0.6, phonetic_rerank_weight=0.0,
                                context_rescore=False, arabic_only_output=True, copy_arabic_lines_default=False)
    p["competition"] = dict(digits="indic", dev=info)
    temp = dst.with_suffix(".pt.part")
    torch.save(p, temp)
    os.replace(temp, dst)


def run10(inputs, output, started, until, *, resume=None, smoke=False, continue_fit=True, force_devices=None, allow_recovery=True):
    import torch
    from decode import score
    torch.set_num_threads(1)
    inputs, out = Path(inputs).resolve(), Path(output).resolve()
    gpus = min(torch.cuda.device_count(), 2)
    if smoke:
        gpus = force_devices or max(1, gpus)
    elif gpus < 1:
        raise RuntimeError("Select a GPU. T4 x2 is preferred.")
    elif force_devices is not None:
        raise ValueError("Device override is reserved for testing.")
    print(f"Using {gpus} workers. Remaining budget {(until-time.time())/60:.1f} minutes.", flush=True)
    if until < time.time()+90:
        raise ValueError("Time limit reached. No job started.")
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="franco10_"))
    stage_files(inputs, work)
    test = read_csv(work/"test.csv", "Franco")
    ids = list(read_csv(work/"sample_submission.csv", "Egyptian", template=True))
    assert len(ids) == 5668 and list(test) == ids
    prior = valid_csv(work/"stage2_indic.csv", ids)
    dev = json.loads((work/"dev.json").read_text(encoding="utf8"))[:224]
    assert sum(len(t) for k,s,t in dev) == EXPECTED["baseline"]["chars"] == 302376
    if smoke:
        ids = ids[:4]
        test = {k:test[k][:53] for k in ids}
        prior = {k:prior[k][:42] for k in ids}
        dev = [(k,s[:52],t[:44]) for k,s,t in dev[:4]]
    dev_x = {k:s for k,s,t in dev}
    state = dict(schema=10, checkpoint_steps=EXPECTED["origin"], base=EXPECTED["baseline"],
                 best="stage2_indic", best_CER=EXPECTED["baseline"]["CER"], rounds=[],
                 predictions=len(ids), digit_mode="indic", training_cache=EXPECTED["cache"])
    parents = {kind:work/(kind+".pt") for kind in KINDS}
    resume_path = Path(resume) if resume else None
    if resume_path is None and (out/"franco10_state.json").exists():
        resume_path = out
    if resume_path is None:
        roots = sorted({p.parent for p in inputs.rglob("franco10_state.json")})
        if len(roots) > 1:
            raise ValueError("Set RESUME_DIR to the latest Notebook 10 output.")
        if roots:
            resume_path = roots[0]
    if resume_path is None:
        if not allow_recovery:
            raise FileNotFoundError("Attach the prior output containing franco10_state.json to resume.")
        print("NO SAVED OUTPUT FOUND. Repeating recovery from the original pair, including packed mean.", flush=True)
    if resume_path:
        state = json.loads((resume_path/"franco10_state.json").read_text(encoding="utf8"))
        assert state["schema"]==10 and state["predictions"]==len(ids)
        prior = valid_csv(resume_path/"submission.csv", ids)
        if digest(resume_path/"submission.csv") != state["submission_sha256"]:
            raise ValueError("Previous CSV and state do not match.")
        for name in ("rare_current.pt", "matched_current.pt", "best_model.pt", "best_recovered.pt",
                     "submission_recovered.csv"):
            p = resume_path/name
            if p.is_file() and p.resolve() != (out/name).resolve():
                atomic_copy(p,out/name)
        if state.get("best_recovered") and not (out/"submission_recovered.csv").is_file():
            if state["best_recovered"] == state["best"]:
                atomic_copy(resume_path/"submission.csv", out/"submission_recovered.csv")
            else:
                state.pop("best_recovered_CER",None)
                state["recovery_complete"] = False
        for kind in KINDS:
            file = out/f"{kind}_current.pt"
            if file.is_file():
                parents[kind] = file
        print("Continuing saved Notebook 10 output", resume_path, flush=True)
    else:
        for kind, path in parents.items():
            print(kind, "recovered step", EXPECTED["origin"][kind]["step"], flush=True)
    for kind, path in parents.items():
        print("Starting weights",kind,path.name,flush=True)
    print("Incumbent", state["best"], "validation CER", state["best_CER"],flush=True)
    save(out/"submission.csv", ids, prior, "indic")
    atomic_copy(out/"submission.csv", out/"submission_at_start.csv")
    print("BACKUP READY: submission.csv", flush=True)

    def record():
        state["submission_sha256"] = digest(out/"submission.csv")
        state["elapsed_seconds"] = round(time.time()-started,2)
        atomic_json(out/"scores.json",state)
        atomic_json(out/"franco10_state.json",state)

    record()
    previous_workers = state.get("devices",2)
    estimate = max(650*2/gpus, float(state.get("pass_seconds",859))*previous_workers/gpus)
    single_eval = max(30*2/gpus, float(state.get("eval_seconds",42))*previous_workers/gpus)
    state.update(devices=gpus,pass_seconds=estimate,eval_seconds=single_eval)
    if smoke:
        estimate, single_eval = 10., 10.
    rounds = len(state["rounds"])
    need_recovery = not state.get("recovery_complete",False)
    performed = 0

    while time.time() < until-30:
        is_initial = need_recovery
        if not is_initial:
            if not continue_fit:
                break
            remaining = until-time.time()
            # Reserve a complete pass and time for packed and sentence-based validation.
            available = remaining - 1.22*estimate - 5.0*single_eval - 110
            if available < 180 and not smoke:
                print("No room for another training and prediction cycle. Keeping the last complete file.")
                break
            allowance = 130 if smoke else min(1800, available)
            fit_end = min(until-60, time.time()+allowance)
            stage = out/f"training_{rounds:02d}"
            stage.mkdir(exist_ok=True)
            selected_kinds = list(KINDS)[:gpus]
            print("Warm restart from saved weights with fresh AdamW state.",
                  f"Budget {allowance/60:.1f} minutes.", flush=True)
            procs = [start(work,i,f"fit_{rounds}_{kind}",task="train",kind=kind,ckpt=str(parents[kind]),
                           out=str(stage),until=fit_end,smoke=smoke) for i,kind in enumerate(selected_kinds)]
            status = finish(procs, min(fit_end+20, until-30))
            updated = 0
            for kind,code in zip(selected_kinds,status):
                if code:
                    print(kind,"worker exit",code)
                new = stage/(kind+".pt")
                if new.is_file() and new.stat().st_mtime >= started-2:
                    p = out/f"{kind}_current.pt"
                    atomic_copy(new, p)
                    parents[kind]=p
                    updated+=1
            if not updated:
                print("No new checkpoints. Retaining previous submission.")
                break
        round_tag = f"r{rounds:02d}"
        soup = work/(round_tag+"_mean.pt")
        average([parents["matched"],parents["rare"]], soup)
        models = dict(parents, mean=soup)
        # Commit one winner per validation round, with the same panel and beam width throughout.
        trials = [("mean",True), ("rare",False), ("matched",False), ("mean",False)]
        if not is_initial:
            trials.extend([("rare",True), ("matched",True)])
        if smoke:
            trials = [("mean",True), ("rare",False)]
        res, options = {}, {}
        print("Validation round",round_tag,flush=True)
        for name, packed in trials:
            if res and not smoke and until-time.time() < 1.17*estimate + 1.3*single_eval + 85:
                break
            label = f"{round_tag}_{name}"+("_packed" if packed else "")
            t0 = time.time()
            hyp,_,rate,_ = decode(work,gpus,label,models[name],dev_x,packed,until-35)
            if hyp.keys()!=dev_x.keys():
                print("Skipping incomplete validation",label)
                continue
            duration = time.time()-t0
            if not smoke:
                single_eval = .65*single_eval+.35*duration
            values = score(dev,hyp,"indic")
            values.update(packed=packed, checkpoint=name, time=round(duration,2))
            res[label]=values
            options[label]=(models[name],packed,rate)
            print(f"{label} CER {values['CER']:.6f}, errors {values['edits']}",flush=True)
        if not res:
            print("No valid candidates. Keeping prior submission.")
            break
        top=min(res,key=lambda key:res[key]["edits"])
        chosen=res[top]
        ckpt, packed, rate=options[top]
        entry = dict(round=round_tag, candidates=res, winner=top, completed=False)
        state["rounds"].append(entry)
        rounds+=1
        state["eval_seconds"]=round(single_eval,2)
        new_best = chosen["CER"] < state["best_CER"]
        improves_recovered = chosen["CER"] < state.get("best_recovered_CER",math.inf)
        record()
        print("Round winner",top,"previous best CER",state["best_CER"], flush=True)
        if new_best or improves_recovered or smoke:
            export_model(ckpt,out/"pending_best.pt",chosen)
            print("Generating a full CSV for",top,flush=True)
            t0 = time.time()
            proposal = progressive_decode(work,out,gpus,top+"_test",ckpt,packed,test,ids,prior,until-25,smoke)
            if proposal is None:
                entry["interrupted"]=True
                record()
                break
            path=out/f"submission_{top}.csv"
            save(path,ids,proposal,"indic")
            complete = valid_csv(path,ids)
            atomic_copy(path,out/"submission_live.csv")
            entry.update(file=path.name, rows=len(complete), sha256=digest(path),
                         decode_seconds=round(time.time()-t0,2), changed=sum(complete[k]!=prior[k] for k in ids))
            if not smoke:
                estimate = max(650*2/gpus,entry["decode_seconds"])
            state["pass_seconds"]=round(estimate,2)
            if improves_recovered:
                atomic_copy(out/"pending_best.pt", out/"best_recovered.pt")
                atomic_copy(path,out/"submission_recovered.csv")
                state.update(best_recovered_CER=chosen["CER"],best_recovered=top)
            if new_best:
                # The old complete CSV remains usable all the way through the new test pass.
                atomic_copy(path,out/"submission.csv")
                atomic_copy(out/"pending_best.pt",out/"best_model.pt")
                state.update(best=top,best_CER=chosen["CER"])
                prior=complete
            else:
                print("The new result did not improve on the incumbent. Its CSV is saved separately.")
            print(f"CSV READY {path.name} ({len(complete)} rows), selected submission.csv = {state['best']}", flush=True)
        else:
            print("No CER improvement. Retaining",state["best"])
        state["recovery_complete"]=True
        entry["completed"]=True
        need_recovery=False
        performed+=1
        record()
        if smoke and (performed>=2 or not is_initial):
            break
    valid_csv(out/"submission.csv",ids)
    record()
    print(f"FINISHED {state['best']}, validation CER {state['best_CER']:.6f}. Download submission.csv.", flush=True)
    return state
