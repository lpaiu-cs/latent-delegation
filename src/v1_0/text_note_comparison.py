"""Prepare and fit the RACE-middle text-note receiver on the frozen Phase 1c IDs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.utils.io import load_config
from src.v1_0.comm_data import answer_token_ids, build_comm_examples, hinted_receiver_ids
from src.v1_0.phase1 import _load_pair

ROOT = Path("outputs/v1_0")
OUT = ROOT / "text_note_comparison"
CFG = Path("configs/v1_0/text_note_comparison.yaml")


def batches(items, size):
    """Yield contiguous minibatches."""
    for i in range(0, len(items), size):
        yield items[i:i + size]


def padded(sequences, pad, device, left=False):
    """Pad IDs and build a length-based mask."""
    width = max(map(len, sequences))
    starts = [width - len(s) if left else 0 for s in sequences]
    ids = torch.full((len(sequences), width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (s, start) in enumerate(zip(sequences, starts)):
        ids[i, start:start + len(s)] = torch.tensor(s, device=device)
        mask[i, start:start + len(s)] = 1
    return ids, mask


def main(order_seed: int | None = None, run_dir: Path = OUT):
    """Train using only train labels, select by dev NLL and score the historical 300 pairs."""
    opt = yaml.safe_load(CFG.read_text())
    cfg = load_config(opt["base"])
    run_dir.mkdir(exist_ok=True, parents=True)
    sender, rec, tok = _load_pair(cfg)
    assert all(not p.requires_grad for m in [sender, rec] for p in m.causal_lm.parameters())
    device = rec.model.embed_tokens.weight.device
    aid = answer_token_ids(tok)
    choices = torch.tensor(aid, device=device)
    def get(split, n):
        return build_comm_examples(cfg, tok, split, sample_count=n)[0]
    train, dev, test = [get(s, n) for s, n in zip(("train","dev","fresh"), (opt["train"],opt["dev"],opt["eval"]))]
    assert [e.example_id for e in train] == [s["example_id"] for s in json.loads((ROOT/"phase1c/sample_ids.json").read_text())["samples"]]
    if order_seed is not None:
        order = np.random.default_rng(order_seed).permutation(len(train))
        train = [train[i] for i in order]
        ordered_ids = [e.example_id for e in train]
        latent_ids = json.loads((run_dir.parent/"latent/sample_ids.json").read_text())["samples"]
        assert ordered_ids == [sample["example_id"] for sample in latent_ids]
        (run_dir/"train_ids.json").write_text(json.dumps(ordered_ids))
    ref = {}
    for key, directory in [("fresh","phase1c_fresh_linear")]:
        with (ROOT/directory/"per_example.csv").open(encoding="utf8", newline="") as f:
            ref[key] = {r["example_id"]:r for r in csv.DictReader(f) if r["text_note_correct"] != ""}
    assert [e.example_id for e in test] == list(ref["fresh"])
    notes = {key:r["text_note_text"] for group in ref.values() for key,r in group.items()}
    cache = OUT/"generated.jsonl"
    if cache.exists():
        for line in cache.read_text(encoding="utf8").splitlines():
            k, v = json.loads(line)
            notes[k] = v
    missing = sorted((e for e in train+dev if e.example_id not in notes),key=lambda e:len(e.note_ids))
    if order_seed is not None and missing:
        raise ValueError("Seed replication requires the complete original note cache.")
    with cache.open("a",encoding="utf8") as f, torch.no_grad():
        for i, batch in enumerate(batches(missing,opt["generation_batch"])):
            ids, mask = padded([e.note_ids for e in batch],tok.pad_token_id,device,True)
            seq = sender.causal_lm.generate(input_ids=ids,attention_mask=mask,max_new_tokens=opt["note_tokens"],do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
            for e, tokens in zip(batch, seq[:,ids.shape[1]:].tolist()):
                if tok.eos_token_id in tokens:
                    tokens = tokens[:tokens.index(tok.eos_token_id)]
                note = tok.decode(tokens,skip_special_tokens=True).split("\n",1)[0].split('"',1)[0].strip()
                notes[e.example_id]=note
                f.write(json.dumps([e.example_id,note])+"\n")
            f.flush()
            if i%10==0: print("note batches",i+1,"of",(len(missing)+opt["generation_batch"]-1)//opt["generation_batch"],flush=True)
    del sender
    torch.cuda.empty_cache()
    ids_by_key = {e.example_id:hinted_receiver_ids(tok,e,"Note from a reader of the passage: "+notes[e.example_id]+"\n\n") for e in train+dev+test}
    torch.manual_seed(opt["seed"])
    dim = cfg.raw["comm"]["phase1c"]["receiver_layer"]
    proj = torch.linalg.qr(torch.randn(rec.hidden_size,opt["width"],device=device))[0].to(torch.bfloat16)
    adapter = torch.nn.Linear(opt["width"],rec.hidden_size,device=device)
    torch.nn.init.zeros_(adapter.weight)
    torch.nn.init.zeros_(adapter.bias)
    optimizer = torch.optim.AdamW(adapter.parameters(),lr=opt["lr"],weight_decay=0.)
    def predict(batch):
        seq = [ids_by_key[e.example_id] for e in batch]
        ids, mask = padded(seq,tok.pad_token_id,device)
        with torch.no_grad():
            state = rec.run_layers(rec.prepare_from_input_ids(ids,mask),0,dim)
            x = state.hidden_states
            z = (x @ proj).float()
        positions = torch.arange(ids.shape[1], device=device)
        lengths = mask.sum(1)
        q = torch.tensor([e.q_len for e in batch],device=device)
        span = (positions>= (lengths-q)[:,None]) & mask.bool()
        changed = x + (adapter(z)*span.unsqueeze(-1)).to(x)
        h = rec.run_layers(state.with_hidden(changed),dim+1,rec.num_layers-1).hidden_states
        h = h[torch.arange(len(batch),device=device),lengths-1]
        return rec.logits_from_hidden(h).index_select(-1,choices).float()
    @torch.no_grad()
    def evaluate(examples):
        rows=[]
        for batch in batches(examples,opt["batch"]):
            lp=predict(batch).log_softmax(-1).cpu()
            for e,v in zip(batch,lp):
                rows.append(dict(example_id=e.example_id,article_id=e.article_id,correct=int(v.argmax().item()==e.gold_index),nll=-v[e.gold_index].item()))
        return rows
    def summarize(rows):
        return {k:float(np.mean([r[k] for r in rows])) for k in ("correct","nll")}
    signature=hashlib.sha256(CFG.read_bytes()+Path(__file__).read_bytes()+str(order_seed).encode()).hexdigest()
    checkpoint=run_dir/"training.pt"
    start=0
    best_file=run_dir/"selected.pt"
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location=device)
        assert ck["signature"]==signature
        adapter.load_state_dict(ck["adapter"])
        optimizer.load_state_dict(ck["optimizer"])
        start,best,history=ck["seen"],ck["best"],ck["history"]
    else:
        metrics=summarize(evaluate(dev))
        best=metrics["nll"]
        history=[dict(seen=0,**metrics)]
        torch.save(adapter.state_dict(),best_file)
    for offset in range(start,len(train),opt["eval_every"]):
        block=train[offset:offset+opt["eval_every"]]
        for step in batches(block,opt["accumulate"]):
            optimizer.zero_grad()
            for batch in batches(step,opt["batch"]):
                target=torch.tensor([e.gold_index for e in batch],device=device)
                loss=torch.nn.functional.cross_entropy(predict(batch),target,reduction="sum")/len(step)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
            optimizer.step()
        metrics=summarize(evaluate(dev))
        seen=offset+len(block)
        history.append(dict(seen=seen,**metrics))
        if metrics["nll"]<best:
            best=metrics["nll"]
            torch.save(adapter.state_dict(),best_file)
        torch.save(dict(adapter=adapter.state_dict(),optimizer=optimizer.state_dict(),seen=seen,best=best,history=history,signature=signature),run_dir/"training.tmp")
        (run_dir/"training.tmp").replace(checkpoint)
        print(history[-1],flush=True)
    adapter.load_state_dict(torch.load(best_file))
    rows=evaluate(test)
    for r in rows:
        prev=ref["fresh"][r["example_id"]]
        r.update(untrained_note=int(prev["text_note_correct"]))
        if order_seed is None:
            r["latent"] = int(prev["latent_ridge_correct"])
    with (run_dir/"per_example.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report=dict(signature=signature,dev=history,selected=min(history,key=lambda h:h["nll"]),n=len(rows),counts={k:sum(r[k] for r in rows) for k in ("correct","latent","untrained_note") if k in rows[0]})
    (run_dir/"results.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == "__main__":
    main()

