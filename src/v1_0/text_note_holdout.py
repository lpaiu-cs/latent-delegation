"""Lock an article-disjoint high-school test slice, then evaluate the selected receivers once."""
import argparse
import csv
import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from src.utils.io import load_config
from src.v1_0.comm_channel import score_choices
from src.v1_0.comm_data import answer_token_ids, build_comm_examples, encode_example, hinted_receiver_ids
from src.v1_0.phase1 import _load_pair, apply_map, run_to
from src.v1_0.text_note_comparison import CFG, OUT, ROOT


def article_key(text):
    """Hash the normalized passage, independently of its dataset identifier."""
    normalized = " ".join(unicodedata.normalize("NFKC",text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def lock(opt):
    """Choose eligible passages without scoring or selecting on answer labels."""
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b",local_files_only=True)
    rev=opt["revision"]
    previous=set()
    for split in ("train","validation","test"):
        ds=load_dataset("ehovy/race","middle",split=split,revision=rev)
        previous.update(article_key(t) for t in ds["article"])
    ds=load_dataset("ehovy/race","high",split="test",revision=rev)
    groups={}
    for i,row in enumerate(ds):
        key=article_key(row["article"])
        if key not in previous and len(encode_example(tok,row,str(i)).sender_ids)<=opt["max_length"]:
            groups.setdefault(key,[]).append(i)
    keys=sorted(groups)
    random.Random(opt["sampling_seed"]).shuffle(keys)
    selected=keys[:opt["articles"]]
    result=dict(revision=rev,eligible_articles=len(groups),selected_articles=len(selected),
                indices=[i for k in selected for i in groups[k]],hashes=selected)
    path=OUT/"high_manifest.json"
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2))
    print("locked",len(selected),len(result["indices"]),flush=True)


@torch.no_grad()
def evaluate(opt, replica: Path | None = None):
    """Run the full sender and receiver paths and store paired outcomes and synchronized times."""
    train=yaml.safe_load(CFG.read_text())
    cfg=load_config(train["base"])
    sender,rec,tok=_load_pair(cfg)
    aid=answer_token_ids(tok)
    device=rec.model.embed_tokens.weight.device
    torch.manual_seed(train["seed"])
    proj=torch.linalg.qr(torch.randn(rec.hidden_size,train["width"],device=device))[0].to(torch.bfloat16)
    adapter=torch.nn.Linear(train["width"],rec.hidden_size,device=device)
    text_dir = replica/"text" if replica is not None else OUT
    adapter.load_state_dict(torch.load(text_dir/"selected.pt"))
    ref = replica/"latent" if replica is not None else ROOT/"phase1c"
    selection=json.loads((ref/"selection_linear.json").read_text())
    maps=torch.load(ref/"maps.pt",map_location=device,weights_only=True)["maps"]
    ds=load_dataset("ehovy/race","high",split="test",revision=opt["revision"])
    manifest=json.loads((OUT/"high_manifest.json").read_text())
    examples=[encode_example(tok,ds[i],"high-test:"+str(i)) for i in manifest["indices"]]
    def finish(state,delta,q):
        hidden=state.hidden_states.clone()
        hidden[:,-q:]+=delta.to(hidden)
        state=rec.run_layers(state.with_hidden(hidden),21,rec.num_layers-1)
        return rec.logits_from_hidden(state.hidden_states[:,-1])
    def latent(e,arm):
        sel=selection[arm]
        sx=run_to(sender,e.sender_ids if arm=="ctx" else e.receiver_ids,sel["k"]).hidden_states[0,-e.q_len:]
        state=run_to(rec,e.receiver_ids,sel["j"])
        return finish(state,apply_map(sx,maps[sel["key"]]),e.q_len)
    class EndOfNote(StoppingCriteria):
        def __init__(self,start):
            self.start=start

        def __call__(self,input_ids,scores,**kwargs):
            text=tok.decode(input_ids[0,self.start:],skip_special_tokens=True)
            return torch.tensor(["\n" in text or '"' in text],device=device)

    def memo(e):
        ids=torch.tensor([e.note_ids],device=device)
        seq=sender.causal_lm.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=train["note_tokens"],do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([EndOfNote(ids.shape[1])]))
        tokens=seq[0,ids.shape[1]:].tolist()
        note=tok.decode(tokens,skip_special_tokens=True).split("\n",1)[0].split('"',1)[0].strip()
        hint=hinted_receiver_ids(tok,e,"Note from a reader of the passage: "+note+"\n\n")
        state=run_to(rec,hint,20)
        z=(state.hidden_states[:,-e.q_len:] @ proj).float()
        return finish(state,adapter(z),e.q_len),len(tokens),len(hint)-len(e.receiver_ids)
    def timed(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        out=fn()
        torch.cuda.synchronize()
        return out,time.perf_counter()-start,torch.cuda.max_memory_allocated()
    if replica is not None:
        middle = build_comm_examples(cfg,tok,"fresh",sample_count=train["eval"])[0]
        with (text_dir/"per_example.csv").open(newline="") as f:
            text_rows = list(csv.DictReader(f))
        assert [e.example_id for e in middle] == [r["example_id"] for r in text_rows]
        with (replica/"middle_rows.jsonl").open("w") as f:
            for e, r in zip(middle,text_rows):
                assert e.article_id == r["article_id"]
                hit,nll = score_choices(latent(e,"ctx"),aid,e.gold_index)
                f.write(json.dumps(dict(example_id=e.example_id,article_id=e.article_id,
                        latent=int(hit),latent_nll=nll,text=int(r["correct"]),text_nll=float(r["nll"])))+"\n")
    history_path=(replica if replica is not None else OUT)/"high_rows.jsonl"
    rows=[json.loads(s) for s in history_path.read_text().splitlines()] if history_path.exists() else []
    assert [r["example_id"] for r in rows]==[e.example_id for e in examples[:len(rows)]]
    memo(examples[0])
    latent(examples[0],"ctx")
    with history_path.open("a") as f:
        for i in range(len(rows),len(examples)):
            e=examples[i]
            row=dict(example_id=e.example_id,article_id=e.article_id,message_bytes=e.q_len*sender.hidden_size*2)
            for arm in (("latent","text") if i%2==0 else ("text","latent")):
                if arm=="latent":
                    logits,dt,mem=timed(lambda:latent(e,"ctx"))
                else:
                    (logits,row["generated_tokens"],row["text_added_positions"]),dt,mem=timed(lambda:memo(e))
                correct,nll=score_choices(logits,aid,e.gold_index)
                row.update({arm:int(correct),arm+"_nll":nll,arm+"_seconds":dt,arm+"_peak":mem})
            row["latent_noctx"]=int(score_choices(latent(e,"noctx"),aid,e.gold_index)[0])
            f.write(json.dumps(row)+"\n")
            f.flush()
            rows.append(row)
            if (i+1)%100==0: print("high",i+1,flush=True)
    print("high complete",len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("lock","evaluate"))
    args=parser.parse_args()
    options=yaml.safe_load(Path("configs/v1_0/text_note_holdout.yaml").read_text())
    (lock if args.mode=="lock" else evaluate)(options)

