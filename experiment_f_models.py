"""F1 boundary comparison and F2 joint action/price correction."""
import bisect
from collections import Counter
from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import BertConfig, BertModel, get_linear_schedule_with_warmup

import experiment_bd as bd
import experiment_c as ec
import experiment_f as f
import rubert_common as rc
import rubert_reranker as rr

LENGTH = 512
SEED = 42
LR = 2e-5
WEIGHTS = {"F21":(1.,1.,1.,1.), "F22":(1.,3.,3.,3.)}


def rubert_path(offline):
    """Use a directory to avoid even optional Hub requests on the server."""
    from huggingface_hub import snapshot_download
    if not offline:
        return rc.BASE
    return snapshot_download(repo_id=rc.BASE, revision=rc.REVISION, local_files_only=True)


def overlaps(r, a, b):
    return a != b and any(i == j and max(x, u) < min(y, v)
                          for i, x, y in r["pos"][a] for j, u, v in r["pos"][b])


def pairs(r, training):
    """Real neighbouring spans only. No target-dependent selection at inference."""
    if not training:
        a = r["base"]
        return [(a,b) for b in range(1,len(r["pool"])) if a and overlaps(r,a,b)]
    anchors = list(dict.fromkeys([*r["votes"], *r["qa"], *r["parser"]]))
    # One different pair per chat, including difficult examples with neither answer.
    valid = [(a,b) for a,b in itertools.combinations(anchors,2) if a and b and overlaps(r,a,b)]
    if not valid:
        return []
    gold = r["target"]
    def rank(pair):
        a,b = pair
        return (gold not in (r["pool"][a], r["pool"][b]),
                not any(j in r["votes"] for j in pair),
                not any(j in r["parser"] for j in pair))
    a,b = min(valid,key=rank)
    if (gold not in (r["pool"][a],r["pool"][b]) and
            not any(i in r["votes"] or i in r["parser"] for i in (a,b))):
        return []
    return [(a,b),(b,a)]


@dataclass
class Encoded:
    row: dict
    ids: list
    # (option prefix, first and last token of the buyer's span)
    slots: list
    options: tuple
    gold: int


def compress(ids, spans, limit, sep):
    """Keep the endpoints of every option and local context even in very long chats."""
    if len(ids) <= limit:
        return ids, spans
    anchors = {i for ab in spans for i in ab}
    if not anchors:
        return ids[:limit], spans
    if 2*len(anchors) > limit:
        raise ValueError("Слишком много отдельных границ")
    left, right = 0, limit
    while left < right:
        radius = (left+right+1)//2
        keep = {j for i in anchors for j in range(max(0,i-radius), min(len(ids),i+radius+1))}
        if len(keep)+sum(i-1 not in keep for i in keep)-1 <= limit:
            left = radius
        else:
            right = radius-1
    keep = sorted({j for i in anchors for j in range(max(0,i-left),min(len(ids),i+left+1))})
    offsets, out = {}, []
    for i in keep:
        if out and i-1 not in offsets:
            out.append(sep)
        offsets[i] = len(out)
        out.append(ids[i])
    return out, [(offsets[a], offsets[b]) for a,b in spans]


def encode(r, tok, options):
    text, buyers = rc.serialize(r)
    raw = tok(text,return_offsets_mapping=True, add_special_tokens=False, verbose=False)
    starts = [a for a,_ in raw["offset_mapping"]]
    ends = [b for _,b in raw["offset_mapping"]]
    spans = []
    for j in options:
        pos = r["pos"][j][0]
        if len(options)==2:
            other = options[0] if j==options[1] else options[1]
            pos = next((p for p in r["pos"][j] if any(p[0]==i and max(p[1],a)<min(p[2],b)
                                                   for i,a,b in r["pos"][other])), pos)
        i,a,b = pos
        start = buyers[i][0]+a
        end = buyers[i][0]+b
        if text[start:end] != r["pool"][j]:
            raise ValueError(r["chat_id"])
        left = bisect.bisect_right(ends,start)
        right = bisect.bisect_left(starts,end)-1
        if not (0 <= left <= right < len(starts)):
            raise ValueError(f"Пустой токен {r['chat_id']} {j}")
        spans.append((left,right))
    price_id, _, null_id = tok.convert_tokens_to_ids(rr.MARKERS)
    # The prefix binds the literal spelling to each candidate, even for nested spans.
    head = [tok.cls_token_id]+tok.encode(r["vertical"],add_special_tokens=False)+[tok.sep_token_id,null_id]
    slots = [(len(head)-1,)*3]
    marks = []
    if options:
        cap = min(24, max(2, 200//len(options)-1))
        for p in tok([r["pool"][j] for j in options],add_special_tokens=False,verbose=False)["input_ids"]:
            marks.append(len(head))
            head += [price_id] + (p if len(p)<=cap else p[:cap//2]+p[-(cap-cap//2):])
    head.append(tok.sep_token_id)
    body, spans = compress(raw["input_ids"], spans, LENGTH-len(head)-1, tok.sep_token_id)
    slots.extend((m, len(head)+a, len(head)+b) for m,(a,b) in zip(marks,spans,strict=True))
    ids = head+body+[tok.sep_token_id]
    assert len(ids)<=LENGTH
    target = r.get("target")
    gold = r["pool"].index(target) if target in r["pool"] else -1
    return Encoded(r, ids, slots, options, gold)


def prepare(rows, tok, pair, training):
    data = []
    for r in tqdm(rows, desc="Пары F1" if pair else "Диалоги F2"):
        options = pairs(r, training) if pair else [tuple(range(1, len(r["pool"])))]
        for opt in options:
            data.append(encode(r,tok,opt))
    return data


def current(r, epoch):
    if r["split"] != "train":
        return r["base"]
    return r["votes"][r["order"][epoch-1]]


def batch_input(batch, epoch, pair, device, pad):
    b = len(batch)
    length = max(len(x.ids) for x in batch)
    count = max(len(x.slots) for x in batch)
    ids = np.full((b,length),pad,dtype=np.int64)
    types = np.zeros_like(ids)
    mask = np.zeros_like(ids)
    slots = np.zeros((b,count,3),dtype=np.int64)
    valid = np.zeros((b,count),dtype=bool)
    olds = []
    for i,x in enumerate(batch):
        ids[i,:len(x.ids)] = x.ids
        mask[i,:len(x.ids)] = 1
        slots[i,:len(x.slots)] = x.slots
        valid[i,:len(x.slots)] = True
        old = 0 if pair else current(x.row,epoch)
        olds.append(old)
        if not pair:
            m,a,z = x.slots[old]
            types[i,m] = 1
            if old:
                types[i,a:z+1] = 1
    args = [torch.as_tensor(a,device=device) for a in (ids,types,mask,slots,valid)]
    return (*args, olds)


class Corrector(nn.Module):
    def __init__(self, encoder, vocab_size, pair):
        super().__init__()
        self.encoder = encoder
        if encoder.get_input_embeddings().num_embeddings < vocab_size:
            encoder.resize_token_embeddings(vocab_size,mean_resizing=False)
        self.pair = pair
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(.1)
        if pair:
            self.head = nn.Linear(h,3)
        else:
            self.head = nn.Linear(h*2,4)
            self.choose = nn.Sequential(nn.Linear(h*3,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))

    def forward(self,batch,epoch):
        device = next(self.parameters()).device
        ids,typ,mask,slots,valid,olds = batch_input(batch,epoch,self.pair,device,self.encoder.config.pad_token_id or 0)
        h = self.encoder(input_ids=ids,token_type_ids=typ,attention_mask=mask).last_hidden_state
        if self.pair:
            return self.head(self.drop(h[:,0])).float(), None
        index = torch.arange(len(batch),device=device)
        states = h[index[:,None,None],slots]
        selected = states[index,torch.as_tensor(olds,device=device),0]
        actions = self.head(self.drop(torch.cat((h[:,0],selected),dim=-1))).float()
        candidates = self.choose(states.flatten(-2)).squeeze(-1).float()
        valid[:,0] = False
        return actions, candidates.masked_fill(~valid,-1.e4)


def loss(net, batch, epoch, name):
    actions,candidates = net(batch,epoch)
    if name == "F1":
        labels = [x.options.index(x.gold) if x.gold in x.options else 2 for x in batch]
        return F.cross_entropy(actions,actions.new_tensor(labels,dtype=torch.long))
    labels = [f.action(x.row["pool"][current(x.row,epoch)],x.row["target"]) for x in batch]
    act = F.cross_entropy(actions,actions.new_tensor(labels,dtype=torch.long),
                          weight=actions.new_tensor(WEIGHTS[name]))
    # Unreachable targets and true NONE still supervise the action.
    indices = [i for i,x in enumerate(batch) if x.gold > 0]
    if not indices:
        return act
    target = actions.new_tensor([batch[i].gold for i in indices],dtype=torch.long)
    return act + .5*F.cross_entropy(candidates[indices],target)


@torch.inference_mode()
def predict(net, data, epoch, batch_size, keys):
    net.eval()
    out = {k:[] for k in keys}
    items = sorted(data,key=lambda x:len(x.ids))
    for j in tqdm(range(0,len(items),batch_size),desc="val + test",leave=False):
        batch = items[j:j+batch_size]
        a,c = net(batch,epoch)
        scores = c.tolist() if c is not None else None
        for i,(x,logits) in enumerate(zip(batch,a.tolist())):
            k = x.row["chat_id"]
            if net.pair:
                out[k].append([*x.options,*logits])
            else:
                out[k] = [logits,scores[i][1:len(x.slots)]]
    return out


def checkpoint(path,data):
    temp = path.with_suffix(".partial")
    torch.save(data,temp)
    temp.replace(path)


def reload_net(folder, epoch, device):
    tok = rc.tokenizer_for(folder,True)
    encoder = BertModel(BertConfig.from_json_file(str(folder/"config.json")),add_pooling_layer=False)
    net = Corrector(encoder,len(tok),bd.json_read(folder/"settings.json")["job"]=="F1")
    net.load_state_dict(torch.load(folder/f"epoch_{epoch}.pt",map_location="cpu",weights_only=True))
    return net.to(device).eval()


def fit_epoch(net, data, epoch, name, optimizer, schedule, batch_size):
    net.train()
    rng = random.Random(SEED+epoch)
    # Independent of the loss and torch RNG. Group similar lengths to avoid padding.
    ids = list(range(len(data)))
    rng.shuffle(ids)
    chunk = 256
    for i in range(0,len(ids),chunk):
        ids[i:i+chunk] = sorted(ids[i:i+chunk],key=lambda j:len(data[j].ids))
    batches = [ids[j:j+batch_size] for j in range(0,len(ids),batch_size)]
    rng.shuffle(batches)
    accum = 8//batch_size
    total = 0.
    optimizer.zero_grad(set_to_none=True)
    for i,idx in enumerate(tqdm(batches,desc=f"{name} · эпоха {epoch}")):
        size = min(accum,len(batches)-i//accum*accum)
        values = [data[j] for j in idx]
        value = loss(net,values,epoch,name)
        if not torch.isfinite(value):
            raise FloatingPointError(f"loss {name} {epoch} {i}")
        total += value.item()
        (value/size).backward()
        if (i+1)%accum==0 or i+1==len(batches):
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
    return total/len(batches)


def run(st, name, device, offline=True, predict_only=False):
    device = rc.get_device(device)
    pair, epochs = name=="F1", f.EPOCHS[name]
    folder = st.tmp/name
    settings = dict(signature=st.signature,job=name,seed=SEED,epochs=epochs,lr=LR,
                    weights=WEIGHTS.get(name),revision=rc.REVISION)
    if not predict_only and all(st.path(f"{name}_{i}").is_file() for i in range(1,epochs+1)):
        for i in range(1,epochs+1):
            st.read(f"{name}_{i}")
        print("Уже готово",name)
        return
    folder.mkdir(exist_ok=True,parents=True)
    spec = folder/"settings.json"
    if spec.exists() and bd.json_read(spec)!=dict(settings,weights=list(WEIGHTS[name]) if not pair else None):
        raise ValueError(f"Другие параметры в {folder}, измени серию")
    bs = 4 if device.type=="cuda" else 2
    if predict_only:
        if not spec.exists():
            raise FileNotFoundError(f"Нужны веса {folder}")
        tok = rc.tokenizer_for(folder,True)
        data = prepare(st.eval,tok,pair,False)
        for epoch in range(1,epochs+1):
            net = reload_net(folder,epoch,device)
            output = predict(net,data,epoch,bs*2,st.index)
            st.save(f"{name}_{epoch}",output,dict(epoch=epoch,device=str(device),replay=True))
            del net
        return
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    source = rubert_path(offline)
    print("Токенизатор и веса",source,flush=True)
    tok = rc.tokenizer_for(source,offline)
    rr.add_markers(tok)
    training = prepare(st.train,tok,pair,True)
    data = prepare(st.eval,tok,pair,False)
    print(name,"train",len(training),"val + test",len(data),flush=True)
    if not training or not data:
        raise ValueError("Нет примеров")
    ec.write_json(spec,settings)
    tok.save_pretrained(folder)
    state_path = folder/"resume.pt"
    state = torch.load(state_path,weights_only=True,map_location="cpu") if state_path.exists() else None
    if state:
        net = reload_net(folder,state["epoch"],device)
    else:
        net = Corrector(rc.encoder_for(source,offline),len(tok),pair).to(device)
        net.encoder.config.to_json_file(str(folder/"config.json"))
    optimizer = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01)
    total = math.ceil(len(training)/8)*epochs
    schedule = rc.get_linear_schedule_with_warmup(optimizer,int(total*.1),total)
    start = 1
    if state:
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type=="cuda" and state["gpu_rng"] is not None:
            torch.cuda.set_rng_state(state["gpu_rng"],device)
        start = state["epoch"]+1
        for epoch in range(1,start):
            if not st.path(f"{name}_{epoch}").exists():
                raise FileNotFoundError(f"Нет прогнозов эпохи {epoch}, используй predict")
        print("Продолжаем с эпохи",start,flush=True)
        del state
    for epoch in range(start,epochs+1):
        begin = time.monotonic()
        value = fit_epoch(net,training,epoch,name,optimizer,schedule,bs)
        bd.save_pt(folder/f"epoch_{epoch}.pt",net)
        scores = predict(net,data,epoch,bs*2,st.index)
        if epoch==1 and device.type=="cuda":
            cpu = reload_net(folder,epoch,"cpu")
            reference = predict(cpu,data[:2],epoch,2,{x.row["chat_id"] for x in data[:2]})
            sample = predict(net,data[:2],epoch,2,reference)
            for k,v in reference.items():
                for a,b in zip(v,sample[k],strict=True):
                    np.testing.assert_allclose(a,b,rtol=.01,atol=.03)
            del cpu
            print("Загрузка весов GPU на CPU проверена")
        seconds = round(time.monotonic()-begin,2)
        st.save(f"{name}_{epoch}",scores,dict(epoch=epoch,seconds=seconds,loss=value))
        checkpoint(state_path,dict(epoch=epoch,optimizer=optimizer.state_dict(),
                                   schedule=schedule.state_dict(),cpu_rng=torch.get_rng_state(),
                                   gpu_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None))
        print(f"{name} · {epoch}/{epochs} · loss {value:.5f} · {seconds:.1f} с",flush=True)
