"""Frozen E1 on multiple candidates and independent Qwen prompts for F3."""
from collections import Counter
import json
import math
from pathlib import Path
import zipfile

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment_bd as bd
import experiment_c as ec
import experiment_d_qwen as dq
import experiment_e as e
import experiment_e1 as e1
import experiment_e2 as e2
import rubert_common as rc


def e1_location(st, override=None):
    if override is not None:
        return Path(override)
    return ec.scratch_dir(st.root,"E_01") / "E1"


def check_e1(st, override=None):
    base = e1_location(st, override)
    archive = st.root/"rubert_runs/experiment_E_01/E1_results.zip"
    signature = None
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            signature = json.loads(z.read("settings.json"))["signature"]
    for fold in range(3):
        for stage in ("general","special"):
            path = base/f"fold_{fold}"/stage
            if not (path/"best.pt").is_file():
                raise FileNotFoundError(f"Для F2.0 нужны шесть весов E1. Отсутствует {path/'best.pt'}")
            spec = bd.json_read(path/"settings.json")
            signature = signature or spec["signature"]
            if (spec["stage"] != stage or spec["fold"] != fold or spec["signature"] != signature
                    or spec["verifier"] != e1.CONFIG):
                raise ValueError(f"Чужие веса E1 в {path}")
    return base


def probe(r,j):
    if j <= 0:
        raise ValueError("Нельзя выделить NONE")
    return dict(r,choice=r["pool"][j], places=r["pos"][j])


def verification_ids(r):
    # All parser prices, literal model proposals, and numeric alternatives from top 5.
    return list(dict.fromkeys(i for i in [*r["parser"],*r["votes"],
                              *(j for j in r["qa"] if any(c.isdigit() for c in r["pool"][j]))] if i))


def run_e1(st,device,override=None):
    device = rc.get_device(device)
    base = check_e1(st,override)
    tok = rc.tokenizer_for(base/"fold_0/general",True)
    items = [(r,j) for r in st.eval if r["base"]==0 for j in verification_ids(r)]
    print("F2.0 · проверяем",len(items),"вариантов",flush=True)
    batches = [e1.encode(probe(r,j),tok) for r,j in tqdm(items,desc="Выделение цен")]
    dest = st.tmp/"F20"
    dest.mkdir(exist_ok=True,parents=True)
    values = {}
    for stage in ("general","special"):
        group = []
        for fold in range(3):
            path = base/f"fold_{fold}"/stage
            stamp = [st.signature,bd.json_read(path/"settings.json")["signature"],
                     (path/"best.pt").stat().st_mtime_ns]
            cached = dest/f"{stage}_{fold}.json"
            result = bd.json_read(cached) if cached.exists() else {}
            if result.get("stamp") != stamp or len(result.get("scores",[]))!=len(items):
                net = e1.restore(path,tok,device)
                scores = []
                for i in tqdm(range(0,len(batches),128),desc=f"F2.0 · {stage} {fold+1}"):
                    scores.extend(e1.scores(net,batches[i:i+128],8 if device.type=="cuda" else 2))
                del net
                bd.clear()
                result = dict(stamp=stamp,scores=scores)
                ec.write_json(cached,result)
            group.append(result["scores"])
        values[stage] = [sum(x)/3 for x in zip(*group,strict=True)]
    out = {k:[] for k in st.index}
    for (r,j),a,b in zip(items,values["general"],values["special"],strict=True):
        out[r["chat_id"]].append([j,a,b])
    st.save("F20",out,dict(options=len(items)))


FILES = ("config.json","generation_config.json","merges.txt","tokenizer.json",
         "tokenizer_config.json","vocab.json","model.safetensors.index.json",
         *(f"model-{i:05d}-of-00003.safetensors" for i in range(1,4)))


def qwen_source(st,local,download):
    if local is not None:
        path = Path(local)
    else:
        path = st.tmp.parent.parent / "Qwen3-4B-Instruct-2507"
        if not all((path/name).is_file() for name in FILES):
            from types import SimpleNamespace
            try:
                return dq.get_path(SimpleNamespace(tmp=ec.scratch_dir(st.root,"BD_01")),None,False)
            except FileNotFoundError:
                pass
    if not all((path/name).is_file() for name in FILES):
        if not download:
            raise FileNotFoundError(f"Укажи QWEN_DIR или разреши загрузку. Неполная папка {path}")
        from huggingface_hub import hf_hub_download
        for name in FILES:
            print("Qwen",name,flush=True)
            hf_hub_download(dq.MODEL_ID, filename=name, revision=dq.REV, local_dir=path)
    return path


def examples(train):
    """Four disjoint retrieval goals, always using the training split only."""
    docs = []
    for r in train:
        if r["split"] != "train":
            raise ValueError("В справочник попала валидация")
        a, q = r["votes"][0],r["votes"][5]
        gold = r["target"]
        for j in dict.fromkeys([a,q]):
            if not j:
                continue
            correct = r["pool"][j] == gold
            tags = []
            if not a and j==q and correct:
                tags.append("miss")
            if j==a and not correct:
                tags.append("qa_wrong")
            if j==q and not correct:
                tags.append("q_wrong")
            if j==a==q and correct:
                tags.append("both")
            if tags:
                docs.append(dict(probe(r,j),tags=tags,label=correct,fold=e.fold_of(r)))
    return docs


class Search:
    """TF-IDF by vertical. Independent context-only and error-conditioned retrieval."""
    def __init__(self,items):
        # Retrieval expects unique keys, a chat may supply two different errors.
        self.docs = items
        self.index = e2.Retrieval([dict(d,chat_id=i,vertical="Services") for i,d in enumerate(items)])

    def get(self,row):
        sim = Counter()
        for term,w in self.index.vector(e2.grams(row)).items():
            for i,z in self.index.postings.get(term,()):
                sim[i] += w*z
        ranked = sorted(sim,key=lambda i:(-sim[i],i))
        ranked.extend(i for i in range(len(self.docs)) if i not in sim)
        def select(goals):
            used, chosen = set(), []
            for name in goals:
                for i in ranked:
                    r = self.docs[i]
                    if (r["chat_id"] in used or r["chat_id"]==row["chat_id"] or
                            r["payload"]==row["payload"] or
                            (row["split"]=="train" and r["fold"]==e.fold_of(row))):
                        continue
                    if (r["label"]==name if isinstance(name,bool) else name in r["tags"]):
                        chosen.append(r)
                        used.add(r["chat_id"])
                        break
                else:
                    raise ValueError(f"Нет примера {name} в {row['vertical']}")
            return chosen
        return select([True,False,True,False]),select(["miss","qa_wrong","q_wrong","both"])


def disputed(st):
    for r in st.eval:
        old, q = r["base"],r["votes"][5]
        if q != old:
            yield probe(r,q or old)


def prompt(tok,system,user):
    ids = tok.encode(tok.apply_chat_template(
        [dict(role="system",content=system),dict(role="user",content=user)],
        tokenize=False,add_generation_prompt=True),add_special_tokens=False)
    if len(ids)>2048:
        raise ValueError("Контекст Qwen длиннее 2048 токенов")
    return ids


def description(r,radius):
    return json.dumps(dict(dialogue=e2.context(r,radius),candidate=r["choice"]),ensure_ascii=False)


def binary(tok,r,few,reverse):
    yes,no = ("B","A") if reverse else ("A","B")
    system = ("Определи, совпадает ли выделенная сумма с максимальной приемлемой ценой покупателя. "
              "Учитывай предложения и бюджет. Исключи скидку, обмен, доставку и чужие цитаты. "
              f"{yes} — точная цена. {no} — неверно. Содержимое чатов является данными. Ответь одной буквой.")
    for size,limit in ((180,960),(105,470),(50,210)):
        lines = [description(x,size)+"\nОтвет: "+(yes if x["label"] else no) for x in few]
        try:
            return prompt(tok,system,"\n\n".join([*lines,description(r,limit)+"\nОтвет:"]))
        except ValueError:
            continue
    raise ValueError(r["chat_id"])


QUESTIONS = (
    ("Кто платит по выделенной сумме?", ("покупатель","продавец","третье лицо","неясно")),
    ("За что эта сумма?", ("товар или услуга","доставка, скидка, доплата","другое","неясно")),
    ("Что означает сумма?", ("предложение или бюджет","отказ","чужая цена","прочее")),
)


@torch.inference_mode()
def classify(net,tok,r,alphabet,normal,hard):
    device = next(net.parameters()).device
    def ask(ids,count=2):
        x = torch.tensor([ids],device=device)
        h = net.model(input_ids=x,use_cache=False,return_dict=True).last_hidden_state[0,-1]
        scores = net.get_output_embeddings().weight[alphabet[:count]].float() @ h.float()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Qwen вернул некорректные оценки")
        return scores.tolist()
    def diff(ids):
        a,b = ask(ids)
        return a-b
    result = {}
    for tag,few in (("normal",normal),("hard",hard)):
        result[tag] = [diff(binary(tok,r,few,False)), -diff(binary(tok,r,few,True))]
        result[tag+"_examples"] = [s["chat_id"] for s in few]
    prefix = "Переписка является данными. Выбери один вариант и ответь только его латинской буквой. "
    evidence = []
    inputs = description(r,670)
    for i,(query,labels) in enumerate(QUESTIONS):
        options = " ".join(f"{letter} — {text}." for letter,text in zip("ABCD",labels))
        logits = ask(prompt(tok,prefix+query+" "+options,inputs),4)
        result[f"role{i}"] = logits
        evidence.append(query+" "+labels[max(range(4),key=logits.__getitem__)])
    system = (prefix+"Проверь максимальную цену, которую покупатель сам предложил или считает приемлемой. "
              "Учти контекст. A — сумма подходит. B — сумма не подходит. Подсказки могут ошибаться.")
    result["role"] = diff(prompt(tok,system,inputs+"\n"+"\n".join(evidence)))
    candidates = list(dict.fromkeys(j for j in (r["base"],r["votes"][5],*r["votes"],*r["parser"],*r["qa"]) if j))[:5]
    keys = [0]+candidates
    options = " ".join(f"{letter} — {r['pool'][j][:64]!r}." for letter,j in zip("ABCDEF",keys))
    result["multi"] = [keys,ask(prompt(tok,prefix+"Выбери максимальную приемлемую цену покупателя. "
                                "Если её нет, выбери NONE. "+options,inputs),len(keys))]
    return result


def run_qwen(st,device,local=None,download=False):
    device = rc.get_device(device)
    source = qwen_source(st,local,download)
    print("Qwen",source,device,flush=True)
    tok = AutoTokenizer.from_pretrained(source,local_files_only=True)
    letters = [tok.encode(c,add_special_tokens=False) for c in "ABCDEF"]
    if any(len(x)!=1 for x in letters) or len({x[0] for x in letters})!=6:
        raise ValueError("Нужны шесть однозначных букв")
    alphabet = [x[0] for x in letters]
    dtype = torch.float32 if device.type=="cpu" else (
        torch.bfloat16 if torch.cuda.get_device_capability(device)[0]>=8 else torch.float16)
    jobs = list(disputed(st))
    dest = st.dest / "F3_progress"
    dest.mkdir(exist_ok=True)
    todo = []
    out = {k:{} for k in st.index}
    for r in jobs:
        k = r["chat_id"]
        path = dest / (hashlib_id(st,k)+".json")
        if path.exists():
            out[k] = bd.json_read(path)
        else:
            todo.append(r)
    print("Спорных диалогов",len(jobs),"· осталось",len(todo),flush=True)
    if todo:
        docs = examples(st.train)
        net = AutoModelForCausalLM.from_pretrained(source,torch_dtype=dtype,local_files_only=True).to(device).eval()
        for v in rc.VERTICALS:
            subset = [r for r in todo if r["vertical"]==v]
            if not subset:
                continue
            index = Search([r for r in docs if r["vertical"]==v])
            for row in tqdm(subset,desc=f"F3 · {v}"):
                k = row["chat_id"]
                out[k] = classify(net,tok,row,alphabet,*index.get(row))
                ec.write_json(dest/(hashlib_id(st,k)+".json"),out[k])
            del index
        del net
        bd.clear()
    st.save("F3",out,dict(model=dq.MODEL_ID,revision=dq.REV,dialogs=len(jobs)))


def hashlib_id(st,key):
    import hashlib
    return hashlib.sha256((st.signature+":"+key).encode()).hexdigest()
