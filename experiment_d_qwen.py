"""Frozen Qwen parser vote with recoverable, per-chat progress. Same prompt as qwen_arbiter.ipynb."""
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, GenerationConfig

import baseline
import experiment_bd as bd

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
NO_PRICE = bd.NONE
SYSTEM_PROMPT = """По переписке выбери максимальную цену, которую покупатель сам предложил
или ясно назвал приемлемой для покупки товара или услуги. Бюджет покупателя подходит.
Для диапазона выбирай верхнюю границу, если она есть среди вариантов.
Учитывай, кто говорит и о чём шла речь. Чужая цена, которую покупатель лишь цитирует
или отвергает, сама по себе не подходит. Размер скидки, отдельная доставка, доплата
при обмене, техническая характеристика и сумма одобренного кредита сами по себе не подходят.
Отказ продавца не отменяет предложение покупателя.
Ответь только номером подходящего варианта или NONE, если подходящего варианта нет."""


def qwen_prompt(record, tokenizer):
    messages = [
        {"turn": i, "role": "продавец" if message["side"] else "покупатель", "text": message["text"]}
        for i, message in enumerate(record["messages"], 1)
    ]
    choices = [
        {"id": i, "text": choice["text"], "turns": choice["turns"]}
        for i, choice in enumerate(record["candidates"], 1)
    ]
    payload = json.dumps({"dialogue": messages, "candidates": choices}, ensure_ascii=False)
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": payload}],
        tokenize=False, add_generation_prompt=True,
    )


def token_batches(jobs, max_size, token_budget):
    batch = []
    longest = 0
    for job in sorted(jobs, key=lambda job: len(job[1])):
        length = len(job[1])
        if batch and (len(batch) == max_size or max(longest, length) * (len(batch) + 1) > token_budget):
            yield batch
            batch = []
            longest = 0
        batch.append(job)
        longest = max(longest, length)
    if batch:
        yield batch


def choose_qwen_batch(model, tokenizer, batch, device):
    packed = tokenizer.pad(
        {"input_ids": [tokens for _, tokens in batch]},
        padding=True, return_attention_mask=True, return_tensors="pt",
    ).to(device)
    input_width = packed["input_ids"].shape[1]
    eos = tokenizer.eos_token_id
    by_count = {}
    allowed_by_row = []
    for record, _ in batch:
        count = len(record["candidates"])
        if count not in by_count:
            labels = [NO_PRICE, *(str(i) for i in range(1, count + 1))]
            allowed = {tuple(tokenizer.encode(label, add_special_tokens=False)): label for label in labels}
            if len(allowed) != len(labels) or not all(allowed):
                raise ValueError("Токенизация номеров кандидатов неоднозначна")
            by_count[count] = allowed
        allowed_by_row.append(by_count[count])

    def allowed_tokens(row_index, sequence):
        prefix = tuple(sequence[input_width:].tolist())
        if eos in prefix:
            return [eos]
        choices = allowed_by_row[row_index]
        tokens = {label[len(prefix)] for label in choices
                  if len(label) > len(prefix) and label[:len(prefix)] == prefix}
        if prefix in choices:
            tokens.add(eos)
        if not tokens:
            raise ValueError("Сгенерирован недопустимый номер кандидата")
        return sorted(tokens)

    stop_after = max(len(label) for choices in allowed_by_row for label in choices) + 1
    generation = GenerationConfig(
        max_new_tokens=stop_after, do_sample=False,
        use_cache=True, prefill_chunk_size=256 if len(batch) == 1 and input_width > 2048 else None,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
    )
    with torch.inference_mode():
        output = model.generate(
            **packed, generation_config=generation, prefix_allowed_tokens_fn=allowed_tokens,
        )
    labels = []
    for ids, choices in zip(output[:, input_width:].tolist(), allowed_by_row, strict=True):
        if eos in ids:
            ids = ids[:ids.index(eos)]
        labels.append(choices[tuple(ids)])
    return labels





def candidate_record(row):
    msgs = json.loads(row["payload"])
    items = sorted((x.message_index,x.start,x.text) for x in baseline.analyze_dialog(msgs).candidates)
    grouped = {}
    for i,_,text in items:
        if text and text!=NO_PRICE:
            grouped.setdefault(text,set()).add(i+1)
    return dict(chat_id=row["chat_id"],messages=msgs,
                candidates=[dict(text=text,turns=sorted(ts)) for text,ts in grouped.items()])


def batches(model,tok,batch,device):
    try:
        labels = choose_qwen_batch(model,tok,batch,device)
    except torch.cuda.OutOfMemoryError:
        if len(batch)==1 or device.type!="cuda":
            raise
    else:
        yield from zip(batch,labels,strict=True)
        return
    bd.clear()
    n = len(batch)//2
    yield from batches(model,tok,batch[:n],device)
    yield from batches(model,tok,batch[n:],device)


def infer(rows,path,model,tok,device,batch_size,token_budget):
    partial = path.with_suffix(".progress")
    saved = {}
    if partial.is_file():
        with partial.open(encoding="utf-8") as src:
            for line in src:
                try:
                    k,choice=json.loads(line)
                    saved[k]=choice
                except json.JSONDecodeError:
                    continue
    jobs = []
    for row in rows:
        k = row["chat_id"]
        if k not in saved:
            r = candidate_record(row)
            if r["candidates"]:
                jobs.append((r,tok.encode(qwen_prompt(r,tok),add_special_tokens=False)))
            else:
                saved[k]=NO_PRICE
    with partial.open("a",encoding="utf-8") as f, tqdm(total=len(jobs),desc="Qwen · "+path.name) as bar:
        f.write("\n")
        for group in token_batches(jobs,batch_size,token_budget):
            for (record,_),label in batches(model,tok,group,device):
                k=record["chat_id"]
                saved[k]=NO_PRICE if label==NO_PRICE else record["candidates"][int(label)-1]["text"]
                f.write(json.dumps([k,saved[k]],ensure_ascii=False)+"\n")
                bar.update()
            f.flush()
    bd.ec.save_records(path,[dict(chat_id=k,choice=v) for k,v in saved.items()],rows)


def get_path(st,local,download):
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    cache = st.tmp/"qwen_cache"
    args=dict(repo_id=MODEL_ID, revision=REV)
    for folder in (None,cache):
        try:
            src = Path(snapshot_download(**args, cache_dir=folder,local_files_only=True))
        except (OSError,LocalEntryNotFoundError):
            continue
        ix = src/"model.safetensors.index.json"
        if ix.is_file() and (src/"tokenizer.json").exists() and all(
                (src/file).is_file() for file in set(bd.json_read(ix)["weight_map"].values())):
            return src
    if not download:
        raise FileNotFoundError("Qwen отсутствует в кеше. Разреши загрузку или укажи QWEN_DIR.")
    print("Кеш Qwen",cache)
    return Path(snapshot_download(**args,cache_dir=cache,max_workers=2,
                allow_patterns=["*.json","*.safetensors","*.jinja","merges.txt","*.model"]))


def run(st,local=None,download=True,batch_size=2,token_budget=4096):
    from transformers import AutoModelForCausalLM
    folder = st.initialize("D")/"qwen"
    if (folder/"done.json").is_file():
        print("Qwen уже готов")
        return
    folder.mkdir(exist_ok=True)
    records = [dict(chat_id=k,choice=v) for k,v in st.qval.items()]
    bd.ec.save_records(folder/"val.jsonl.gz",records,st.rows["val"])
    device = bd.rc.get_device(st.device)
    dtype = torch.float32 if device.type=="cpu" else (
        torch.bfloat16 if torch.cuda.get_device_capability(device)[0]>=8 and torch.cuda.is_bf16_supported()
        else torch.float16)
    src = get_path(st,local,download)
    tok = AutoTokenizer.from_pretrained(src,local_files_only=True)
    tok.padding_side="left"
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(src,torch_dtype=dtype,local_files_only=True).to(device).eval()
    for s in ("train","test"):
        path = folder/f"{s}.jsonl.gz"
        if not path.is_file():
            infer(st.rows[s],path,model,tok,device,batch_size,token_budget)
    bd.ec.write_json(folder/"done.json",dict(signature=st.signature,revision=REV))
