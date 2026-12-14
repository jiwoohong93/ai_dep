"""lora_rag 학습 진입점 (torchrun, 간단한 DDP 루프).

  torchrun --nproc_per_node 4 -m clinical_rag.train_lora --config clinical_rag/config_lora_rag.yaml [--model <id>] [--smoke]

- 입력: lora_data 가 만든 토큰 id (합성 사례만). 실제 dev/test 는 이 스크립트에서 전혀 읽지 않는다.
- 손실: 프롬프트(JSON prefix 까지) 마지막 위치의 다음 토큰 = 라벨 토큰("0"/"1") 하나에 대한 cross-entropy (전체 어휘).
- 장치당 batch 1 (padding 없음), grad accumulation 으로 유효 batch 를 맞춘다. bf16 autocast, LoRA 가중치는 float32.
- 매 epoch 끝: adapter 저장, 합성 검증 손실/AUROC, vLLM 대조용 HF 예측(hf_reference.npz) 저장 후 DONE 표시.
- 재시작하면 마지막으로 끝난 epoch 의 adapter 에서 이어간다 (optimizer 상태는 새로 시작).
- 로그(train_log.jsonl)는 손실 집계값만 담고 로컬에만 둔다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as Fn

from .lora import adapter_dir, data_path
from .run import load_cfg, out


class LastTokenLM(torch.nn.Module):
    """마지막 위치의 다음 토큰 logits 만 계산 (전체 위치 logits 를 만들지 않는다)."""

    def __init__(self, peft_model):
        super().__init__()
        self.peft = peft_model

    def forward(self, ids):
        lm = self.peft.base_model.model               # ...ForCausalLM (LoRA 주입됨)
        h = lm.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        return lm.lm_head(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--smoke", action="store_true", help="짧은 점검 실행: 결과는 smoke/ 아래에만 저장")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.model:
        cfg["model_id"] = a.model
    L = cfg["lora"]
    src = data_path(cfg)
    if a.smoke:
        cfg = dict(cfg, run_tag=cfg["run_tag"] + "/smoke")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    if ddp:
        from datetime import timedelta
        # rank 0 이 epoch 끝 검증을 하는 동안 다른 rank 는 barrier 에서 기다린다. 기본 watchdog(10분)보다 길게 둔다.
        dist.init_process_group("nccl", timeout=timedelta(hours=6))
    torch.cuda.set_device(dev)
    torch.manual_seed(L["seed"] + rank)
    assert L["per_device_batch"] == 1
    accum = L["effective_batch"] // world
    assert accum * world == L["effective_batch"], "effective_batch 는 GPU 수의 배수여야 함"

    z = np.load(src)
    ids_all, off, y_all, is_val = z["ids"], z["offsets"], z["y"].astype(int), z["is_val"]
    t0, t1 = int(z["tok0"]), int(z["tok1"])
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]
    n_ep = L["epochs"]
    if a.smoke:
        tr, va, n_ep = tr[:world * accum * 3], va[:8], 1
    seq = lambda j: torch.from_numpy(ids_all[off[j]:off[j + 1]].astype(np.int64))[None].to(dev)
    per_rank = len(tr) // world
    steps_ep = math.ceil(per_rank / accum)
    total, warm = steps_ep * n_ep, max(1, int(round(L["warmup_frac"] * steps_ep * n_ep)))

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    base.config.use_cache = False
    base.to(dev)
    base.gradient_checkpointing_enable()
    done = [e for e in range(1, n_ep + 1) if os.path.exists(os.path.join(adapter_dir(cfg, e), "DONE"))]
    # 가중치는 저장됐지만 epoch 끝 검증 전에 중단된 epoch (DONE 없음): 그 adapter 로 검증만 다시 하고 이어간다
    pend = [e for e in range(1, n_ep + 1) if e not in done
            and os.path.exists(os.path.join(adapter_dir(cfg, e), "adapter_model.safetensors"))]
    start = max(done + pend) if done + pend else 0
    if start:
        model = PeftModel.from_pretrained(base, adapter_dir(cfg, start), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"],
                                                target_modules=list(L["target_modules"]), bias="none", task_type="CAUSAL_LM"))
    model.enable_input_require_grads()      # gradient checkpointing + 동결 embedding 에서 grad 가 끊기지 않게
    net = LastTokenLM(model).to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    run = torch.nn.parallel.DistributedDataParallel(net, device_ids=[dev.index]) if ddp else net
    opt = torch.optim.AdamW(params, lr=L["lr"], weight_decay=L["weight_decay"])
    lr_at = lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    for _ in range(start * steps_ep):
        sched.step()
    cw = L.get("class_weight")
    log_path, sum_path = out(cfg, "train_log.jsonl"), out(cfg, "train_summary.json")
    summ = json.load(open(sum_path)) if (rank == 0 and os.path.exists(sum_path)) else {"epochs": {}}
    if rank == 0:
        summ.update(model_id=cfg["model_id"], world_size=world, accum=accum, steps_per_epoch=steps_ep, n_train=int(len(tr)),
                    n_val_synthetic=int(len(va)), trainable_params=int(sum(p.numel() for p in params)), lora=L)
        print(f"[train] {cfg['model_id']} world {world} accum {accum} steps/epoch {steps_ep} total {total} "
              f"trainable {summ['trainable_params']:,} resume_from_epoch {start}", flush=True)

    def p1_of(j):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(seq(j))[0].float()
        lp = torch.log_softmax(lg, -1)
        return float(torch.sigmoid(lp[t1] - lp[t0])), float(-lp[t1 if y_all[j] else t0]), float(lp[t0].exp() + lp[t1].exp())

    def finalize(ep, train_loss, minutes, save=True):
        net.eval()
        d = adapter_dir(cfg, ep)
        if save:
            model.save_pretrained(d)
        from sklearn.metrics import roc_auc_score
        res = np.array([p1_of(j) for j in va])
        yv = y_all[va]
        ref = va[:L["sanity_n"]]
        np.savez(os.path.join(d, "hf_reference.npz"), index=ref, p1=res[:len(ref), 0])
        summ["epochs"][str(ep)] = {"train_loss": train_loss, "val_loss": float(res[:, 1].mean()),
                                   "val_auroc": float(roc_auc_score(yv, res[:, 0])) if 0 < yv.sum() < len(yv) else None,
                                   "val_mass_on_0_1": float(res[:, 2].mean()), "minutes": minutes}
        with open(sum_path, "w") as f:
            json.dump(summ, f, indent=1)
        open(os.path.join(d, "DONE"), "w").write(time.strftime("%F %T") + "\n")
        print(f"[train] epoch {ep} done:", summ["epochs"][str(ep)], flush=True)

    if start:
        if rank == 0:
            summ.setdefault("resumed_after_epochs", []).append(start)
            if start in pend:
                lg = [json.loads(l) for l in open(log_path)] if os.path.exists(log_path) else []
                lg = [r for r in lg if r["epoch"] == start]
                finalize(start, float(np.mean([r["loss_rank0"] for r in lg])) if lg else None,
                         lg[-1]["elapsed_min"] if lg else None, save=False)
        if ddp:
            dist.barrier()

    for ep in range(start + 1, n_ep + 1):
        net.train()
        g = torch.Generator().manual_seed(L["seed"] * 1000 + ep)
        mine = tr[torch.randperm(len(tr), generator=g).numpy()][rank::world][:per_rank]     # 모든 rank 가 같은 순열을 나눠 가짐
        opt.zero_grad(set_to_none=True)
        t_start, acc_loss, acc_n, ep_loss, ep_n = time.time(), 0.0, 0, 0.0, 0
        for i, j in enumerate(mine):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = run(seq(j))
            tgt = torch.tensor([t1 if y_all[j] else t0], device=dev)
            w = None if cw is None else float(cw[int(y_all[j])])
            loss = Fn.cross_entropy(lg.float(), tgt) * (1.0 if w is None else w)
            (loss / accum).backward()
            acc_loss += float(loss); acc_n += 1; ep_loss += float(loss); ep_n += 1
            if (i + 1) % accum == 0 or i + 1 == len(mine):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step = (i + 1 + accum - 1) // accum
                if rank == 0 and (step % 20 == 0 or i + 1 == len(mine)):
                    rec = {"epoch": ep, "step": step, "steps_per_epoch": steps_ep, "loss_rank0": acc_loss / acc_n,
                           "lr": sched.get_last_lr()[0], "elapsed_min": (time.time() - t_start) / 60}
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print("[train]", rec, flush=True)
                    acc_loss, acc_n = 0.0, 0
        if rank == 0:
            finalize(ep, ep_loss / ep_n, (time.time() - t_start) / 60)
        if ddp:
            dist.barrier()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
