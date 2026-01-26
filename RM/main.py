import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import wandb
from sklearn.metrics import r2_score, roc_auc_score, log_loss, mean_squared_error
from torch import optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grads_with_norm_, get_total_norm
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from RM.data import RelationalDataset
from RM.model import Ramba
DEBUG_Ramba = os.environ.get("Ramba_DEBUG", "0") == "1"

def seed_everything(seed=42):
    """Seed Python, NumPy and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def all_gather_nd(tensor: torch.Tensor) -> list[torch.Tensor]:
    """
    Gather tensors with differing first dimensions across distributed ranks.
    Adapted from: https://stackoverflow.com/a/71433508
    """
    world_size = dist.get_world_size()
    local_size = torch.tensor(tensor.size(), device=tensor.device)
    all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)

    max_length = max(size[0] for size in all_sizes)

    length_diff = max_length.item() - local_size[0].item()
    if length_diff:
        pad_size = (length_diff, *tensor.size()[1:])
        padding = torch.zeros(pad_size, device=tensor.device, dtype=tensor.dtype)
        tensor = torch.cat((tensor, padding))

    all_tensors_padded = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(all_tensors_padded, tensor)
    all_tensors = []
    for tensor_, size in zip(all_tensors_padded, all_sizes):
        all_tensors.append(tensor_[: size[0]])
    return all_tensors


def main(
    # misc
    project,
    eval_splits,
    eval_freq,
    eval_pow2,
    max_eval_steps,
    load_ckpt_path,
    save_ckpt_dir,
    compile_,
    seed,
    # data
    train_tasks,
    eval_tasks,
    batch_size,
    num_workers,
    max_bfs_width,
    # optimization
    lr,
    wd,
    lr_schedule,
    max_grad_norm,
    max_steps,
    # model
    embedding_model,
    d_text,
    seq_len,
    num_blocks,
    d_model,
    num_heads,
    d_ff,
    d_state,
    d_conv,
    mamba_expand,
    model_cls=None,
    a_s="linear"
):
    """Entry point mirroring ``main_mamba`` but instantiating Ramba."""
    seed_everything(seed)

    ddp = "LOCAL_RANK" in os.environ
    device = "cuda"

    if model_cls is None:
        model_cls = Ramba
    if ddp:
        os.environ["OMP_NUM_THREADS"] = f"{num_workers}"
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    if rank == 0:
        config = locals().copy()
        config["model_cls"] = model_cls.__name__
        run = wandb.init(project=project, config=config)
        print(run.name)

    torch.multiprocessing.set_sharing_strategy("file_system")
    torch._dynamo.config.cache_size_limit = 16
    torch._dynamo.config.compiled_autograd = compile_ if ddp else False
    torch._dynamo.config.optimize_ddp = True
    torch.set_num_threads(1)

    dataset = RelationalDataset(
        tasks=[
            (db_name, table_name, target_column, "train", columns_to_drop)
            for db_name, table_name, target_column, columns_to_drop in train_tasks
        ],
        batch_size=batch_size,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        max_bfs_width=max_bfs_width,
        embedding_model=embedding_model,
        d_text=d_text,
        seed=seed,
        few_shot_limit=1024,  # Limit train dataset to 1024 nodes for few-shot finetune
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=True,
        in_order=True,
    )

    eval_loaders = {}
    for db_name, table_name, target_column, columns_to_drop in eval_tasks:
        for split in eval_splits:
            eval_dataset = RelationalDataset(
                tasks=[(db_name, table_name, target_column, split, columns_to_drop)],
                batch_size=batch_size,
                seq_len=seq_len,
                rank=rank,
                world_size=world_size,
                max_bfs_width=max_bfs_width,
                embedding_model=embedding_model,
                d_text=d_text,
                seed=0,
            )
            eval_dataset.sampler.shuffle_py(0)
            eval_loaders[(db_name, table_name, split)] = DataLoader(
                eval_dataset,
                batch_size=None,
                num_workers=num_workers,
                persistent_workers=True,
                pin_memory=True,
                in_order=True,
            )

    net = model_cls(
        num_blocks=num_blocks,
        d_model=d_model,
        d_text=d_text,
        num_heads=num_heads,
        d_ff=d_ff,
        d_state=d_state,
        d_conv=d_conv,
        expand=mamba_expand,
        meta_dim=d_model,
    )
    if load_ckpt_path is not None:
        load_ckpt_path = Path(load_ckpt_path).expanduser()
        state_dict = torch.load(load_ckpt_path, map_location="cpu")
        missing_keys, unexpected_keys = net.load_state_dict(state_dict, strict=False)
        if rank == 0:
            if missing_keys:
                print(f"[LOAD CHECKPOINT] Missing keys (will use random init): {missing_keys}")
            if unexpected_keys:
                print(f"[LOAD CHECKPOINT] Unexpected keys (ignored): {unexpected_keys}")


    if rank == 0:
        param_count = sum(p.numel() for p in net.parameters())
        print(f"{param_count=:_}")

    import hashlib

    def model_fingerprint(m):
        parts = []
        for n, p in m.named_parameters():
            parts.append(f"P:{n}:{tuple(p.shape)}:{p.dtype}")
        for n, b in m.named_buffers():
            parts.append(f"B:{n}:{tuple(b.shape)}:{b.dtype}")
        s = "\n".join(parts).encode()
        return hashlib.md5(s).hexdigest(), len(parts)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    net = net.to(device=device, dtype=torch.bfloat16)
    
    fp, cnt = model_fingerprint(net)
    print(f"[rank {dist.get_rank()}] fp={fp} items={cnt}", flush=True)

    t = torch.tensor([dist.get_rank()], device=device, dtype=torch.int64)
    print(f"[rank {dist.get_rank()}] before broadcast: {t.item()}", flush=True)

    dist.broadcast(t, src=0)

    torch.cuda.synchronize(device)
    print(f"[rank {dist.get_rank()}] after broadcast: {t.item()}", flush=True)

    if ddp:
        net = DDP(
            net,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False
        )

    opt = optim.AdamW(
        net.parameters(),
        lr=lr,
        weight_decay=wd,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
    )
    
    if lr_schedule:
        lrs = optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=lr,
            total_steps=max_steps,
            pct_start=0.2,
            anneal_strategy=a_s,
        )
    
    # net = torch.compile(net, dynamic=False, disable=not compile_)

    steps = 0
    if rank == 0:
        wandb.log({"epochs": 0}, step=steps)

    eval_loader_iters = {k: iter(v) for k, v in eval_loaders.items()}

    def evaluate(net):
        metrics = {"val": {}, "test": {}}
        rmse_metrics = {"val": {}, "test": {}}  # For regression tasks
        logloss_metrics = {"val": {}, "test": {}}  # For classification tasks
        net.eval()
        with torch.inference_mode():
            for (
                db_name,
                table_name,
                split,
            ), eval_loader_iter in eval_loader_iters.items():
                if table_name in [
                    "item-sales",
                    "user-ltv",
                    "item-ltv",
                    "post-votes",
                    "site-success",
                    "study-adverse",
                    "user-attendance",
                    "driver-position",
                    "ad-ctr",
                ]:
                    task_type = "reg"
                else:
                    task_type = "clf"

                preds = []
                labels = []
                losses = []
                eval_loader = eval_loaders[(db_name, table_name, split)]
                pbar = tqdm(
                    total=(
                        min(max_eval_steps, len(eval_loader))
                        if max_eval_steps > -1
                        else len(eval_loader)
                    ),
                    desc=f"{db_name}/{table_name}/{split}",
                    disable=rank != 0,
                )

                batch_idx = 0
                if rank == 0:
                    total_times = []
                    load_times = []
                    transfer_times = []
                    forward_times = []
                    postprocess_times = []
                
                while True:
                    t_total_start = time.time()
                    
                    t_load_start = time.time()
                    try:
                        batch = next(eval_loader_iter)
                        batch_idx += 1
                    except StopIteration:
                        break
                    t_load_end = time.time()
                    
                    t_transfer_start = time.time()
                    true_batch_size = batch.pop("true_batch_size")
                    for k in batch:
                        batch[k] = batch[k].to(device, non_blocking=True)
                    t_transfer_end = time.time()

                    batch["masks"][true_batch_size:, :] = False
                    batch["is_targets"][true_batch_size:, :] = False
                    batch["is_padding"][true_batch_size:, :] = True

                    # Forward
                    t_forward_start = time.time()
                    loss, yhat_dict = net(batch)
                    t_forward_end = time.time()

                    t_postprocess_start = time.time()
                    if task_type == "clf":
                        yhat = yhat_dict["boolean"][batch["is_targets"]]
                        y = batch["boolean_values"][batch["is_targets"]].flatten()
                    elif task_type == "reg":
                        yhat = yhat_dict["number"][batch["is_targets"]]
                        y = batch["number_values"][batch["is_targets"]].flatten()

                    assert yhat.size(0) == true_batch_size
                    assert y.size(0) == true_batch_size

                    pred = yhat.flatten()

                    losses.append(loss.item())
                    preds.append(pred)
                    labels.append(y)
                    t_postprocess_end = time.time()
                    
                    t_total_end = time.time()
                    
                    if rank == 0:
                        load_times.append((t_load_end - t_load_start) * 1000)
                        transfer_times.append((t_transfer_end - t_transfer_start) * 1000)
                        forward_times.append((t_forward_end - t_forward_start) * 1000)
                        postprocess_times.append((t_postprocess_end - t_postprocess_start) * 1000)
                        total_times.append((t_total_end - t_total_start) * 1000)
                    
                    pbar.update(1)

                    if max_eval_steps > -1 and batch_idx >= max_eval_steps:
                        break

                eval_loader_iters[(db_name, table_name, split)] = iter(eval_loader)

                pbar.close()
                preds = torch.cat(preds, dim=0)
                labels = torch.cat(labels, dim=0)

                if ddp:
                    preds = all_gather_nd(preds)
                    labels = all_gather_nd(labels)
                else:
                    preds = [preds]
                    labels = [labels]

                if rank == 0:
                    loss = sum(losses) / len(losses)
                    k_metric = f"loss/{db_name}/{table_name}/{split}"
                    
                    task_key = (db_name, table_name)
                    if split == "val":
                        if task_key not in val_losses:
                            val_losses[task_key] = []
                        val_losses[task_key].append((steps, loss))
                    elif split == "test":
                        if task_key not in test_losses:
                            test_losses[task_key] = []
                        test_losses[task_key].append((steps, loss))
                    
                    if total_times and DEBUG_Ramba:
                        avg_load = sum(load_times) / len(load_times)
                        avg_transfer = sum(transfer_times) / len(transfer_times)
                        avg_forward = sum(forward_times) / len(forward_times)
                        avg_postprocess = sum(postprocess_times) / len(postprocess_times)
                        avg_total = sum(total_times) / len(total_times)
                        
                        print(
                            f"[EVAL TIMING] {db_name}/{table_name}/{split}: "
                            f"load={avg_load:.2f}ms transfer={avg_transfer:.2f}ms "
                            f"forward={avg_forward:.2f}ms postprocess={avg_postprocess:.2f}ms "
                            f"total={avg_total:.2f}ms"
                        )
                        
                        wandb.log(
                            {
                                k_metric: loss,
                                f"eval_time/load/{db_name}/{table_name}": avg_load,
                                f"eval_time/transfer/{db_name}/{table_name}": avg_transfer,
                                f"eval_time/forward/{db_name}/{table_name}": avg_forward,
                                f"eval_time/postprocess/{db_name}/{table_name}": avg_postprocess,
                                f"eval_time/total/{db_name}/{table_name}": avg_total,
                            },
                            step=steps,
                        )
                    else:
                        wandb.log(
                            {
                                k_metric: loss,
                            },
                            step=steps,
                        )

                    preds = torch.cat(preds, dim=0).float().cpu().numpy()
                    labels = torch.cat(labels, dim=0).float().cpu().numpy()
                    if np.isnan(preds).any() or np.isinf(preds).any():
                        bad_idx = np.where(~np.isfinite(preds))[0]
                        nan_count = np.isnan(preds).sum()
                        inf_count = np.isinf(preds).sum()
                        print(f"[ERROR] Found NaN/Inf in predictions: NaN={nan_count}, Inf={inf_count}")
                        print(f"Bad preds indices (first 20): {bad_idx[:20]}")
                        print(f"Bad preds values (first 20): {preds[bad_idx[:20]]}")
                        print(f"Corresponding labels (first 20): {labels[bad_idx[:20]]}")
                        print(f"Preds stats: min={np.nanmin(preds):.6f}, max={np.nanmax(preds):.6f}, mean={np.nanmean(preds):.6f}")
                        print(f"Labels stats: min={np.nanmin(labels):.6f}, max={np.nanmax(labels):.6f}, mean={np.nanmean(labels):.6f}")
                    else:
                        if task_type == "reg":
                            # R2 score
                            metric_name = "r2"
                            metric = r2_score(labels, preds)
                            k_metric = f"{metric_name}/{db_name}/{table_name}/{split}"
                            wandb.log({k_metric: metric}, step=steps)
                            print(f"\nstep={steps}, \t{k_metric}: {metric}")
                            metrics[split][(db_name, table_name)] = metric
                            
                            # RMSE
                            rmse = np.sqrt(mean_squared_error(labels, preds))
                            k_rmse = f"rmse/{db_name}/{table_name}/{split}"
                            wandb.log({k_rmse: rmse}, step=steps)
                            print(f"step={steps}, \t{k_rmse}: {rmse}")
                            rmse_metrics[split][(db_name, table_name)] = rmse
                        elif task_type == "clf":
                            # Convert labels to binary
                            labels_binary = [int(x > 0) for x in labels]
                            
                            # ROC-AUC
                            metric_name = "auc"
                            metric = roc_auc_score(labels_binary, preds)
                            k_metric = f"{metric_name}/{db_name}/{table_name}/{split}"
                            wandb.log({k_metric: metric}, step=steps)
                            print(f"\nstep={steps}, \t{k_metric}: {metric}")
                            metrics[split][(db_name, table_name)] = metric
                            
                            # Logloss (convert logits to probabilities using sigmoid)
                            preds_proba = 1 / (1 + np.exp(-preds))  # sigmoid
                            logloss = log_loss(labels_binary, preds_proba)
                            k_logloss = f"logloss/{db_name}/{table_name}/{split}"
                            wandb.log({k_logloss: logloss}, step=steps)
                            print(f"step={steps}, \t{k_logloss}: {logloss}")
                            logloss_metrics[split][(db_name, table_name)] = logloss

        return metrics, rmse_metrics, logloss_metrics

    def checkpoint(best=False, db_name="", table_name="", best_type="val"):
        """
        Save checkpoint.
        Args:
            best: Whether this is a best checkpoint
            db_name: Database name
            table_name: Table name
            best_type: "val" for validation best, "test" for test best
        """
        if rank != 0 or save_ckpt_dir is None:
            return
        save_ckpt_dir_ = Path(save_ckpt_dir).expanduser()
        save_ckpt_dir_.mkdir(parents=True, exist_ok=True)
        if best:
            if best_type == "val":
                save_ckpt_path = f"{save_ckpt_dir_}/{db_name}_{table_name}_best_val.pt"
            else:  # best_type == "test"
                save_ckpt_path = f"{save_ckpt_dir_}/{db_name}_{table_name}_best_test.pt"
        else:
            save_ckpt_path = f"{save_ckpt_dir_}/{steps=}.pt"

        state_dict = net.module.state_dict() if ddp else net.state_dict()
        torch.save(state_dict, save_ckpt_path)
        print(f"saved checkpoint to {save_ckpt_path}")

    pbar = tqdm(total=max_steps, desc="steps", disable=rank != 0)

    train_losses = []  
    train_steps = []   
    val_losses = {}   
    test_losses = {}   
    
    recent_losses = []  
    moving_avg_window = 100  
    
    loss_log_file = None
    if rank == 0 and save_ckpt_dir is not None:
        save_ckpt_dir_ = Path(save_ckpt_dir).expanduser()
        save_ckpt_dir_.mkdir(parents=True, exist_ok=True)
        loss_log_path = save_ckpt_dir_ / "train_loss.log"
        loss_log_file = open(loss_log_path, "w", encoding="utf-8")
        loss_log_file.write("kind\tsplit\tdb\ttable\tstep\tloss\tavg_loss\tlr\tgrad_norm\tauc\tr2\n")
        loss_log_file.flush()
        print(f"[INFO] Loss log file created: {loss_log_path}")

    best_val_metrics = dict()
    best_test_metrics = dict()  # Test metrics corresponding to best val metrics
    
    # For RMSE (regression tasks) - lower is better
    best_val_rmse = dict()
    best_test_rmse = dict()  # Test RMSE corresponding to best val metrics
    
    # For logloss (classification tasks) - lower is better
    best_val_logloss = dict()
    best_test_logloss = dict()  # Test logloss corresponding to best val metrics

    while steps < max_steps:
        loader.dataset.sampler.shuffle_py(int(steps / len(loader)))
        loader_iter = iter(loader)
        while steps < max_steps:
            if (eval_freq is not None and steps % eval_freq == 0) or (
                eval_pow2 and steps & (steps - 1) == 0
            ):
                metrics, rmse_metrics, logloss_metrics = evaluate(net)
                
                if rank == 0 and loss_log_file is not None:
                    def _write_eval_row(split: str, db: str, table: str, auc_val, r2_val):
                        line = (
                            f"eval\t{split}\t{db}\t{table}\t{steps}\t\t\t\t\t"
                            f"{auc_val:.6f}" if auc_val is not None else f"eval\t{split}\t{db}\t{table}\t{steps}\t\t\t\t\t"
                        )
                        line += "\t"
                        line += f"{r2_val:.6f}" if r2_val is not None else ""
                        line += "\n"
                        loss_log_file.write(line)
                    
                    # val
                    for (db_name, table_name), metric in metrics["val"].items():
                        is_reg = (db_name, table_name) in rmse_metrics["val"]
                        auc_val = None if is_reg else metric
                        r2_val = metric if is_reg else None
                        _write_eval_row("val", db_name, table_name, auc_val, r2_val)
                    
                    # test
                    for (db_name, table_name), metric in metrics["test"].items():
                        is_reg = (db_name, table_name) in rmse_metrics["test"]
                        auc_val = None if is_reg else metric
                        r2_val = metric if is_reg else None
                        _write_eval_row("test", db_name, table_name, auc_val, r2_val)
                    loss_log_file.flush()
                if save_ckpt_dir is not None:
                    for (db_name, table_name), metric in metrics["val"].items():
                        # Determine task type
                        task_type = "reg" if (db_name, table_name) in rmse_metrics["val"] else "clf"
                        
                        # Output historical best scores before checking for new bests
                        best_val_metric = best_val_metrics.get(
                            (db_name, table_name), -float("inf")
                        )
                        
                        # Get RMSE or logloss metrics
                        if task_type == "reg":
                            val_rmse = rmse_metrics["val"].get((db_name, table_name), None)
                            best_val_rmse_metric = best_val_rmse.get(
                                (db_name, table_name), float("inf")
                            )
                        else:  # clf
                            val_logloss = logloss_metrics["val"].get((db_name, table_name), None)
                            best_val_logloss_metric = best_val_logloss.get(
                                (db_name, table_name), float("inf")
                            )
                        
                        if rank == 0:
                            print(f"\n[{db_name}/{table_name}] Historical best scores:")
                            if best_val_metric > -float("inf"):
                                print(f"  Best val ({'R2' if task_type == 'reg' else 'AUC'}): {best_val_metric:.4f}")
                            else:
                                print(f"  Best val ({'R2' if task_type == 'reg' else 'AUC'}): N/A")
                            if task_type == "reg":
                                if best_val_rmse_metric < float("inf"):
                                    print(f"  Best val RMSE: {best_val_rmse_metric:.4f}")
                                else:
                                    print(f"  Best val RMSE: N/A")
                            else:
                                if best_val_logloss_metric < float("inf"):
                                    print(f"  Best val logloss: {best_val_logloss_metric:.4f}")
                                else:
                                    print(f"  Best val logloss: N/A")
                            
                            print(f"  Current val ({'R2' if task_type == 'reg' else 'AUC'}): {metric:.4f}")
                            if task_type == "reg" and val_rmse is not None:
                                print(f"  Current val RMSE: {val_rmse:.4f}")
                            elif task_type == "clf" and val_logloss is not None:
                                print(f"  Current val logloss: {val_logloss:.4f}")
                        
                        # Check validation set best (for main metric: R2 or AUC)
                        if metric > best_val_metric:
                            best_val_metrics[(db_name, table_name)] = metric
                            best_test_metrics[(db_name, table_name)] = metrics["test"].get(
                                (db_name, table_name), None
                            )
                            
                            # Update corresponding RMSE or logloss
                            if task_type == "reg":
                                if val_rmse is not None:
                                    best_val_rmse[(db_name, table_name)] = val_rmse
                                test_rmse = rmse_metrics["test"].get((db_name, table_name), None)
                                if test_rmse is not None:
                                    best_test_rmse[(db_name, table_name)] = test_rmse
                            else:
                                if val_logloss is not None:
                                    best_val_logloss[(db_name, table_name)] = val_logloss
                                test_logloss = logloss_metrics["test"].get((db_name, table_name), None)
                                if test_logloss is not None:
                                    best_test_logloss[(db_name, table_name)] = test_logloss
                            
                            checkpoint(
                                best=True,
                                db_name=db_name,
                                table_name=table_name,
                                best_type="val",
                            )
                        
                        # Update best RMSE or logloss independently (lower is better)
                        if task_type == "reg":
                            if val_rmse is not None and val_rmse < best_val_rmse_metric:
                                best_val_rmse[(db_name, table_name)] = val_rmse
                        else:
                            if val_logloss is not None and val_logloss < best_val_logloss_metric:
                                best_val_logloss[(db_name, table_name)] = val_logloss
                        
                        # Save regular checkpoint if val metric didn't improve
                        if metric <= best_val_metric:
                            checkpoint()

            net.train()

            t_total_start = time.time()
            
            t_load_start = time.time()
            try:
                batch = next(loader_iter)
            except StopIteration:
                break
            batch.pop("true_batch_size")
            for k in batch:
                batch[k] = batch[k].to(device, non_blocking=True)
            if device == "cuda":
                torch.cuda.synchronize(device)
            t_load_end = time.time()
            
            # Forward
            t_forward_start = time.time()
            loss, _ = net(batch)
            if device == "cuda":
                torch.cuda.synchronize(device)
            t_forward_end = time.time()
            
            # Backward
            t_backward_start = time.time()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if device == "cuda":
                torch.cuda.synchronize(device)
            t_backward_end = time.time()
            
            # Check and fix NaN/Inf gradients before clipping
            # This prevents NaN gradients from updating parameters
            for name, param in net.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        nan_count = torch.isnan(param.grad).sum().item() if torch.isnan(param.grad).any() else 0
                        inf_count = torch.isinf(param.grad).sum().item() if torch.isinf(param.grad).any() else 0
                        print(f"[ERROR] NaN/Inf gradient detected in {name}: NaN={nan_count}, Inf={inf_count}, setting grad to None")
                        param.grad = None  # Skip update for this parameter
            
            # Gradient clipping and step
            t_opt_start = time.time()
            grad_norm = get_total_norm(
                [p.grad for p in net.parameters() if p.grad is not None]
            )
            clip_grads_with_norm_(
                net.parameters(), max_norm=max_grad_norm, total_norm=grad_norm
            )
            opt.step()
            if lr_schedule:
                lrs.step()
            if device == "cuda":
                torch.cuda.synchronize(device)
            t_opt_end = time.time()
            
            # DDP sync
            t_sync_start = time.time()
            if ddp:
                dist.all_reduce(loss, op=dist.ReduceOp.AVG)
            t_sync_end = time.time()
            
            t_total_end = time.time()
            
            steps += 1
            
            if rank == 0:
                loss_value = loss.item()
                train_losses.append(loss_value)
                train_steps.append(steps)
                
                recent_losses.append(loss_value)
                if len(recent_losses) > moving_avg_window:
                    recent_losses.pop(0)
                
                moving_avg_loss = sum(recent_losses) / len(recent_losses) if recent_losses else loss_value
                
                if loss_log_file is not None and (steps % 100 == 0 or steps == 1):
                    loss_log_file.write(
                        f"train\ttrain\t\t\t{steps}\t{loss_value:.6f}\t{moving_avg_loss:.6f}\t"
                        f"{opt.param_groups[0]['lr']:.2e}\t{grad_norm:.4f}\t\t\n"
                    )
                    loss_log_file.flush()  
            
            if rank == 0 :  
                load_ms = (t_load_end - t_load_start) * 1000
                forward_ms = (t_forward_end - t_forward_start) * 1000
                backward_ms = (t_backward_end - t_backward_start) * 1000
                opt_ms = (t_opt_end - t_opt_start) * 1000
                sync_ms = (t_sync_end - t_sync_start) * 1000
                total_ms = (t_total_end - t_total_start) * 1000
                
                if total_ms > 0 and DEBUG_Ramba:
                    load_pct = (load_ms / total_ms) * 100
                    forward_pct = (forward_ms / total_ms) * 100
                    backward_pct = (backward_ms / total_ms) * 100
                    opt_pct = (opt_ms / total_ms) * 100
                    sync_pct = (sync_ms / total_ms) * 100
                    
                    print(
                        f"[TRAIN TIMING] step={steps}: "
                        f"load={load_ms:.2f}ms({load_pct:.1f}%) "
                        f"forward={forward_ms:.2f}ms({forward_pct:.1f}%) "
                        f"backward={backward_ms:.2f}ms({backward_pct:.1f}%) "
                        f"opt={opt_ms:.2f}ms({opt_pct:.1f}%) "
                        f"sync={sync_ms:.2f}ms({sync_pct:.1f}%) "
                        f"total={total_ms:.2f}ms (loss={loss.item():.4f})"
                    )
            
            if rank == 0:
                wandb.log(
                    {
                        "loss": loss,
                        "lr": opt.param_groups[0]["lr"],
                        "epochs": steps / len(loader),
                        "grad_norm": grad_norm,
                        "load_time": (t_load_end - t_load_start) * 1000,
                        "forward_time": (t_forward_end - t_forward_start) * 1000,
                        "backward_time": (t_backward_end - t_backward_start) * 1000,
                        "opt_time": (t_opt_end - t_opt_start) * 1000,
                    },
                    step=steps,
                )

            pbar.update(1)

    if rank == 0:
        print("\n" + "=" * 80)
        print("Best validation metrics (with corresponding test metrics):")
        print("=" * 80)
        for (db_name, table_name), val_metric in best_val_metrics.items():
            # Determine task type
            task_type = "reg" if (db_name, table_name) in best_val_rmse else "clf"
            test_metric = best_test_metrics.get((db_name, table_name), None)
            
            metric_name = "R2" if task_type == "reg" else "AUC"
            if test_metric is not None:
                print(f"{db_name}/{table_name}/val {metric_name}: {val_metric:.4f} (test: {test_metric:.4f})")
            else:
                print(f"{db_name}/{table_name}/val {metric_name}: {val_metric:.4f}")
            
            # Print RMSE for regression or logloss for classification
            if task_type == "reg":
                val_rmse = best_val_rmse.get((db_name, table_name), None)
                test_rmse = best_test_rmse.get((db_name, table_name), None)
                if val_rmse is not None:
                    if test_rmse is not None:
                        print(f"{db_name}/{table_name}/val RMSE: {val_rmse:.4f} (test: {test_rmse:.4f})")
                    else:
                        print(f"{db_name}/{table_name}/val RMSE: {val_rmse:.4f}")
            else:
                val_logloss = best_val_logloss.get((db_name, table_name), None)
                test_logloss = best_test_logloss.get((db_name, table_name), None)
                if val_logloss is not None:
                    if test_logloss is not None:
                        print(f"{db_name}/{table_name}/val logloss: {val_logloss:.4f} (test: {test_logloss:.4f})")
                    else:
                        print(f"{db_name}/{table_name}/val logloss: {val_logloss:.4f}")
        
        print("=" * 80 + "\n")
        
        if train_losses or val_losses or test_losses:
            if save_ckpt_dir is not None:
                plot_dir = Path(save_ckpt_dir).expanduser()
                plot_dir.mkdir(parents=True, exist_ok=True)
            else:
                plot_dir = Path(".")
            
            all_tasks = set(list(val_losses.keys()) + list(test_losses.keys()))
            
            if all_tasks:
                for db_name, table_name in all_tasks:
                    fig, ax = plt.subplots(figsize=(12, 6))
                    
                    if train_steps and train_losses:
                        ax.plot(train_steps, train_losses, label='Train Loss', 
                               color='blue', alpha=0.7, linewidth=1.5)
                    
                    task_key = (db_name, table_name)
                    if task_key in val_losses and val_losses[task_key]:
                        val_steps, val_loss_vals = zip(*val_losses[task_key])
                        ax.plot(val_steps, val_loss_vals, label='Val Loss', 
                               color='green', marker='o', markersize=4, linewidth=1.5)
                    
                    if task_key in test_losses and test_losses[task_key]:
                        test_steps, test_loss_vals = zip(*test_losses[task_key])
                        ax.plot(test_steps, test_loss_vals, label='Test Loss', 
                               color='red', marker='s', markersize=4, linewidth=1.5)
                    
                    ax.set_xlabel('Step', fontsize=12)
                    ax.set_ylabel('Loss', fontsize=12)
                    ax.set_title(f'Loss Curves: {db_name}/{table_name}', fontsize=14, fontweight='bold')
                    ax.legend(fontsize=10)
                    ax.grid(True, alpha=0.3)
                    ax.set_yscale('log')  
                    
                    plt.tight_layout()
                    plot_path = plot_dir / f"loss_curve_{db_name}_{table_name}.png"
                    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"Saved loss curve to {plot_path}")
                
                if train_steps and train_losses:
                    fig, ax = plt.subplots(figsize=(14, 8))
                    
                    ax.plot(train_steps, train_losses, label='Train Loss', 
                           color='blue', alpha=0.7, linewidth=1.5)
                    
                    if val_losses:
                        all_val_steps = set()
                        for task_key in val_losses:
                            for step, _ in val_losses[task_key]:
                                all_val_steps.add(step)
                        
                        if all_val_steps:
                            avg_val_losses = []
                            avg_val_steps = sorted(all_val_steps)
                            for step in avg_val_steps:
                                step_losses = []
                                for task_key in val_losses:
                                    for s, loss_val in val_losses[task_key]:
                                        if s == step:
                                            step_losses.append(loss_val)
                                if step_losses:
                                    avg_val_losses.append(np.mean(step_losses))
                                else:
                                    avg_val_losses.append(None)
                            
                            valid_indices = [i for i, v in enumerate(avg_val_losses) if v is not None]
                            if valid_indices:
                                valid_steps = [avg_val_steps[i] for i in valid_indices]
                                valid_losses = [avg_val_losses[i] for i in valid_indices]
                                ax.plot(valid_steps, valid_losses, label='Avg Val Loss', 
                                       color='green', marker='o', markersize=4, linewidth=1.5)
                    
                    if test_losses:
                        all_test_steps = set()
                        for task_key in test_losses:
                            for step, _ in test_losses[task_key]:
                                all_test_steps.add(step)
                        
                        if all_test_steps:
                            avg_test_losses = []
                            avg_test_steps = sorted(all_test_steps)
                            for step in avg_test_steps:
                                step_losses = []
                                for task_key in test_losses:
                                    for s, loss_val in test_losses[task_key]:
                                        if s == step:
                                            step_losses.append(loss_val)
                                if step_losses:
                                    avg_test_losses.append(np.mean(step_losses))
                                else:
                                    avg_test_losses.append(None)
                            
                            valid_indices = [i for i, v in enumerate(avg_test_losses) if v is not None]
                            if valid_indices:
                                valid_steps = [avg_test_steps[i] for i in valid_indices]
                                valid_losses = [avg_test_losses[i] for i in valid_indices]
                                ax.plot(valid_steps, valid_losses, label='Avg Test Loss', 
                                       color='red', marker='s', markersize=4, linewidth=1.5)
                    
                    ax.set_xlabel('Step', fontsize=12)
                    ax.set_ylabel('Loss', fontsize=12)
                    ax.set_title('Loss Curves: All Tasks (Average)', fontsize=14, fontweight='bold')
                    ax.legend(fontsize=10)
                    ax.grid(True, alpha=0.3)
                    ax.set_yscale('log')
                    
                    plt.tight_layout()
                    plot_path = plot_dir / "loss_curve_all_tasks.png"
                    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"Saved combined loss curve to {plot_path}")
    
    if loss_log_file is not None:
        loss_log_file.close()
        print(f"[INFO] Loss log file closed")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    import strictfire

    strictfire.StrictFire(main)
