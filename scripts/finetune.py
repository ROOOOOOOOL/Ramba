"""
Finetuning driver for the Ramba hybrid model using ``rt.main``.
"""

from ast import mod
from rt.main import main
from rt.model import Ramba
from rt.tasks import all_tasks, forecast_tasks
import os
tmux_id=os.environ.get("TMUX_ID")

def run_main(id,bs,sd,db,ts,load_path,save_path,A_s="linear"):
    main(
        # misc
        project="rt-tm",
        eval_splits=["val", "test"],
        eval_freq=1_000,
        eval_pow2=False,
        max_eval_steps=40,
        load_ckpt_path=load_path,
        save_ckpt_dir=save_path+"p",
        compile_=True,
        seed=sd,
        # data
        train_tasks=[t for t in all_tasks if (t[0] == db and t[1] == ts)],
        eval_tasks=[t for t in forecast_tasks if (t[0] == db and t[1] == ts)],
        batch_size=bs,
        num_workers=4,
        max_bfs_width=256,
        # optimization
        lr=1e-4,
        wd=0.0,
        lr_schedule=False,
        max_grad_norm=1.0,
        max_steps=2**15 + 1,
        # model
        embedding_model="all-MiniLM-L12-v2",
        d_text=384,
        seq_len=1024,
        num_blocks=12,
        d_model=256,
        num_heads=8,
        d_ff=1024,
        d_state=64,
        d_conv=4,
        mamba_expand=2,
        model_cls=Ramba,
        a_s=A_s,
    )

if __name__ == "__main__":
    run_main(1,32,0,"rel-amazon","user-churn","ckpts_ramba/amazon_user-churn.pt","ckpts_ramba/finetune_amazon_user-churn1")