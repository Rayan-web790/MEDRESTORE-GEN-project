"""
MedRestore Gen — Test Ablation Routing and Argument Parsing
"""
import sys
import os

CONFIG = {
    "checkpoint_dir": "checkpoints/phase4/model_c",
    "log_dir": "logs/phase4/model_c",
    "viz_dir": "reports/phase4_model_development/visualizations/model_c",
    "lambda_contour": 0.10,
    "accum_steps": 8
}

for lc in [0.00, 0.05, 0.20]:
    cfg = dict(CONFIG)
    suffix = f"lambda_{lc:.2f}"
    tag = f"model_c_{suffix}"
    cfg["checkpoint_dir"] = f"checkpoints/phase4/{tag}"
    cfg["log_dir"] = f"logs/phase4/{tag}"
    cfg["viz_dir"] = f"reports/phase4_model_development/visualizations/{tag}"
    print(f"Lambda: {lc:.2f} | Ckpt: {cfg['checkpoint_dir']} | Log: {cfg['log_dir']}")
