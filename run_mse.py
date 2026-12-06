# -*- coding: utf-8 -*-
import sys, os, yaml, torch, random
import numpy as np

sys.path.insert(0, r"F:\海况预测\model\ZY-Model-0907")
os.chdir(r"F:\海况预测\model\ZY-Model-0907")

from experiments.exp_main_V4_tuning import Exp_Main

fix_seed = 1024
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

# 读yaml
with open(r"config\3000_12250_cacnetcondgate_mse.yaml", 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# 转成namespace-like
class Args:
    pass

args = Args()
for k, v in cfg.items():
    setattr(args, k, v)

# 补缺失的
args.model_name = args.model_name
args.dropout = cfg.get('dropout', 0.1)
args.use_gpu = True
args.gpu = 0
args.use_multi_gpu = False
args.devices = '0'
args.is_training = 1
args.do_predict = False
args.test_flop = False
args.output_attention = False
args.checkpoints = r"F:\海况预测\model\ZY-Model-0907\checkpoints/"

print("loss =", args.loss)
print("model_id =", args.model_id)

exp = Exp_Main(args)
setting = f"{args.model_id}_{args.model_name}_ft{args.features}_sl{args.seq_len}_pl{args.pred_len}_1"
print(f">>>>>>>start training: {setting}")
exp.train(setting)
print(f">>>>>>>testing: {setting}")
exp.test(setting)
print("Done!")
