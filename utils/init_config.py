import yaml
import os
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict, fields, field  # 用 dataclass 更优雅地管理参数（可选）

# ------------------------------ 核心配置：需要保存的参数白名单 ------------------------------
SAVE_PARAMS_WHITELIST: List[str] = [
    # 1. 基础配置（模型标识）
    'model_id', 'model_name', 
    # 2. 数据加载配置（数据路径、任务类型等）
    'data', 'root_path', 'data_path', 'features', 'target', 'freq', 'checkpoints',
    'checkpoint_path', 'scale_path', 'metric_individual',
    # 3. 预测任务配置（序列长度相关）
    'seq_len', 'label_len', 'pred_len',
    # 4. 模型结构配置（网络参数）
    'enc_in', 'dec_in', 'c_out', 'd_model', 'n_heads', 'e_layers', 'd_layers', 'd_ff',
    'moving_avg', 'factor', 'distil', 'dropout', 'embed', 'activation', 'output_attention',
    'patch_len', 'stride', 'revin', 'head_dropout', 'beta', 'ckernel', 'dim_feq', 'dim_pitch', 'bias',
    # 5. DLinear 专属配置
    'individual',
    # 6. iTransformer 专属配置
    'channel_independence', 'inverse', 'class_strategy', 'use_norm',
    # 7. PathFormer 专属配置
    'layer_nums', 'num_experts_list', 'patch_size_list', 'num_nodes', 'k', 'residual_connection',
    'batch_norm', 'metric', 'test_flop', 'memory_layers',
    # 8. Engram 专属配置
    'seed', 'max_ngram_size', 'n_head_per_ngram', 'n_embed_per_ngram', 'pad_id', 
    'shortcov_kernel_size', 'hc_mult', 'lsh_n_bits', 'engram_layer_ids', 'engram_vocab_size', 'lambda_anchor',
    # 9. Loss 配置
    'alpha', 'gamma',
    # 9.1 DirectedMoE 专属配置
    'num_directed_experts',
    # 9.1 PULSE 专属配置
    'time_dim', 'dsa', 'dsb', 'ksize', 'inv_len', 'patch_size',
    # 10. 优化器配置
    'num_workers', 'train_epochs', 'batch_size', 'patience', 'learning_rate',
    'weight_decay', 'lradj', 'use_amp', 'itr', 'pct_start',
    # 11. 预测专属配置
    'output_path', 'interpolate',
    # 12. GPU 基础配置（设备相关）
    'use_gpu', 'gpu', 'use_multi_gpu', 'devices'
]

@dataclass
class ModelConfig:
    """模型配置类，统一管理所有参数（默认值 + 类型约束）"""
    # 模式相关（train/predict/finetune）
    mode: str = 'train' # 可选：train, predict, finetune

    # 基础配置
    model_id: str = 'TIDE_v1'
    model_name: str = 'Dlinear'  # 可选：iTransformer, Dlinear

    # 数据加载配置
    data: str = 'custom'
    root_path: str = './data/electricity/'
    data_path: Union[str, List[str]] = 'electricity.csv'
    features: str = 'M'  # 可选：M(多变量预测多变量), S(单变量预测单变量), MS(多变量预测单变量)
    target: str = 'target'
    freq: str = 'h'  # 时间频率：s/t/h/d/b/w/m 等
    checkpoints: str = './checkpoints/'
    checkpoint_path: Optional[str] = None
    scale_path: Optional[str] = None
    metric_individual: bool = False

    # 预测任务配置
    seq_len: int = 1008
    label_len: int = 864
    pred_len: int = 144

    # 模型结构配置
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 1
    d_ff: int = 2048
    moving_avg: int = 25
    factor: int = 3
    distil: bool = True  # 是否使用 distilling（原 action='store_false' 等价于默认 True）
    dropout: float = 0.1
    embed: str = 'timeF'  # 可选：timeF, fixed, learned
    activation: str = 'gelu'
    output_attention: bool = False
    patch_len: int = 96
    stride: int = 8
    revin: int = 1
    head_dropout: float = 0.0
    beta: float = 1.0
    ckernel: int = 3
    dim_feq: int = 32
    dim_pitch: int = 32
    bias: bool = False

    # 优化器配置
    num_workers: int = 10
    train_epochs: int = 10
    batch_size: int = 32
    patience: int = 3
    learning_rate: float = 0.0005
    weight_decay: float = 0.0
    # loss: str = 'MaxErrorConstrainedLoss'
    loss: str = 'MSE'
    lradj: str = 'type1'
    use_amp: bool = False
    itr: int = 1
    pct_start: float = 0.4

    # GPU 配置
    use_gpu: bool = True
    gpu: int = 0
    use_multi_gpu: bool = False
    devices: str = '0'

    # DLinear 专属配置
    individual: bool = False

    # iTransformer 专属配置
    channel_independence: bool = False
    inverse: bool = True  # 原 action='store_true' 等价于默认 True
    class_strategy: str = 'projection'  # 可选：projection/average/cls_token
    use_norm: bool = True  # 原 type=int 改为 bool，更合理

    # PathFormer 专属配置
    layer_nums: int = 3
    num_experts_list: List[int] = field(default_factory=lambda: [4, 4, 4])
    patch_size_list: List[int] = field(default_factory=lambda: [16, 8, 8, 16, 8, 8, 4, 4])
    num_nodes: int = 1
    k: int = 1
    residual_connection: bool = True
    batch_norm: int = 0
    metric: str = 'mae'
    test_flop: bool = False
    memory_layers: List[int] = field(default_factory=lambda: [])

    # Engram 专属配置
    seed: int = 0
    max_ngram_size: int = 3
    n_head_per_ngram: int = 4
    n_embed_per_ngram: int = 64
    pad_id: int = 0
    shortcov_kernel_size: int = 4
    hc_mult: int = 4
    lsh_n_bits: int = 16
    engram_layer_ids: List[int] = field(default_factory=lambda: [1])
    engram_vocab_size: Optional[List[int]] = field(default_factory=lambda: [65536, 65536])
    lambda_anchor: float = 0.1

    # Loss 配置
    alpha: float = 1.5
    gamma: float = 2.0

    # DirectedMoE 专属配置
    num_directed_experts: int = 3

    # PULSE 专属配置
    time_dim: int = 2
    dsa: int = 4
    dsb: int = 1
    ksize: int = 5
    inv_len: int = 24
    patch_size: int = 8

    # XLinear 专属配置
    t_ff: int = 128
    c_ff: int = 128
    usenorm: bool = True
    embed_dropout: float = 0.1
    head_dropout: float = 0.1
    t_dropout: float = 0.1
    c_dropout: float = 0.1

    # 预测专属配置
    output_path: Optional[str] = None
    interpolate: Optional[bool] = None


# ------------------------------ 配置保存/加载工具函数 ------------------------------
def save_config_to_yaml(config: ModelConfig, folder_path: str = "./config") -> None:
    """
    将配置保存为 YAML 文件（按白名单过滤）
    
    Args:
        config: ModelConfig 实例
        folder_path: 保存文件夹路径
    """
    os.makedirs(folder_path, exist_ok=True)
    save_path = os.path.join(folder_path, f"{config.model_id}.yaml")
    
    # 将 dataclass 转为字典，按白名单过滤
    config_dict = asdict(config)
    core_config_dict = {key: config_dict[key] for key in SAVE_PARAMS_WHITELIST if key in config_dict}
    
    # 写入 YAML
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.dump(
            core_config_dict,
            f,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
            indent=2
        )
    print(f"已保存配置文件：{save_path}")


def load_config_from_yaml(model_id: str, folder_path: str = "./config") -> Dict[str, Any]:
    """
    从 YAML 文件加载配置（返回字典）
    
    Args:
        model_id: 模型 ID
        folder_path: 配置文件夹路径
    
    Returns:
        加载的配置字典（无配置文件则返回空字典）
    """
    save_path = os.path.join(folder_path, f"{model_id}.yaml")
    config_dict: Dict[str, Any] = {}
    
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}
        print(f"已加载配置文件：{save_path}")
    else:
        print(f"配置文件 {save_path} 不存在，使用默认参数")
    
    return config_dict


# ------------------------------ 初始化配置（核心函数） ------------------------------
def init_config(mode, model_id, custom_config: Optional[Dict[str, Any]] = None) -> ModelConfig:
    """
    初始化配置（默认参数 + 配置文件 + 自定义参数，优先级：自定义 > 配置文件 > 默认）
    
    Args:
        mode: 运行模式（train/predict/finetune）
        model_id: 模型 ID（必须指定）
        custom_config: 自定义参数（如 {'lr': 0.001, 'batch_size': 64}），可选
    
    Returns:
        最终的 ModelConfig 实例
    """
    print(f"当前模式：{mode}，模型ID：{model_id}")
    custom_config = custom_config or {}  # 处理 None 情况

    # 1. 加载配置文件
    yaml_config = load_config_from_yaml(model_id)

    # 2. 合并参数优先级：自定义参数 > 配置文件 > 默认参数
    merged_config = {**yaml_config, **custom_config}  # 字典合并，后面的覆盖前面的
    merged_config['model_id'] = model_id  # 强制使用传入的 model_id（避免配置文件中不一致）
    merged_config['mode'] = mode

    # 3. 过滤无效参数
    valid_fields = {f.name for f in fields(ModelConfig)}
    merged_config = {k: v for k, v in merged_config.items() if k in valid_fields}

    # 4. 创建 ModelConfig 实例
    config = ModelConfig(**merged_config)

    # 5. 训练模式：保存配置到 YAML；预测/微调：不保存（使用训练时的配置）
    if mode == 'train':
        save_config_to_yaml(config)

    return config
