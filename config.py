"""
全局配置文件 - 集中管理模型超参数与训练/推理常量
"""

# ==================== 全局路径与基础配置 ====================

DATA_DIR = "./data/raw_small_size"
OUTPUTS_ROOT = "./outputs"
CHECKPOINTS_ROOT = "./checkpoints"
DEFAULT_DATASET_PROFILE = "legacy_small"

DATA_START_DATE = "2002-01-01"
DATA_END_DATE = "2023-12-31"
TWODTO3D_DATA_START_DATE = "2019-01-01"
TWODTO3D_DATA_END_DATE = "2023-12-31"

TRAIN_END_DATE = "2021-12-31"
VAL_START_DATE = "2022-01-01"
VAL_END_DATE = "2022-12-31"
TEST_START_DATE = "2023-01-01"
TEST_END_DATE = "2023-12-31"
TOTAL_DAYS = 8035

WINDOW_DAYS = 1
PREDICT_HORIZON_DAYS = 0

SEED = 42

# 可视化范围
LON_RANGE = (110, 118)
LAT_RANGE = (10, 18)
DEPTH_MAX = 300

# 物理参数
DX = 10000.0
DY = 10000.0

# ==================== 范式定义 ====================

PARADIGM_2DTO2D = "2dto2d"
PARADIGM_2DTO3D = "2dto3d"

PARADIGM_2DTO2D_METHODS = {
    "du_unet",
    "joint_du_unet",
    "joint_duvit",
    "b3_depthformer",
    "b4_cplus",
}
PARADIGM_2DTO3D_METHODS = {"2dvar", "modas", "ocean_transformer"}
DIRECT_OUTPUT_METHODS = {"joint_du_unet", "joint_duvit", "b4_cplus"}

# 指定 26 层深度（旧参数， 单位 m）
DEPTH_LEVELS_26M = [
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    65, 70, 80, 90, 100, 125, 150, 175, 200, 225, 250, 275, 300
]

# Du_Unet 使用 5-300m 共 25 层，每层、每个变量训练一个独立 2D->2D 模型。
DEPTH_LEVELS_25M = DEPTH_LEVELS_26M[1:]

# GLORYS12V1 Global Ocean Physics Reanalysis 原生深度层，单位 m。
GLORYS12V1_DEPTH_LEVELS_28M = [
    0.494025, 1.541375, 2.645669, 3.819495, 5.078224, 6.440614,
    7.929560, 9.572997, 11.405000, 13.467140, 15.810070, 18.495560,
    21.598820, 25.211410, 29.444730, 34.434150, 40.344050, 47.373690,
    55.764290, 65.807270, 77.853850, 92.326070, 109.729300,
    130.666000, 155.850700, 186.125600, 222.475200, 266.040300,
]

# B1、B2、B4 直接使用调用者提供的实验目录。
def get_output_dir(
    paradigm, method, base_dir=OUTPUTS_ROOT, target_var=None, *, legacy_layout=False
):
    if (
        paradigm == PARADIGM_2DTO2D
        and method.lower() in DIRECT_OUTPUT_METHODS
        and not legacy_layout
    ):
        return str(base_dir)
    path = f"{base_dir}/{paradigm}/{method}"
    if target_var:
        path = f"{path}/{target_var}"
    return path


def get_checkpoint_dir(
    paradigm, method, base_dir=CHECKPOINTS_ROOT, target_var=None, *, legacy_layout=False
):
    return get_output_dir(paradigm, method, base_dir, target_var, legacy_layout=legacy_layout)


# ==================== 数据文件管理 ====================

# Du_Unet 海表输入与温盐真值（默认都从 DATA_DIR 读取）
TWODTO2D_SST_FILENAME = "SST_2002-01-01_2023-12-31_10_18_110_118.npy"
TWODTO2D_SSH_FILENAME = "SSH_2002-01-01_2023-12-31_10_18_110_118.npy"
TWODTO2D_SSS_FILENAME = "SSS_2002-01-01_2023-12-31_10_18_110_118.npy"
TWODTO2D_TARGET_FILENAMES = {
    "temperature": "T-FIELD_2002-01-01_2023-12-31_10_18_110_118.npy",
    "salinity": "S-FIELD_2002-01-01_2023-12-31_10_18_110_118.npy",
}

DATASET_PROFILES = {
    "legacy_small": {
        "description": "旧 10-18N, 110-118E 小区域实验；SST 160x160，SSH/SSS/target 64x64。",
        "data_dir": DATA_DIR,
        "lon_range": (110, 118),
        "lat_range": (10, 18),
        "depth_levels": DEPTH_LEVELS_25M,
        "sst_filename": TWODTO2D_SST_FILENAME,
        "ssh_filename": TWODTO2D_SSH_FILENAME,
        "sss_filename": TWODTO2D_SSS_FILENAME,
        "target_filenames": TWODTO2D_TARGET_FILENAMES,
    },
    "glorys12v1_all_size": {
        "description": "0-24N, 105-121E 大区域实验；T-Field 保留 GLORYS12V1 1/12 度原生网格。",
        "data_dir": "./data/raw_all_size",
        "lon_range": (105, 121),
        "lat_range": (0, 24),
        "depth_levels": GLORYS12V1_DEPTH_LEVELS_28M,
        "sst_filename": "SST_2002-01-01_2023-12-31_0_24_105_121.npy",
        "ssh_filename": "SSH_2002-01-01_2023-12-31_0_24_105_121.npy",
        "sss_filename": "SSS_2002-01-01_2023-12-31_0_24_105_121.npy",
        "target_filenames": {
            "temperature": "T-FIELD_2002-01-01_2023-12-31_0_24_105_121_0-300.npy",
            "salinity": "S-FIELD_2002-01-01_2023-12-31_0_24_105_121_0-300.npy",
        },
    },
}


def dataset_profile_names():
    return sorted(DATASET_PROFILES)


def get_dataset_profile(profile_name=None):
    name = profile_name or DEFAULT_DATASET_PROFILE
    if name not in DATASET_PROFILES:
        raise ValueError(
            f"未知 dataset profile: {name}，可选：{', '.join(dataset_profile_names())}"
        )
    return DATASET_PROFILES[name]


def get_2dto2d_filenames(target_var, dataset_profile=None):
    profile = get_dataset_profile(dataset_profile)
    target_filenames = profile["target_filenames"]
    if target_var not in target_filenames:
        raise ValueError(
            f"profile={dataset_profile or DEFAULT_DATASET_PROFILE} 不支持 target_var={target_var}"
        )
    return {
        "sst": profile["sst_filename"],
        "ssh": profile["ssh_filename"],
        "sss": profile["sss_filename"],
        "target": target_filenames[target_var],
    }


def get_2dto2d_depth_levels(dataset_profile=None):
    return list(get_dataset_profile(dataset_profile)["depth_levels"])


def get_2dto2d_lon_lat_range(dataset_profile=None):
    profile = get_dataset_profile(dataset_profile)
    return profile["lon_range"], profile["lat_range"]

# 2dto3d 旧流程暂时保持原始 2019-2023 数据文件。
TWODTO3D_SURFACE_FILENAME = "sla_sss_2019-01-01_2023-12-31_10_18_110_118.npy"
TWODTO3D_TARGET_FILENAME = "sws_2019-01-01_2023-12-31_10_18_110_118_0-300.npy"

# ==================== Du_Unet（2dto2d） ====================

DU_UNET_EPOCHS = 20
DU_UNET_BATCH_SIZE = 32
DU_UNET_LR = 1e-3
DU_UNET_WEIGHT_DECAY = 1e-5
DU_UNET_PATIENCE = 10

DU_UNET_CKPT_NAME_TEMPLATE = "Du_Unet_{target_var}_depth{depth_m}m_best.pth"
DU_UNET_HISTORY_NAME_TEMPLATE = "training_history_Du_Unet_{target_var}_depth{depth_m}m.npz"
DU_UNET_LOSS_CURVE_TEMPLATE = "loss_Du_Unet_{target_var}_depth{depth_m}m.png"

# B1：与 Du_Unet 使用相同输入和卷积骨干，但一个模型联合输出所选深度。
JOINT_DU_UNET_CKPT_NAME_TEMPLATE = (
    "Joint_Du_Unet_{target_var}_{depth_tag}_best.pth"
)
JOINT_DU_UNET_HISTORY_NAME_TEMPLATE = (
    "training_history_Joint_Du_Unet_{target_var}_{depth_tag}.npz"
)
JOINT_DU_UNET_LOSS_CURVE_TEMPLATE = (
    "loss_Joint_Du_Unet_{target_var}_{depth_tag}.png"
)

# B2：在B1联合输出骨干的两个卷积瓶颈中加入空间ViT；暂不启用跳连注意力。
JOINT_DUVIT_CKPT_NAME_TEMPLATE = (
    "Joint_DUViT_{target_var}_{depth_tag}_best.pth"
)
JOINT_DUVIT_HISTORY_NAME_TEMPLATE = (
    "training_history_Joint_DUViT_{target_var}_{depth_tag}.npz"
)
JOINT_DUVIT_LOSS_CURVE_TEMPLATE = (
    "loss_Joint_DUViT_{target_var}_{depth_tag}.png"
)

JOINT_DUVIT_SST_EMBED_DIM = 256
JOINT_DUVIT_SST_PATCH_SIZE = 1
JOINT_DUVIT_SST_NUM_HEADS = 8
JOINT_DUVIT_SST_NUM_LAYERS = 2
JOINT_DUVIT_SST_MAX_TOKENS = 256
JOINT_DUVIT_SURFACE_EMBED_DIM = 128
JOINT_DUVIT_SURFACE_PATCH_SIZE = 2
JOINT_DUVIT_SURFACE_NUM_HEADS = 4
JOINT_DUVIT_SURFACE_NUM_LAYERS = 2
JOINT_DUVIT_SURFACE_MAX_TOKENS = 512
JOINT_DUVIT_MLP_RATIO = 4
JOINT_DUVIT_DROPOUT = 0.1

# B3：BOS启动的深度自回归Transformer。当前主实验先使用六个指定深度，
# 深度数量和实际米数仍由 --depth-indices 动态传入，不固化在模型中。
B3_DEPTHFORMER_CKPT_NAME_TEMPLATE = (
    "B3_DepthFormer_{target_var}_{depth_tag}_best.pth"
)
B3_DEPTHFORMER_HISTORY_NAME_TEMPLATE = (
    "training_history_B3_DepthFormer_{target_var}_{depth_tag}.npz"
)
B3_DEPTHFORMER_LOSS_CURVE_TEMPLATE = (
    "loss_B3_DepthFormer_{target_var}_{depth_tag}.png"
)

B3_DEPTHFORMER_D_MODEL = 128
B3_DEPTHFORMER_NHEAD = 8
B3_DEPTHFORMER_ENCODER_LAYERS = 4
B3_DEPTHFORMER_DECODER_LAYERS = 3
B3_DEPTHFORMER_DIM_FF = 512
B3_DEPTHFORMER_DROPOUT = 0.1
B3_DEPTHFORMER_SST_PATCH_SIZE = 16
B3_DEPTHFORMER_SURFACE_PATCH_SIZE = 4
B3_DEPTHFORMER_OUTPUT_PATCH_SIZE = 8
B3_DEPTHFORMER_REFINEMENT_CHANNELS = 32
B3_DEPTHFORMER_BASE_GRID_SIZE = (16, 16)

B3_DEPTHFORMER_EPOCHS = 50
B3_DEPTHFORMER_BATCH_SIZE = 16
B3_DEPTHFORMER_LR = 1e-4
B3_DEPTHFORMER_WEIGHT_DECAY = 1e-4
B3_DEPTHFORMER_PATIENCE = 10
B3_DEPTHFORMER_TEACHER_FORCING_START = 1.0
B3_DEPTHFORMER_TEACHER_FORCING_END = 0.5
B3_DEPTHFORMER_TEACHER_FORCING_DECAY_EPOCHS = 30

# B4：C+ 原生网格浅层编码、单次坐标重网格、/8共享金字塔，
# 保留 B3 Surface/Depth Transformer 与 memory cross-attention。
B4_CPLUS_CKPT_NAME_TEMPLATE = "B4_CPlus_{target_var}_{depth_tag}_best.pth"
B4_CPLUS_HISTORY_NAME_TEMPLATE = (
    "training_history_B4_CPlus_{target_var}_{depth_tag}.npz"
)
B4_CPLUS_LOSS_CURVE_TEMPLATE = "loss_B4_CPlus_{target_var}_{depth_tag}.png"
B4_CPLUS_D_MODEL = 128
B4_CPLUS_NHEAD = 8
B4_CPLUS_ENCODER_LAYERS = 4
B4_CPLUS_DECODER_LAYERS = 3
B4_CPLUS_DIM_FF = 512
B4_CPLUS_DROPOUT = 0.1
B4_CPLUS_NATIVE_BASE_CHANNELS = 32
B4_CPLUS_FUSION_CHANNELS = 64
B4_CPLUS_OUTPUT_PATCH_SIZE = 8
B4_CPLUS_BASE_GRID_SIZE = (16, 16)
B4_CPLUS_EPOCHS = 50
B4_CPLUS_BATCH_SIZE = 16
B4_CPLUS_LR = 1e-4
B4_CPLUS_WEIGHT_DECAY = 1e-4
B4_CPLUS_PATIENCE = 10
B4_CPLUS_TEACHER_FORCING_START = 1.0
B4_CPLUS_TEACHER_FORCING_END = 0.5
B4_CPLUS_TEACHER_FORCING_DECAY_EPOCHS = 30


def joint_du_unet_depth_tag(depth_indices, total_num_depths):
    """为联合输出的原始深度索引生成不会相互覆盖的文件标签。"""
    total_num_depths = int(total_num_depths)
    indices = [int(idx) for idx in depth_indices]
    if total_num_depths <= 0:
        raise ValueError("total_num_depths 必须大于 0")
    if not indices:
        raise ValueError("depth_indices 不能为空")
    if len(set(indices)) != len(indices):
        raise ValueError(f"depth_indices 不能重复: {indices}")
    if any(idx < 0 or idx >= total_num_depths for idx in indices):
        raise ValueError(
            f"depth_indices 越界: {indices}；数据集共 {total_num_depths} 层"
        )
    if indices == list(range(total_num_depths)):
        return f"{total_num_depths}depths"
    index_text = "-".join(str(idx) for idx in indices)
    return f"idx{index_text}_{len(indices)}depths"

# ==================== 2dvar（2dto3d） ====================

VAR2D_DEFAULT_C_DEPTH = len(DEPTH_LEVELS_26M)
VAR2D_SLA_VAR = 0.01 ** 2
VAR2D_SSS_VAR = 0.1 ** 2
VAR2D_BG_WEIGHT = 1e-3
VAR2D_MAXITER = 50
VAR2D_GTOL = 1e-4

# ==================== MODAS（2dto3d） ====================

MODAS_RIDGE = 1e-6

# ==================== OceanTransformer（2dto3d） ====================

TWODTO3D_IN_CHANNELS = 4
TWODTO3D_NUM_DEPTHS = 10
TWODTO3D_DEPTH_LEVELS = [0, 10, 50, 100, 200, 300, 500, 700, 850, 1000]
TWODTO3D_OUT_VARS = 2

TWODTO3D_D_MODEL = 128
TWODTO3D_NHEAD = 8
TWODTO3D_SPATIAL_LAYERS = 4
TWODTO3D_DEPTH_LAYERS = 2
TWODTO3D_DIM_FF = 512

TWODTO3D_LAMBDA_HYDRO = 0.01
TWODTO3D_LAMBDA_STRAT = 0.1

TWODTO3D_EPOCHS = 50
TWODTO3D_BATCH_SIZE = 4
TWODTO3D_LR = 1e-4
TWODTO3D_WEIGHT_DECAY = 1e-5
TWODTO3D_PATIENCE = 10

# ==================== 推理/可视化默认项 ====================

INFER_DEFAULT_TARGET_LEVEL = 10
INFER_PROFILE_METRIC = "rmse"
INFER_PROFILE_ZMAX = DEPTH_MAX
