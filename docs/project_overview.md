# Project Overview / 项目概览

## 中文

SparseWM / DRSM 是一个 Stage A visual world model 原型。项目不直接从 pixel 预测 pixel，而是在离线 Atari random data 上使用 cached DINO patch features，训练模型预测下一帧 DINO patch features、reward、continue 和 value。

研究脉络如下：

1. **Stage A DINO-feature WM**  
   使用 `P_t = Adapter(DINO(o_t))` 作为当前视觉表示，目标来自 target EMA adapter。核心指标是 feature cosine loss、local correspondence loss 和 open-loop rollout feature loss。

2. **final 七组 baseline**  
   比较 `cls_only`、`current_only`、`full_history`、`random_k`、`structural_only`、`structural_random_k`、`structural_random_k_fixed_indices_rollout`。这些实验用于判断历史 memory 是否必要、hard top-k selector 是否稳定、以及 token efficiency 的代价。

3. **hard selector drift**  
   Seaquest 中 `structural_random_k` 在 autoregressive rollout 中不稳定，而 fixed-indices rollout 能缓解。这说明 hard patch selector 在 predicted features 上反复选择时可能发生 identity drift。

4. **slot_final v1**  
   v1 把历史 memory 从 patch indices 改为 latent slots：dynamic slots `S` 和 global slots `g`。当前 dense `P_t` 仍进入 predictor，预测只使用 `S_{t-1}, g_{t-1}`，更新后的 `S_t, g_t` 只给下一步使用。

5. **eval memory ablation**  
   v1 ablation 显示 `zero_Sg` 或 `zero_g` 会伤害性能，说明 memory presence 有用；但 `shuffle_Sg` 伤害很小，说明 memory content weakly sample-specific。

6. **v2 motivation**  
   v2 引入 competitive slot update、mean-pool GRU global memory、train-only current patch dropout 和 memory-only auxiliary loss，目标是让 memory content 更样本相关、时间相关，而不是只作为非零上下文 token。

## English Summary

SparseWM / DRSM is a Stage A visual world-model prototype trained on cached DINO patch features from offline Atari random data. It studies how to keep dense current perception while compressing historical context into sparse patch memory or latent memory slots. Final baselines reveal hard-selector drift during rollout; slot_final v1 shows useful memory presence but weak sample-specific memory content. Slot v2 is designed to improve content-specific latent memory.
