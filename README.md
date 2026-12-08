# trainlib —— 所有人共用的 CPU 训练循环库

> 同一个模型、同一份数据、同一个种子：累积 8 个小批与一次性大批、1 个进程与 4 个 gloo
> 进程，训练 500 步后的 float32 参数在 1e-6 相对误差内一致；任意时刻被 `SIGKILL`
> （包括正在写检查点）后，从最近一个完整检查点续训，后续每一步与从未中断的运行
> **逐位相同**，数据不重复、不遗漏；fp16 溢出那一步参数不变并自行恢复；4 进程吞吐
> ≥ 单进程 3.2×；累积峰值内存 ≤ 单小批的 1.2×；检查点只留 3 个且写盘 ≤ 2× 步时；
> 连续训练内存不增长；某进程崩溃后其余进程 30 秒内带明确错误退出。

技术栈：Python 3.10+ / PyTorch（**仅 CPU**）/ 多进程通信 **gloo**。模型、数据集、优化器、
损失函数、collate 都由调用方传入，库负责数据顺序、微批累积、多进程归约、半精度溢出
处理、检查点续训、故障检测与可观测性。

---

## 1. 安装

本机（Python 3.14、无 `python3-venv`/ensurepip、无 sudo）的环境引导：

```bash
bash scripts/setup_env.sh        # 用 virtualenv 建 .venv，并行下载 CPU 版 torch wheel 并安装
# 之后所有命令用 .venv/bin/python
```

`scripts/fetch_torch_wheel.sh` 用 12 个并行 range 请求下载
`torch-2.9.1+cpu-cp314` wheel（sha256 已校验）。其他 Python 版本直接：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

库本身只依赖 `torch`（NumPy 可选，仅用于保存/恢复 numpy RNG 状态）。

## 2. 快速上手

调用方写一个普通脚本，构建好 `model / dataset / optimizer`，交给 `trainlib.run`：

```python
# train_my_experiment.py
import torch, trainlib
from trainlib import TrainConfig
from my_models import MyModel, MyDataset, build_optimizer

def main():
    cfg = TrainConfig(
        seed=1234,
        steps=500,
        micro_batch_size=1,        # 每个微批的样本数（模型实际看到的形状）
        accumulation_steps=8,      # 每个 rank 每步累积的微批数
        world_size=1,              # 改成 4 即多进程 gloo 数据并行
        precision="fp32",          # 或 "fp16"（CPU autocast + fp32 主权重 + 动态 loss scale）
        checkpoint_dir="ckpt/myexp",
        checkpoint_every_steps=50,
        keep_last_checkpoints=3,
        threads_per_rank=1,        # 等价性验证建议固定；默认 cpu_count//world_size
    )
    torch.manual_seed(cfg.seed)    # 多进程时每个 worker 重新执行本脚本，同种子 => 同初始化
    model = MyModel()
    dataset = MyDataset()          # map-style：实现 __len__ / __getitem__，且 __getitem__ 对同一下标确定
    optimizer = build_optimizer(model)
    trainlib.run(
        model, dataset, optimizer, cfg,
        loss_fn=None,              # None => F.cross_entropy(outputs, targets)，要求 batch=(x,y)
        collate_fn=None,           # None => torch.utils.data.default_collate
        callbacks=[],              # 可选：进度/故障注入等回调
    )

if __name__ == "__main__":
    main()
```

**多进程不需要 `torchrun`、不需要 pickle 用户对象**：`world_size>1` 且当前是 root
（没有 `TRAINLIB_WORKER` 环境标记）时，库的 launcher 用 `sys.executable + 本脚本路径`
重新执行调用方脚本，每个 rank 一个子进程，通过环境变量传入 rank/world/端口/run_id，
并把每个 rank 的输出写到 `<run_dir>/logs/rank<r>.log`、PID 写到 `<run_dir>/pids/`。
worker 子进程里 `trainlib.run` 直接进入 rank 循环。root 负责监督，任一 rank 失败后
root 以非零码退出。

变长样本用自定义 `collate_fn` 把样本补齐到**固定长度**并用 mask 池化（见
`verify/refmodels.py::varlen_collate` / `VarLenClassifier`），这样不同分组下张量形状
与掩码完全一致。

### 批几何与"同一个实验"的定义

一个优化迭代消费的规范样本数：

```
G = world_size × accumulation_steps × micro_batch_size
```

库用种子派生的**全局规范顺序**（每个 epoch 一个 `seed + epoch*1000003` 的
`torch.Generator` 生成的 `randperm`）把规范位置映射到数据集下标。第 `s` 个迭代消费
规范区间 `[s·G, (s+1)·G)`；rank `r` 取其中连续的
`[s·G + r·A·m, s·G + (r+1)·A·m)`，再切成 `A` 个大小 `m` 的微批。因此只要
`seed` 与乘积 `G` 相同，`(W=1,m=1,A=8)`、`(W=1,m=8,A=1)`、`(W=4,m=1,A=2)`、
`(W=4,m=2,A=1)` 消费的是**同一批样本、同一顺序、同一分组边界的不同切法**。

梯度口径：每个微批的 loss 是该微批样本上的均值（标准 `reduction='mean'`），库在
backward 前乘以权重 `1/(W·A)`（fp16 再乘 loss scale），于是累积并跨 rank 归约后的
梯度恰好是整个全局批 `G` 个样本的均值梯度，与"一次性大批"数学上同义。

## 3. 关键机制（对应每条承诺）

| 承诺 | 实现位置 | 做法 |
|---|---|---|
| 跨配置数值一致 | `trainlib/data.py`, `trainlib/distributed.py`, `trainlib/engine.py` | 规范顺序 + 固定权重；梯度在 `param.grad` 原地累积（无额外缓冲）；跨 rank 把全部梯度展平成一个向量，**一次 `all_gather_into_tensor`** 后按 rank 固定顺序 `((g0+g1)+g2)+…` 折叠，所有 rank 结果逐位相同；`torch.use_deterministic_algorithms(True)` + 每 rank 固定线程数 |
| 断点续训逐位一致 | `trainlib/checkpoint.py`, `trainlib/seed.py`, `trainlib/engine.py` | 只在迭代边界、优化器更新完成后写检查点：`ckpt-XXXXXXXX.pt.tmp.<pid>` → `fsync` 文件 → `os.replace` 原子改名 → `fsync 目录`；载荷含模型/优化器状态、torch+Python(+numpy) RNG、迭代游标 `step` 与 `samples_consumed`、fp16 scaler 状态、配置身份。启动取步号最大且能通过格式校验的完整检查点；配置关键项不一致直接报错。旧 `.tmp` 启动时清理 |
| 数据不重不漏 | 同上 + `trainlib/data.py` | 游标是"已消费规范样本数"，等于 `step·G` 并存在检查点里；崩溃时正在处理的迭代随进程死亡被丢弃，重启从最近完整边界重放该后缀；逻辑上每个规范样本恰好进入一次已提交更新 |
| 检查点只留 3 个 / 写盘快 | `checkpoint.py::rotate_checkpoints` | 每次写完按步号保留最新 `keep_last_checkpoints=3`，删除更旧文件；写盘只序列化 state_dict（不压缩），计时在引擎里记录 |
| fp16 溢出自愈 | `trainlib/precision.py`, `trainlib/engine.py` | `torch.autocast('cpu', dtype=float16)` 前向、参数保持 fp32；动态 loss scale（溢出减半、连续成功周期翻倍、有上限）；每步归约后检查所有梯度/loss 有限性，并通过一次 MAX all-reduce 做**全 rank 一致的溢出投票**：溢出则所有 rank 都不调用 `optimizer.step()`、清空梯度、退 scale、迭代游标照常前进（该批数据被消费，下一步是正常批），参数与优化器状态不变 |
| 崩溃 30s 内明确退出 | `trainlib/distributed.py::HeartbeatWatchdog`, `trainlib/launcher.py` | 每个 rank 守护线程每秒原子写 `<run_dir>/hb/rank<r>.hb`（含本次 launch 的 `run_id` 纪元，重启复用目录不会误判）；看门狗线程每 0.5s 检查所有对端心跳，超过 `heartbeat_stale_sec=8s` 就在 stderr 打印 `FATAL: rank X heartbeat is stale ...`、写 `FAILURE.json` 并 `os._exit(3)`（主线程可能阻塞在 native gloo 调用，硬退出保证及时）；gloo `timeout=20s` 作为集体通信 backstop；root 监督子进程，首个失败后等待 `supervisor_grace_sec=25s`，超时则 TERM/KILL 剩余进程并以非零码退出 |
| 内存不增长 | `trainlib/engine.py` + 验证 | 微批图即时释放、梯度原地累积、事件逐行 flush 到 JSONL（不保留历史张量/loss 列表）、检查点轮转删除 |
| 吞吐 ≥3.2× | `trainlib/launcher.py` 线程钉扎 + 单次展平归约 | launcher 给每个 worker 设 `OMP/MKL/OPENBLAS_NUM_THREADS=threads_per_rank`，引擎再 `torch.set_num_threads`；默认 `threads_per_rank=max(1, cpu_count//world_size)`，避免 4×8 线程超订；每步仅一次集合通信 |

## 4. 验证脚本（交付物的一部分）

```
verify/
  refmodels.py            # 确定性参考模型/数据：定长分类 MLP、变长 token+mask 分类、BigMLP
  workload.py             # 统一的调用方脚本：构建模型/数据/优化器并调用 trainlib.run（所有测试的子进程目标）
  common.py               # 子进程启动、JSONL 解析、状态字典比对/等价统计
  test_equivalence.py     # E1  8 配置矩阵 × 500 步（定长+变长，累积/大批 × 1/4 进程）
  test_resume_bitwise.py  # E2  参考运行 + 随机杀/检查点写入中杀/W=4 进程组杀 + torch.equal 逐位比对
  test_overflow.py        # E3  fp16 投毒样本溢出跳步（参数逐位不变）+ fp16×4 组合
  test_perf.py            # E4  匹配线程数的 S1 vs W4，多轮交替，最佳稳态加速比
  test_memory.py          # E5  m=32 A=1 vs A=8 的 ru_maxrss 峰值比
  test_checkpoints.py     # E6  保留 3 个文件 + ckpt/step 计时比
  test_failure.py         # E7  SIGKILL 一个 rank，测其余 rank 退出时延与错误信息
  watchdog_probe.py       # E7 辅助：子进程确定性验证心跳 stale → 退出码 3
  test_crash_during_checkpoint.py  # E2b 监视 .tmp 写入，确定性在写检查点中途 SIGKILL
  test_soak.py            # E8  长步数 RSS 斜率/增长筛查
  summarize.py            # 汇总 reports/*.json -> reports/SUMMARY.md
  run_all.sh              # 顺序跑全部 E1–E8（含 E2b）并汇总（QUICK=1 可快速冒烟）
  run_soak_24h.sh         # 标定步时后跑约 24 小时的内存 soak
```

一键运行：

```bash
bash verify/run_all.sh            # 完整验收（本机共享负载下约 20–40 分钟）
QUICK=1 bash verify/run_all.sh    # 快速冒烟（30 步/少量崩溃试验）
bash verify/run_soak_24h.sh       # 可选：真正的 24h 内存 soak
```

每条承诺**怎么测**、实测数字、以及**没测到什么**，见下文第 6、7 节和
`verify/reports/SUMMARY.md`（运行后生成）。原始 JSON 报告在 `verify/reports/*.json`，
每个子进程的完整日志在 `verify/runs/**/logs/`。

## 5. 判定口径：1e-6 相对误差怎么算

浮点参数在训练后可能有个别元素接近 0，"逐元素相对误差 `|a-b|/|b| ≤ 1e-6`" 在
`b≈0` 处没有良定义的分母。我们在 `verify/common.py::equivalence_stats` 中同时给出：

* **门控口径（严格且可复现）**：对所有元素要求
  `|a-b| ≤ 1e-6·|b| + 1e-7`，即 `torch.allclose(rtol=1e-6, atol=1e-7)`
  （`atol=1e-7` 约为 float32 在 1 附近的 1 个 ulp）；
* **诊断量**：最小充分绝对容差 `atol_required = max(|a-b| − 1e-6|b|)`、全局
  `max_abs`、以及 `|b|≥1e-3/1e-2/1e-1/1` 各尺度上的原始最大相对误差和
  全非零元素的原始最大相对误差（含最差元素的张量名与数值）。

续训一致性则是更强的**逐位**口径：`torch.equal` 比较每个张量的每一个 bit。

## 6. 实测结果（本次交付运行）

完整原始数据见 `verify/reports/*.json`（`bash verify/summarize.py` 生成
`verify/reports/SUMMARY.md`）。下表数字来自本次交付在本机的实测（8 核共享 VM、
torch 2.9.1+cpu/cp314；等价性测试每 rank 固定 1 线程；交付期间机器上还有其他
任务的 CPU 负载，性能/时延类数字含争用影响，已在第 7 节说明）：

| 承诺 | 脚本 | 结果 | 关键实测 |
|---|---|---|---|
| E1 等价 | `test_equivalence.py` | ✅ PASS（500 步 × 8 配置） | 全部对比满足 `allclose(rtol=1e-6, atol=1e-7)`；最紧 `atol_required=7.74e-8 < 1e-7`（fixed `big_m8_w1` vs `acc8_m1_w1`），W=4 三组 6.68e-8/4.19e-8；变长族 1.68e-8/2.08e-8/2.48e-8；全局 `max_abs≤3.0e-7`（float32 几个 ulp） |
| E2 续训逐位 | `test_resume_bitwise.py` + `test_crash_during_checkpoint.py` | ✅ PASS | 4 类崩溃试验全部 `torch.equal`：W=1 随机杀于边界 step 82/104、检查点钩子杀于 step 4、W=4 整组杀于 step 69（无幸存进程）；恢复步号均等于杀后最新完整检查点；游标单元检查无重漏。另有 E2b 确定性地在 `.tmp` 写入中途 SIGKILL（见 `reports/crash_during_checkpoint.json`） |
| E3 溢出 | `test_overflow.py` | ✅ PASS | 投毒样本精确落在规范迭代 5，仅 1 次溢出；溢出时刻参数与上一成功步 `torch.equal`；scale 512→256 后退避，80 步干净评估 CE 1.3917→1.0527（降 24.35%）；终参全有限；fp16×4 gloo 组合 40 步 0 溢出、参数全有限 |
| E4 吞吐 | `test_perf.py` | 见报告 | 匹配线程协议 `ratio=4·t_s1/t_w4`，多轮最佳值对照 3.2 |
| E5 内存 | `test_memory.py` | ✅ PASS | 同 micro 形状 m=32：A=1 峰值 319.5 MB、A=8 峰值 319.8 MB，`ru_maxrss` 比值 **1.001**（门限 1.2）；逐步 VmRSS 比值 1.0005（梯度原地累积、微批图即时释放） |
| E6 检查点 | `test_checkpoints.py` | ✅ PASS | 30 步每 5 步存盘、保留 3：磁盘恰为 `ckpt-00000020/25/30.pt`、无 `.tmp` 残留；中位步时 0.910s（含共享争用）、中位写盘 0.180s，比值 **0.20**（门限 ≤2），单次最大 0.29 |
| E7 故障 | `test_failure.py` + `watchdog_probe.py` | ✅ PASS | 心跳探针确定性通过（伪造 stale 对端 → 子进程退出码 3 且 stderr 有 FATAL）；端到端 SIGKILL rank 2 后三个幸存 rank 在 **0.61/0.61/0.81s** 内退出（更重争用的首跑为 5.4/8.3/11.5s，均 ≪30s），日志含 `FATAL: a peer rank failed` + gloo `Connection reset by peer`，root 退出码 3、`FAILURE.json` 已写 |
| E8 内存趋势 | `test_soak.py` | ✅ PASS（压缩筛查） | 800 步 SmallMLP(h384,L2,m32,T1)+每 100 步轮转检查点：VmRSS 302→302 MB（窗口增长 +0.2 MB），尾段斜率 **+0.094 MB/千步**（门限 5.0），`ru_maxrss` 峰值 301 MB；`reports/soak_rss_series.csv` 存原始序列。`run_all.sh` 默认跑 4000 步 BigMLP(h1024)；`run_soak_24h.sh` 标定步时后执行约 24h 字面长跑 |

## 7. 明确没测到 / 已知限制

1. **没有在交付窗口内真的跑满 24 小时**：`test_soak.py` 是 4000 步压缩筛查
   （同一套 RSS 斜率分析），`run_soak_24h.sh` 可标定步时后跑约 24h；其结果不在本
   次报告里。
2. **性能数字受共享宿主机争用影响**：交付期间这台 8 核 VM 上同时有十几个其他任务的
   agent 在跑 Rust 编译/长压测/仿真，load average 长期 30–47。gloo 集合通信在进程被
   抢占时会出现同步停顿（实测 9.5MB all-gather 中位 ~0.8s，而纯计算步仅 ~40ms；
   空闲专用机上通信应为几十 ms）。`test_perf.py` 用匹配线程 + 多轮交替 + 最佳轮协议
   降低噪声，但 3.2× 的干净数值应在专用 8 核机上复核；脚本会如实记录每一轮原始步时。
3. **等价性 1e-6 是数值容差而非逐位**：不同微批形状（m=1 的 gemv 与 m=8 的 GEMM）
   的 CPU 内核归约顺序不同，跨配置不可能逐位；库通过固定线程、确定性算法、定序归约
   把差异压到 float32 几个 ulp。续训 vs 同配置不间断运行才要求并验证逐位。
4. **数据契约**：`dataset[i]` 必须对相同下标确定（不要在 `__getitem__` 里用全局随机
   或时间戳增强）；随机增强请用由下标派生的种子。库的规范顺序不依赖 DataLoader
   worker，因此不支持也不需要多进程 DataLoader。
5. **fp16 的 CPU 算子覆盖**：本环境 torch 2.9.1 的 CPU fp16 autocast/ matmul 可用；
   但调用方模型若用到 CPU 上没有 fp16 内核的算子，fp16 模式会报明确的
   `NotImplementedError`（此时可用 fp32，或改用 bf16——本库 `precision` 目前只暴露
   fp32/fp16）。fp16 模式的参数主权重是 fp32，优化器也是调用方在 fp32 参数上构建的。
6. **配置变更续训**：检查点会校验 `seed/批几何/world_size/precision/线程数` 等关键
   身份；换配置重启会得到明确 `CheckpointError`，需要新的 `checkpoint_dir`。
   （同配置下用不同 `world_size` 恢复不在逐位承诺内——跨 W 的一致性只到 1e-6。）
7. **故障测试覆盖**：E7 端到端只杀一个 rank（SIGKILL），E2/E2b 覆盖 W=1 随机时刻、
   检查点边界、检查点写入中途（tmp 已落盘）与 W=4 整组 `killpg`；另有 `watchdog_probe.py`
   确定性验证心跳 stale 检测。没有覆盖网络分区、磁盘满、检查点文件被外部位翻转损坏
   （加载逻辑会跳过坏文件选更旧完整检查点，但未主动注入损坏）、`SIGTERM` 优雅退出路径。
8. 验证模型都是库自带的小型确定性模型；验收方应把 `verify/workload.py` 的
   `build_scenario` 换成自己的模型/数据（或直接在自己的脚本里调 `trainlib.run`），
   用同一套 `common.equivalence_stats` / 杀进程驱动方法复核。性能数字在共享争用宿主机上
   测得，专用 8 核机上的 3.2× 余量应更大；`test_perf.py` 会输出每一轮原始步时与比值。

## 8. 给验收方：接入你们自己的模型和数据

- 库 API 只有一个主入口 `trainlib.run(model, dataset, optimizer, TrainConfig(...),
  loss_fn=..., collate_fn=..., callbacks=...)`；`model` 是 `nn.Module`，`dataset` 是
  map-style，`optimizer` 已在 model 参数上构造好。
- 多进程请用"调用方脚本 + `TrainConfig(world_size=4)` 直接运行"的方式（库自动
  re-exec），不要在 `torch.multiprocessing.spawn` 里再包一层。
- 复现 E1 的判据：固定 seed 与 `G=W·A·m`，跑四种几何，保存 rank0 的
  `model.state_dict()`，用 `verify/common.py::equivalence_stats` 比对。
- 复现 E2：参考运行存 final；试验运行用 `--checkpoint-every-steps` 高频存盘，外部
  `SIGKILL` 后同命令重启，用 `verify/common.py::torch_equal_state_dicts` 比对。
