# pangu7b_train

## MXFP4 训练分支

本分支的 [rotfull 训练代码与启动说明](mxfp4/) 对应八卡千步作业，原始记录第 5–10 步的 BF16 等效 MFU 为 **156.20%**。请使用 `mxfp4/launch.py` 启动。以下根目录脚本和历史指标适用于原 BF16 实现。

在单机 8 张 Ascend NPU 上运行 openPangu-Embedded-7B 全参数训练、断点重启校验和吞吐基准。使用 PyTorch、torch_npu 和 HCCL，不依赖外部实验调度器，不包含自定义算子、模型权重或训练语料。

## 版本选择

| 分支 | 分桶和回传 | 原训练环境单次 MFU |
| --- | --- | --- |
| `main` | 128 MiB，分桶回传后复制；正式保留版 | 88.1173% |
| `experiment/flat128` | 128 MiB，连续缓冲区直接回传 | 88.2816% |
| `experiment/flat256` | 256 MiB，连续缓冲区直接回传；提取时的工作区 | 连接中断，未确认结果 |

前两项是原训练框架的历史测量，不是独立启动脚本的复测结果。连续缓冲区方案相对保留版吞吐提高 0.1864%，低于当时 0.2% 的保留门槛。尚未达到同配置两次独立 MFU 均 ≥90% 的目标。

## 运行环境

- Linux，独占单机 8 张可用的 Ascend 950DT，设备编号 0–7。预先安装匹配的驱动、CANN、PyTorch 和 torch_npu，并加载 CANN 环境。原环境记录为 Python 3.12、PyTorch 2.13.0+cpu、torch_npu 2.13.0、NumPy 2.5.4。
- 安装 `curl` 和 Python 依赖。`requirements.txt` 不安装硬件运行时。请按上游许可获取[模型](https://www.modelscope.cn/models/FreedomIntelligence/openPangu-Embedded-7B)和[数据集](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。模型加载会执行本地快照中的 Python 代码，请先核查来源。
- 模型和语料路径固定为 `/work/model`、`/work/data`。除模型与数据外，输出文件系统需要至少 142 GiB 可用空间且支持硬链接。CPU FP32 校验还需要足够主机内存。

```bash
python -m pip install numpy==2.5.4 -r requirements.txt
mkdir -p /work/model /work/data
python assets/model_snapshot.py /work/model
python assets/model_snapshot.py /work/model --verify-only
```

## 数据准备

在空数据目录执行一次。脚本按 `corpus/source.json` 校验首分片，然后打包前 1600 篇文档；已有成品时用 `python corpus/prepare.py --verify` 重建比对而不覆盖。

```bash
curl -fL --retry 3 -o /work/data/000_00000.parquet \
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet
python corpus/prepare.py
python corpus/audit.py --shard /work/data/000_00000.parquet --out /work/data
```

## 训练、重启与计时

```bash
python run.py /work/runs/run01
```

启动器不申请资源租约；只在已获分配且空闲的八卡上执行。每次使用新输出目录，旧检查点不会自动删除。三个阶段分别创建并退出一组 8 个进程，任一阶段失败即停止：

1. `train`：训练 4 步，第 2 步保存 FP32 主权重、AdamW 分片及 RNG 状态。初始化和第 1 步后用相同权重与保留样本对照 CPU FP32 全词表交叉熵，误差上限 1%。
2. `resume`：恢复第 2 步，重放第 3、4 步。核对样本、步号、loss、梯度及更新范数。
3. `bench`：从原始模型开始，预热 10 步后连续测量 30 个完整更新。以八卡最慢窗口计算步时。查看 `accuracy.json` 和 `bench.0.json` 等文件。需要独立复测时，换新目录重新执行完整命令。

`train.py` 实现训练循环，`native_path.py` 调用原生融合接口，`partition.py` 管理分片更新和通信，`schedule.py` 设置调度参数。固定 BF16 全参、FP32 分片 AdamW、序列长 4096、微批 2、累积 4、全局批量 64。每步 262144 个预测位置；409 个训练块循环取样，首块只用于精度对照。MFU 按每步 12539805560733696 FLOPs 和单卡 432 TFLOP/s 稠密 BF16 峰值计算；其他设备须先核实峰值，不可直接套用。

## 离线测试

```bash
python -B -I -m unittest discover -s tests -v
```

上述单测不需要模型或 NPU。另有 `tests/cpu_training.py` 两进程小模型对照，需装好 PyTorch、torch_npu 和 Transformers，在训练环境执行 `torchrun --standalone --nproc-per-node=2 tests/cpu_training.py`。
