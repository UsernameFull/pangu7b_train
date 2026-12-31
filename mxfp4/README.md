# openPangu-Embedded-7B · rotfull

原始单机八卡作业完成了 1,000 次全参数更新。第 5–10 步按每步八卡最长耗时计，平均 2.3230 秒，吞吐 112,847.56 tokens/s，**BF16 等效 MFU 为 156.20%**。与 FSDPTurbo 逐步对齐后，千步平均绝对相对 loss 误差为 0.9715%。这些数值来自原始作业，新加的 torchrun 入口尚未在八卡上复测。

主干投影前向使用 MXFP8，反向使用 MXFP4。输出头 dX 保留 MXFP8。门控输入梯度按 128 通道旋转，打包、梯度累加和分片 AdamW 更新使用独立计算流。序列长 4,096，每卡微批 1，累积 8 次，全局批量 64。MFU 分母按单卡 BF16 峰值 432 TFLOPS 计算。

## 运行

在仓库根目录执行。使用单机 Linux、8 张 Ascend 950DT（物理设备 0–7）、HCCL 和可读取的 `/usr/local/dcmi/libdcmi.so`。原环境为 CANN 9.2.0、PyTorch 2.10.0+cpu 和 torch_npu 2.10.0.post7。先加载 CANN 环境，安装匹配的运行时和 Python 3.11 或更高版本。

按上游许可将 [模型](https://www.modelscope.cn/models/FreedomIntelligence/openPangu-Embedded-7B) 放到 `/work/models/openPangu-Embedded-7B`，包括配置、tokenizer.model、safetensors 索引和分片。以下命令使用独立的输入目录，已备好匹配的 train.i32 时可跳过下载和打包。

```bash
python -m pip install numpy safetensors requests pyarrow sentencepiece
mkdir -p /work/inputs-pangu-10bt-v1
python mxfp4/fetch.py /work/inputs-pangu-10bt-v1
python mxfp4/pack.py /work/inputs-pangu-10bt-v1 --tokenizer /work/models/openPangu-Embedded-7B/tokenizer.model
```

每次指定新的输出目录。可用 `--steps 10` 做启动检查，千步验收使用以下命令。

```bash
export PYTHONHASHSEED=42 HCCL_DETERMINISTIC=true CLOSE_MATMUL_K_SHIFT=1
export MM_FSDP_BACKEND=pytorch
torchrun --standalone --nproc-per-node=8 mxfp4/launch.py /work/runs/rotfull-001 --steps 1000
```

`worker.py` 校验输入摘要并运行计时，每卡将逐步 loss、耗时、更新次数及 MFU 写入 `rank-<编号>/result.json`。板级显存采样保存在输出目录的 `board.json`。复算误差需要另备同输入、同顺序的 FSDPTurbo 基线 loss。

## 源码校验

原作业的六个训练文件按文件名排序，以 UTF-8 原文（含换行）组成紧凑 JSON，SHA-256 为 `4bc29bde8149d8e2c5c40f6c9f51cffe437f4af7349d227cfaf0a892136ef47a`。可在仓库根目录执行以下命令，无需 NPU。

```bash
python - <<'PY'
import hashlib, json
from pathlib import Path

names = "engine.py loss.py optimizer.py pangu.py precision.py variant.json".split()
files = {name: (Path("mxfp4") / name).read_bytes().decode() for name in names}
raw = json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
print(hashlib.sha256(raw).hexdigest())
PY
```
