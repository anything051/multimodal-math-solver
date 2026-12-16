# CMM-Math A10 评测运行手册

本流程在 ModelScope 魔搭 A10（24 GB）实例执行。仓库、模型、数据、断点和报告全部放在持久化 `/mnt/workspace`；不要把数据或权重复制进 Git。

## 1. 开实例并确认额度

1. 登录魔搭中国站，绑定阿里云账号并完成实名认证。
2. 在账号页确认 36 小时一次性免费额度已到账后再开机；任务卡记录的额度用完不刷新。
3. 本卡记录的单次最长运行约 10 小时、闲置约 1 小时自动关停、额度按墙钟时间消耗（闲置也计时）。这些是任务卡提供的信息，账号页如有差异以账号页为准，并把实际显示记录到最终报告的 `account_quota_note`。
4. 评测结束后手动关机，避免闲置消耗额度。若实例重启，重新激活环境后直接重跑同一 `run_eval.py` 命令；预测文件按题目 ID 续跑。

## 2. 初始化持久化目录与仓库

在实例终端执行：

```bash
mkdir -p /mnt/workspace
cd /mnt/workspace
git clone --single-branch --branch sol/cmm-math-eval-package \
  https://github.com/anything051/multimodal-math-solver.git repo
cd /mnt/workspace/repo
python3 --version  # 使用 Python 3.11 或更新版本
python3 -m venv /mnt/workspace/venv
source /mnt/workspace/venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-a10.txt
```

中文题干渲染需要 Noto Sans CJK SC。Ubuntu 系实例可执行 `sudo apt-get update && sudo apt-get install -y fonts-noto-cjk`；随后在运行准备脚本的 shell 中明确配置字体路径：

```bash
export CMM_EVAL_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
test -f "$CMM_EVAL_FONT"
```

若镜像字体路径不同，将变量设为实际字体文件路径。渲染器不会自动遍历用户目录查找字体。

`transformers==4.55.0`、`accelerate==1.10.1` 等版本沿用仓库依赖。原仓库未记录比赛时的 PyTorch 版本，本手册固定 `torch==2.8.0` 以便复现；该版本与比赛镜像一致性未核实。安装后先记录 `python -c 'import torch; print(torch.__version__, torch.version.cuda)'` 和实例 CUDA 信息。

## 3. 下载权重到持久化目录

模型来源沿用仓库 README 和下载脚本：`AIDC-AI/Ovis2.5-2B`、`Qwen/Qwen2.5-Math-1.5B-Instruct`。预计权重合计约 8.2 GB（任务卡估算，未在本卡实测）。

```bash
cd /mnt/workspace/repo
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(repo_id="AIDC-AI/Ovis2.5-2B", local_dir="/mnt/workspace/repo/model")
snapshot_download(repo_id="Qwen/Qwen2.5-Math-1.5B-Instruct", local_dir="/mnt/workspace/repo/model_math")
PY
```

## 4. 本地 CPU mock 冒烟

此步骤只用小型构造题，不下载 CMM-Math 全集、不加载模型，也不代表模型准确率：

```bash
cd /mnt/workspace/repo
python -m pip install -r requirements-eval.txt  # 本地 CPU-only 依赖；不会安装 torch/CUDA
python -m eval_package.smoke_mock
```

它会经 `prepare_rows` 生成题图，再由 mock OCR 与固定 `\\boxed{}` mock 答案跑过断点文件和仓库 `eval.py`，验证 JSONL 和报告格式。报告会标记 `mock_run: true`。

## 5. 先跑 10 题真模型冒烟门

仓库 `dataset/` 是小型样例集。下面命令只跑前 10 题，输出单独保存在持久目录；确认模型加载、输出 JSONL、显存和单题耗时正常后才开始 500 题。

```bash
cd /mnt/workspace/repo
python eval_package/run_eval.py \
  --data-dir dataset \
  --input dataset/input.jsonl --gt dataset/gt.jsonl \
  --max-items 10 \
  --smoke-gate \
  --output-dir /mnt/workspace/eval_data/a10-smoke-10 \
  --report-label 'A10 真模型冒烟（仓库 dataset/ 前 10 题）'
```

检查 `report.json`、`ocr_predictions.jsonl`、`predictions.jsonl`、GPU 峰值显存及总耗时。任一模型加载、CUDA、输出格式或图片路径失败时停止全量任务，记录失败题和完整错误；不要用 mock 结果代替真模型冒烟。

## 6. 准备 500 题评测集并运行

准备脚本只读取 Hugging Face `ecnu-icalk/cmm-math` 固定 revision 的 `test_data.jsonl`，不读取训练 JSONL。若清单含图题且没有提供本地图片目录或 ZIP，脚本会按固定 revision 从 Hugging Face 下载 `images.zip` 到系统临时目录 `/tmp/cmm-math-images-<revision>.zip`，并只按已选题目的图片引用提取文件。探活确认该 ZIP 为 277,830,389 字节；它是否还包含训练图片以及全量 ZIP 的实际内容组成未核实。若已准备评测集图片目录，可传 `--image-dir` 跳过 ZIP 下载；可用 `--source hf-mirror` 切换到镜像。

```bash
cd /mnt/workspace/repo
python eval_package/prepare_dataset.py \
  --output-dir /mnt/workspace/eval_data \
  --source huggingface
python eval_package/run_eval.py \
  --data-dir /mnt/workspace/eval_data --validate-only
python eval_package/run_eval.py \
  --data-dir /mnt/workspace/eval_data \
  --output-dir /mnt/workspace/eval_data/run-clean \
  --smoke-gate-report /mnt/workspace/eval_data/a10-smoke-10/smoke_gate.json \
  --account-quota-note '按账号页实际文字记录免费额度与剩余额度' \
  --ocr-batch-size 8 --math-batch-size 16
```

准备结果会包含 `input.jsonl`、`gt.jsonl`、`metadata.jsonl`、`sampling_manifest.json`、`images/`，以及独立的 `robust_input.jsonl`、`robust_gt.jsonl`、`robust_metadata.jsonl`、`images_robust/`。清洁集 500 题和扰动子集 100 题分别运行，避免混合准确率口径：

```bash
python eval_package/run_eval.py \
  --data-dir /mnt/workspace/eval_data \
  --input /mnt/workspace/eval_data/robust_input.jsonl \
  --gt /mnt/workspace/eval_data/robust_gt.jsonl \
  --metadata /mnt/workspace/eval_data/robust_metadata.jsonl \
  --output-dir /mnt/workspace/eval_data/run-robust \
  --smoke-gate-report /mnt/workspace/eval_data/a10-smoke-10/smoke_gate.json \
  --account-quota-note '按账号页实际文字记录免费额度与剩余额度' \
  --report-label 'CMM-Math 评测集 100 题扰动子集准确率' \
  --ocr-batch-size 8 --math-batch-size 16
```

重启后先 `source /mnt/workspace/venv/bin/activate`，再重跑相同命令。OCR 与数学阶段各自按 batch 原子写入 `ocr_predictions.jsonl`、`predictions.jsonl`；检查点带输入、图像、模型目录和参数指纹，匹配时已有题目会跳过，缺失题目会补跑。首次 10 题冒烟和全量运行必须使用不同的输出目录。

## 7. 预计资源、报告和拉回

权重合计约 8.2 GB、峰值显存约 12–14 GB，均为任务卡提供的估算值，尚未实测。500 题全量运行耗时也未实测；粗略预留 2–5 小时，并以 10 题冒烟的实测单题耗时外推。A10 上最终报告要补录真实峰值显存、总耗时、单题耗时和账号页额度；本地报告模板会明确标注 CMM-Math 无拍照噪声、题目覆盖到高中，并将官方 67.2 综合算法得分作为独立来源背景，不与本地准确率混算。

报告目录：

```text
/mnt/workspace/eval_data/run-clean/report.json
/mnt/workspace/eval_data/run-clean/report.md
/mnt/workspace/eval_data/run-robust/report.json
/mnt/workspace/eval_data/run-robust/report.md
```

打包后通过实例文件管理器下载，或在本地 SSH 可达时执行（替换实例信息）：

```bash
scp -P <SSH_PORT> -r <SSH_USER>@<INSTANCE_HOST>:/mnt/workspace/eval_data/run-clean ./cmm-math-run-clean
scp -P <SSH_PORT> -r <SSH_USER>@<INSTANCE_HOST>:/mnt/workspace/eval_data/run-robust ./cmm-math-run-robust
```

## 指标边界

主产物名称为「CMM-Math 评测集 500 题子集（渲染图）准确率」，仅统计可自动判分的选择题和填空题。分析、判断及其他无法自动判分题会过滤。官方 67.2 是任务卡提供的官方综合算法得分，来源时间未核实；不得与本地子集准确率合并或直接比较。CMM-Math 是干净数据集、没有拍照噪声，且覆盖到高中；这与照片识题的真实分布不同。
