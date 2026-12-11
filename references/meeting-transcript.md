# 仅凭原音生成会议逐字稿

首次在相应的执行环境准备模型。已有缓存可以复用；模型包需要联网下载，后续听写可离线。默认按同一会议内的声音差异编号。

```bash
python -m pip install -r requirements.txt 'sherpa-onnx>=1.13.8,<2'
WITH_QWEN=1 bash scripts/download_models.sh
python scripts/meeting.py --input meeting.mp3 --workdir out --backend both
```

选择 `--backend sensevoice` 可先出快稿；`both` 让 SenseVoice 和 Qwen3-ASR-0.6B 分别听连续语音，再把两份识别结果按声音变化拆成轮次。较新的桌面 CPU 可尝试 `--workers 2 --threads 2`，每个工作线程各需一份模型内存。内存受限的云电脑请保留默认的一个工作线程；中断后用同一个工作目录恢复。Qwen 使用本仓库列明的 0.6B 导出。原件在网盘时，先用执行环境中有权访问的连接下载原文件。可自定义模型路径，见 `meeting.py --help`。已知三位主要参会人时，分别传入 `--main-speaker 姓名`，留空总人数；可能还有临时插话、服务人员或背景对话。名单仅供校订参考，不进入声学聚类，也不把声音编号绑定到姓名。`--num-speakers` 只用于确知全段所有可听说话人总数的情况。

从单声道波形检测语音、换人和重叠；从整场不同位置抽取声音来估计匿名发言人；在双模型模式和快速模式，先按停顿识别连续语音，再借助 SenseVoice 字词时间将文字分到不同人的轮次。这样，插话前后仍有上下文。两模型有增删且换人位置不确定时记录对齐疑点。仅用 Qwen 时按声学轮次听写。短插话、共用麦克风、重叠和声线相似都会影响归属。会内编号不代表真人姓名。短到不能可靠识别的区间保留时间。自动人数也可能有误。

程序打印本次 `transcript.md` 的路径。相邻的 `turns.json` 含起止秒数和机器原文，双模型模式另有 `variants`、`disagreement` 及筛出的 `review.json`。`review-first.json` 单列否定、日期、数量和单位写法有差异的轮次，供助手优先回听；“十元”和“10 元”也可能入选。筛选表不裁决哪种读法正确。缓存按音频、声学模型与人数设置隔离，语音识别每 16 个语音片段保存一个批次，重试时复用完成批次。清理工作目录即可同时清除音频衍生产物。

## 双模型完成后，由当前助手校订整段对话

双模型运行后输出机器稿以及一个 `context-…` 目录。客户只给录音时，从这里继续工作到交付。每个包在原录音时间轴上含约 90 秒的目标轮次和两侧约 12 秒上下文。完整任务逐包处理；需要先验收某一段时可在同一原件上加 `--start-seconds 926 --end-seconds 951`，输出从 926 秒开始的原件时间。分别跑的样本各自重新分人，同号不表示同一人。

1. 读 manifest 和每个 packet。把每个发言轮次的两份听写与相邻问答放在一起读，按自然轮次分组。不同人或短促插话单列；同一身份未证实时保留匿名号、局部「其他声音」、重叠或待确认。给一个人命名只影响证据支持的区间。
2. 对目标索引逐一覆盖，旁边的上下文只读。将一个包的答复存为另一目录下的同名 JSON。每组填写首末索引、校订文本、发言人、依据类别、改动理由和回听标记；无改动也提交已读结果。保留两个模型都漏掉的区间。弱音、陌生插话、金额、日期、否定、姓名及承诺发生冲突时，对照原音。仅凭文字时保留候选并标记回听。ASR 重跑与亲自听到原音应在理由中区分。
3. 示例答复结构如下，其中 packet_id 从输入复制，索引按实际填写：
   ```json
   {"packet_id":"…","groups":[{"first":0,"last":1,"speaker":"待确认","text":"……","basis":"context","reason":"两稿近音，身份仍不清楚","needs_review":true}]}
   ```
4. 执行 `python scripts/context_review.py <context目录> --responses <答复目录>`。读取输出的 `reading.md` 与 `audit.json`。核查表保留原音、原始轮次的摘要校验值、索引范围、时间以及修改理由，与同一代的 `turns.json` 配套使用。缺包、跳行、错包均停止发布。已配置本地大模型适配器时，可追加 `--review-command 程序 参数`，程序逐包从标准输入读取 JSON、向标准输出返回一个 JSON 对象，已验收的答复可在原目录内续跑。也可直接在 `meeting.py --backend both` 的完整命令末尾附加 `--review-command 程序 参数`，一次运行至校订稿。更换校订模型时使用独立的答复目录。默认由当前助手完成，无需另行配置付费接口。

## 单条分歧的核对与旧版编辑文件

1. 从自己刚生成的轮次读取连续上下文。按发言顺序比较两个版本。优先检查人名、产品名、数字、否定、提问与回应，以及一句话里可能出现的换人。不从旧会议、外部转写或聊天里补造本次发言。当前会议没有提供术语表时，保留无法确定的词和备选写法。
2. 遇到意义冲突，可从原音截取该区间前后各几秒，重新听写或有音频能力时回听。两种模型写法一致也可能同错。原音难以裁决时保留机器原文并标记待回听；不能仅凭常识决定谁出席、多少钱或谁负责。
3. 标点、断句与有充分语音或上下文证据的错词可以校订，保留原语、保留实质性犹豫和否定。匿名编号只在有可核实的自我介绍或成员确认时另列姓名对照。没有证据时输出匿名编号和时间。重叠时不要强分同一句话里的每个词。
4. 保留 `turns.json`，复制同目录的 `edits-template.json` 作为 `edits.json`。顶层为 `source_sha256`（本次 turns.json 原始字节的 SHA-256）和 `changes`。每条含从 0 开始的 `index`、原 `start`、`original` 和 `reason`，可附 `text` 和布尔值 `needs_review`。运行：
   ```bash
   python scripts/apply_meeting_edits.py --turns <本次的turns.json> --edits edits.json
   ```
   把生成的校订稿交给用户，有疑问可精确跳回原音。只有完成这一步或实际回听校订后才称为校订稿；脚本直接生成的一律称为机器初稿。

验收时先冻结只用音频产生的稿，再打开同场第三方参考。原始参考稿、姓名映射和参考词表仅用于评估，不回写进盲测。抽查开头、中段、末尾、较少说话的人和短问短答。用原音裁决业务含义冲突，参考稿本身也可能有错。

## 全本地运行与模型对比

`meeting.py` 默认用 Pyannote segmentation 3.0 的 ONNX 权重检测换人与重叠，再用 3D-Speaker 和谱聚类估计整场匿名编号。保留自动人数。要对比同一组分割与声纹权重下的另一种聚类，可加 `--diarizer sherpa`。比较时固定同一音频、截窗、线程数与模型版本，另用有真实身份标注的独立录音检验归属。编号变多或变少均不能单独证明分人更准。

- **Pyannote Community-1。** 按官方模型卡接受条件并完整下载权重，另装 `pyannote.audio>=4,<5`。附加 `--pyannote-dir 本地模型目录` 从本地加载模型；保留普通分轨中的同时发言和原时间轴。该选项与 `--diarizer` 二选一。[官方离线说明](https://huggingface.co/pyannote/speaker-diarization-community-1)
- **Mac 上的 Qwen3-ASR。** 在 Apple Silicon 的原生 arm64 Python 安装 `mlx-audio`，预先下载完整的 MLX 格式 0.6B 或 1.7B 模型。在 `--backend both` 命令中附加 `--qwen-runtime mlx --qwen-model-dir 本地MLX目录 --workers 1`。SenseVoice 仍提供对齐用的字词时间。先对同一个 Qwen 模型比较 ONNX / MLX，再比较模型大小。Linux CPU 使用兼容 Sherpa 的 ONNX 转换包时，使用 `--qwen-model-dir 本地ONNX目录`，包含外部张量文件的模型须完整下载。[MLX 模型卡](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-bf16)
- **标出可能是我说的话。** 安装相互兼容的 PyTorch、torchaudio、SpeechBrain（已验证 SpeechBrain 1.0.3），下载完整的 ECAPA VoxCeleb 权重。用安静环境、只有本人声音的独立录音作参考，建议约 10 秒或更长。附加 `--self-reference 本人参考.wav --speechbrain-dir 本地ECAPA目录`。程序在机器稿旁输出 `self-voice-*.json`，含原音起止时间、匿名号、余弦分数和候选结论。默认筛选条件为原分轨中独说至少 2 秒且分数大于 0.50，可用 `--self-threshold` 调整。分数不是概率。短句、重叠和归属不清的区间留待确认。本人和其他人的录音可用于校准阈值，再决定是否给局部段落实名。[SpeechBrain 权重](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)

### 本机校订和提炼观点

提前下载 `llama-server` 和兼容的指令模型 GGUF（如 Qwen2.5-1.5B-Instruct Q4_K_M）。仅在当前电脑启动服务，将例中的路径替换为实际文件。该适配器只连接 IPv4 回环地址，不能接收远程模型地址。

```bash
llama-server -m local-instruct.gguf --alias notes-local --host 127.0.0.1 --port 8080 -c 8192 --offline
```

1. 在另一终端运行 `python scripts/meeting.py --input meeting.mp3 --workdir out --backend both --review-command python scripts/local_notes.py --model notes-local review`。本机模型看同一时间窗以及相邻发言，逐行选择两份听写或标记待核。程序保管索引、时间和匿名编号，双稿有分歧的地方均标回听。检测到否定、数量或日期写法冲突时，阅读稿并列展示两个候选。原始两稿保存在 `turns.json`。较小模型也可能选错词。阅读稿发布前会检查每个目标轮次都有回覆。
2. 使用刚输出的 `reading.md` 同目录下的 `audit.json`，运行 `python scripts/local_notes.py --model notes-local notes --audit 路径/audit.json --out 会议观点.md`。本机模型选择应保留的观点、决定或条件，程序按已校订原句写入带说话人和时间的 Markdown，保留“如果”“可能”等限制词。短促问候可跳过。整句来自校订稿，仍需留意上游识别错误。
3. 学习、复查或换模型时用新的答复目录；同一目录内已有的模型答复会复用。仅在设备上处理私密录音时，让本地程序完成以上两步，把要留在本机的原音和文本保存在本地目录。

Linux 有 libseccomp 时，可让声学处理及子进程在禁止网络套接字的条件下运行。先备好模型，执行下列两条命令。第二条利用本机回环接口访问前面已启动的本地模型服务。

```bash
python scripts/offline_acoustics.py python scripts/meeting.py --input meeting.mp3 --workdir out --backend both
python scripts/context_review.py 输出的context目录 --responses replies --review-command python scripts/local_notes.py --model notes-local review
```

### 在 Apple Silicon 测同一段录音

用全新的两个工作目录对比冷启动。先选相同规模的 Qwen3-ASR 模型，记下设备芯片、内存、权重精度和依赖版本。两条命令默认同时运行 SenseVoice。输出中的 `turns.json` 保留两份听写，可核对弱声、插话或否定句。为观察运行时间波动，可另换目录并交换两条命令的执行顺序。

```bash
/usr/bin/time -p python scripts/meeting.py --input meeting.mp3 --workdir trial-onnx --backend both --start-seconds 923 --end-seconds 952 --threads 2
/usr/bin/time -p python scripts/meeting.py --input meeting.mp3 --workdir trial-mlx --backend both --start-seconds 923 --end-seconds 952 --threads 2 --qwen-runtime mlx --qwen-model-dir 本地MLX模型目录
```
