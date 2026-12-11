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

## Box 等云端助手的会议处理流程

成员提交 Drive 录音链接，必要时补充主要参会人和关注点。Box 在获授权的云端工作区取原件、加载模型、运行脚本和交付 Markdown。模型与输出缓存属于云端执行环境。成员电脑可在提交后离线。

1. **首次准备云端运行环境。** 按本文开头安装声学依赖和模型，权重可跨任务复用。按录音划分工作目录。模型下载完成后，Linux worker 有 libseccomp 时可用下方命令隔离声学进程。语音文件在工作机上解码，声学进程没有网络套接字。需要读取 Drive 的步骤在此之前完成。
2. **双模型听写。** 默认会议路线采用 Pyannote 3.0 ONNX 做声音分割、3D-Speaker 加谱聚类做匿名编号、SenseVoice 与 Qwen3-ASR 0.6B ONNX INT8 分别听写。用户只提及“主要三人”时，保留自动人数。把阅读稿、待回听项和声纹候选均放在原文件时间轴上。
3. **当前云端助手校订。** 使用前文的 packet 流程逐包校订，产出 `reading.md` 与 `audit.json`。若两份机器稿在否定、日期或数量上产生分歧，仅靠文本尚无法核实，则保留两种候选及对应原音时间。校订复用当前助手，无需在成员设备或云端启动另一个语言模型。
4. **有观点/待办要求时提炼。** 用下方命令生成观点候选包。当前助手阅读包内的完整发言，挑选与请求相关的来源序号，每包在单独答复目录中写入同名 JSON，形如 `{"packet_id":"从包中复制","groups":[2,5]}`。整包只有寒暄、当场招待或听不清的碎词，可以返回空数组。运行 publish，全包核验后从校订稿取回原文、匿名编号和原音时段。观点可用于纪要；金额、否定和承诺的待核标记一并传递。
5. **交付。** 按用户要求交付逐字稿、观点或待办及需要回听的时间。只有用户要求时才同步外部知识库。托管助手的订阅、额度、云机与存储费用按实际部署核算。

```bash
python scripts/offline_acoustics.py python scripts/meeting.py --input meeting.mp3 --workdir cloud-job --backend both --threads 2
python scripts/context_review.py 输出的context目录 --responses 校订答复目录
python scripts/meeting_notes.py prepare --audit 校订稿目录/audit.json --directory 观点工作目录 --focus "决定和后续行动"
python scripts/meeting_notes.py publish --audit 校订稿目录/audit.json --directory 上一步打印的包目录 --responses 观点答复目录 --out 会议观点.md
```

### 云端可选声学对照

- 有单独的本人参考录音时，加 `--self-reference 本人参考.wav --speechbrain-dir 云端ECAPA权重目录`。云端需有兼容的 PyTorch、torchaudio 与 SpeechBrain。默认只给至少 2 秒、归属明确且未重叠的区段打分；分数大于 0.50 时在机器稿旁的 `self-voice-*.json` 记录为本人候选。建议使用约 10 秒或更长且只有本人说话的独立样音，并用同人/异人样本校准阈值。短插话或不够明确的姓名保留匿名。[SpeechBrain 模型卡](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
- 要实验完整的 Pyannote Community-1，云端预装 `pyannote.audio>=4,<5` 并按模型条件挂载已获授权的完整权重，用 `--pyannote-dir 云端模型目录`。标准分轨会保留声音重叠。也可用 `--diarizer sherpa` 对照同一套 ONNX 权重的内置聚类。两项互斥。[官方模型与离线加载](https://huggingface.co/pyannote/speaker-diarization-community-1)
- 研究兼容的 Qwen ONNX 模型时用 `--qwen-model-dir 云端模型目录`，连同外部张量文件与词表一起挂载。用相同音频、切窗和线程数实测计算时间、容易错的短语和内存，再决定默认权重。
