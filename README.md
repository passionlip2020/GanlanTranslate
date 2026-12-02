<div align="center">

# 甘岚翻译 · Ganlan Translate（Lip 社区二次开发分支）

**为 VRChat 而生的实时语音与空间截屏翻译**

> 本项目是基于原作者 [ganlanqwq/GanlanTranslate](https://github.com/ganlanqwq/GanlanTranslate)（MIT 许可证）的社区二次开发分支（Fork），完整保留原项目版权、特别鸣谢与内置术语库。
> 如使用本分支遇到问题或建议，请在 **[passionlip2020/GanlanTranslate](https://github.com/passionlip2020/GanlanTranslate/issues)** 提交 Issue，请勿就本分支改动联系原作者。

**简体中文** · [English](README.en.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

[下载本分支版本](https://github.com/passionlip2020/GanlanTranslate/releases/latest) · [上游原项目](https://github.com/ganlanqwq/GanlanTranslate) · [MIT 许可证](LICENSE.md)

<img src="images/screenshot-v2.png" alt="甘岚翻译 v2 主界面" width="860">

</div>

## v2 分支三大核心新特性

### 1. VR 内空间截屏翻译（VR Spatial Screenshot Translation）
- **举手即框选、原地贴合译文**：在 SteamVR 中将任意一只手柄举至头侧停留约 0.2 秒，眼前即弹出精准居中的暗色玻璃取景框（抓握调整框体大小/距离，抓握+摇杆微调偏移，设置页支持一键居中归零）；轻按扳机键即可截屏并将译文直接贴合在游戏内原文字位置，最多支持同时钉住 3 组翻译结果。
- **云端视觉 OCR / 本地 RapidOCR 双模式 + D3D11 极速裁切**：可按需选用云端视觉大模型 OCR 或零费用离线本地 RapidOCR，结合 D3D11 GPU 区域裁切大幅降低耗时。
- **指向即看「原文 + 译文」双语卡片（零 VRChat AFK）**：手柄射线指向任意译文块时，在独立无焦浮层中**同时展示完整「原文」与「译文」**（绝不裁切、不遮挡译文），全程保持 `VROverlayInputMethod_None` 不触发 VRChat AFK；双击扳机即可关闭译文。

### 2. VR 内悬浮虚拟键盘输入（VR Floating Virtual Keyboard）
- **三语输入 + 射线/戳击双打字模式**：专为 VRChat 设计的暗色玻璃悬浮虚拟键盘（零 AFK），同时支持**远距射线点按**与**近距手指直接戳击打字**；内置 **中 / 英 / 日三语输入法**（中文拼音含自动纠错与用户个人词库联想、日语平假名/片假名/汉字候选、英文与独立符号页）。
- **加宽防误触键帽 & 自由编辑草稿**：画布加宽至 `1560×680`（键距 `10px`，默认宽 `0.68 m`）大幅减少误触；支持直接点击预览栏定位光标、左右移光标修改草稿、语音听写输入并一键发送到 VRChat 聊天框。
- **直观空间缩放与远近手势**：按住**抓取键（Grip）**拖移键盘时，**按住扳机键（Trigger）前后推拉手柄 = 原位放大/缩小**（松开无缝恢复拖拽），**上下推动摇杆 = 调节键盘远近**。

### 3. 自我翻译发送前确认与智能纠错（Self-Translation Confirm & AI Correction）
- **先核对再发送，告别社死误识别**：开启「发送前确认」模式后，你说出的原文与译文草稿会先停留在悬浮窗待发区，确认意思准确后再一键发送至 VRChat 聊天框（配合反向翻译一目了然）。
- **语音口头纠错 + 可视化 Diff 对比**：识别错字无需重说整句，直接口头说明修改意图（例如“把 X 改成 Y”），大模型自动精准改写草稿并以红/绿删除线 Diff 高亮标出改动位置。
- **键盘精修 + 听写补充 + 一键撤销**：待发草稿支持随时呼出 VR 虚拟键盘逐字修改、语音听写续写，以及一键 **撤销（Undo）** 或清空。

### 其他 v2 体验与架构升级
- **纯开关极速启停（默认开启）**：自我 / 他人 / 截屏翻译改为低延迟软开关，关闭即停音频采集与远端会话（零闲置计费）；新增「同步 VRChat 麦克风状态」开关（默认关闭，可无视 VRC 闭麦独立使用自我翻译）。
- **暗色黑曜石玻璃 VR 悬浮窗（免 SteamVR Dashboard）**：取消 SteamVR 仪表盘页签，全部设置整合进 VR 悬浮窗内置「设置」页；顶栏「自我 / 他人 / 截图」放大支持直接点击开关，并配有旁置防误触锁；收起后的「展开」按钮具备磁吸大热区与双面点击。
- **桌面端极简重构 + 框选截屏双语翻译**：固定顶栏 + 极简主页与 4 分组设置，启动自动开启桌面一体化悬浮窗与 VR 悬浮窗（`--manual` 不自动拉起 SteamVR）；全局热键 **`Alt+Shift+Q`** 支持多屏/混合缩放全屏拉框选区，译文直接叠在原文字上，鼠标悬停弹出独立双语（原文+译文）气泡。

## 能做什么

自我、他人和截屏翻译可以在 VR 悬浮窗的「设置 → 翻译」中独立开关。

| 模式 | 听 / 看什么 | 译文去哪里 |
|---|---|---|
| **自我翻译** | 你的麦克风 | VRChat 聊天框（OSC），以及自我悬浮窗 |
| **翻译他人** | VRChat 游戏里其他人的声音 | 他人悬浮窗，按说话人标出 A、B、C… |
| **空间截图翻译** | VR 视野选区内的文字 | 译文叠在原文字附近 |

另外还有：

- **VR 手腕字幕**：戴着头显也能看。SteamVR 里抬起手腕就能看到译文，在悬浮窗内就能开关模式、换语言。
- **词语设置**：自己加识别热词（朋友的名字、世界名、圈内梗），自己定某个词该怎么翻。
- **插件**：把 .zip 插件包拖进窗口就能装，每个插件可以单独开关、设置和删除。
- **个性化**：换主题色（整套颜色跟着变），换首页图片（自带裁剪）和首页文字，配置可以单独导出。
- **四种界面语言**：简体中文、English、日本語、한국어，默认跟随 Windows 的显示语言。

## 功能介绍

### 自我翻译

- **边说边翻**：大模型流式翻译，不用等整句话说完对方就能看到意思（会多用一些 token，可以关）。
- **识别引擎可选**：百炼模式用阿里云百炼的 Qwen-Audio-3 实时识别；OpenAI 兼容模式可以填任意 Whisper 兼容的转写接口（`/audio/transcriptions`）。
- **翻译用大模型**：任何 OpenAI 兼容接口都能用，比如百炼兼容模式、DeepSeek、OpenRouter。可以调语气的正式程度（朋友聊天 / 初次见面 / 非常礼貌）和句子风格。
- **两种语言同时出**：可以设第二输出语言，聊天框里一次显示两行译文；还能设备用语言，你说的正好是目标语言时自动改翻成备用语言。
- **跟着 VRChat 麦克风走**：VRChat 里闭麦时不识别、不花钱，开麦自动开始；0.8 秒内快速开关麦两次会清空聊天框（可以在高级设置里关掉）。
- **懂上下文**：带上最近几句对话；配合 VRCX 还能带上当前世界和房间里的玩家名，人名、世界名不容易翻错。
- **聊天框细节**：长度自动裁剪、正在输入状态、阿拉伯文 / 希伯来文重排、日语加假名、中文加拼音、Unicode 花式字体等。

### 翻译他人

- 只录 VRChat 这个程序的声音，不会录进你的音乐、语音软件或系统提示音。
- 按音色区分说话人，悬浮窗里用 A–Z 标出是谁说的。
- 自动识别对方说的是哪种语言（约 176 种），在原文后面标出来，再翻译成你设的语言。
- 他人的译文语言和自我分开设置，悬浮窗上有快捷切换按钮。即使自我设成「仅识别」，他人照样翻译。

### 空间截图翻译

- 在 VR 悬浮窗的「设置 → 翻译」中开启「截屏」。手柄靠近头侧，长按扳机可切换 VR 取景功能，取景框出现后轻按扳机截图。
- RapidOCR 在本机识别选区中的文字，翻译服务接收识别后的文本。可在网页或 VR 悬浮窗的翻译设置中选择截屏译文语言。

### VR 手腕字幕（SteamVR）

- 主程序里把「显示方式」切到 **VR**，点「启动」打开 VR 附属程序。之后每次打开 SteamVR 都会自动启动它。
- VR 和桌面悬浮窗可以同时显示。在 VR 悬浮窗的「设置 → 悬浮窗」中选择左手腕、右手腕或空间固定，并调整大小、不透明度和字号。位置和角度在「姿态与语言」中调整。
- 用控制器射线点击「他人」区的翻页按钮可查看字幕历史。点击「隐藏」后可用小按钮恢复。

### 词语设置

- **识别热词**：中文、英语、日语各一份，一行一个，自我和他人共用。
- **翻译术语**：原文出现某个关键词时告诉模型怎么翻，按译文语言分开保存，保存后下一句就生效。
- 内置词库只读显示，你自己加的单独保存，升级不会丢。

### 插件

- 插件包是一个 .zip，里面的 `plugin.json` 记录名字、版本、作者和设置项。把它拖进甘岚翻译窗口（哪一页都行），或者在「插件」页点「导入插件」就装好了。
- 「插件」页可以启用 / 禁用、删除，点齿轮按钮改这个插件自己的设置；「信息 → 软件信息」里能看到装了哪些插件，并打开插件文件夹。
- 插件能在翻译之前改你说的话（加进去的内容会跟着一起翻译）、改发到聊天框的文字，也能拿到每一句译文。示例插件「聊天框前后缀」给你说的每句话前后加上自定义内容；「语音控制」插件可以用说的话启动 / 关闭翻译、改主语言和第二语言、设置 VR 手腕卡片（指定口令，或者先说唤醒词再让大模型理解意思），说口令的那句话不翻译、不发聊天框。
- 插件放在程序目录的 `plugins` 文件夹里，覆盖升级不会动它。插件能运行代码，只安装你信任的插件。
- 想自己写插件，看 [插件开发说明](docs/插件开发.md) 和示例 [`docs/plugin-example/`](docs/plugin-example/)、[`docs/plugin-voice-control/`](docs/plugin-voice-control/)。

### 个性化

- 在「个性化 → 配色」里选一个预设配色，或者自己挑主题色（能输十六进制色号，也能用调色盘）。换主题色时整套颜色一起变，文字和底色的对比度不变；背景、卡片、文字、首页强调色和遮罩色也可以单独改。
- 在「个性化 → 首页」里换首页图片：选好图片先裁剪（横幅 5:2、宽屏 16:9、超宽 21:9），以后还能重新裁剪；遮罩浓度可调。首页的小标题、两行标题和介绍也能改成自己的话。
- 个性化配置单独保存在程序目录的 `personalization.json` 和 `personalization` 文件夹里，和预设分开；可以单独导出成一个文件（图片也在里面），在别的电脑上导入。

### 其他

- **预设**：把一整套配置存成预设，随时切换，也能导出成文件分享给朋友。导出的文件名就是预设名（比如 `test.json`）。默认不带 API Key；要带的话得勾选并确认三次警告，文件里的 Key 是明文。
- **运行日志**：「核心设置」右边的运行日志里有「分析错误」按钮：没填 API Key 时直接用内置规则找问题，填了 Key 就让翻译模型分析日志并用弹窗给出原因和解决办法（发出去之前会去掉 Key）。「信息 → 软件信息」里可以导出日志，出问题时发给开发者。
- **悬浮窗**：自我和他人悬浮窗可以分开打开，可以设置成置顶悬浮。
- **托盘**：关掉主窗口只是缩到右下角托盘，再次打开程序会把原来的窗口叫出来，不会开两个。右键托盘图标可以直接启停两个模式、分别开关两个悬浮窗。

## 下载和安装

1. 到 [Releases](https://github.com/ganlanqwq/GanlanTranslate/releases/latest) 下载 `GanlanTranslate-Setup-<版本>.exe`。
2. 运行安装包，默认装到 `C:\Program Files (x86)\Ganlan Translate`。
3. 第一次运行如果被 Windows SmartScreen 拦住，点「更多信息」→「仍要运行」。

系统要求：Windows 10 / 11（64 位）。用 VR 手腕字幕需要 SteamVR。

从测试版（程序名 `GanLan.exe`）覆盖安装时，会自动把预设、自定义热词和术语、VR 附属程序设置、下载过的模型搬到新目录，再删掉旧目录。

卸载：在「信息 → 软件信息」里点「卸载…」，或者在 Windows 的「设置 → 应用」里卸载。卸载时可以选择保留预设、插件、个性化配置、自定义热词和术语、下载的模型（默认保留）。

## 快速上手

1. **准备 Key**：最省事的是在[阿里云百炼控制台](https://bailian.console.aliyun.com/)开通百炼、创建一个 API Key，新账号一般有免费额度。
2. **填进软件**：打开甘岚翻译，在「核心设置 → API 配置」里选一种方式，设置会自动保存：
   - **百炼**（推荐）：只填一个百炼 Key，语音识别和翻译都用它，地址不用填。国际站的 Key 记得勾上「国际版」。用到的两个模型在「模型」里，可以改。
   - **OpenAI 兼容**：语音识别和翻译各自填接口地址、Key 和模型（比如 DeepSeek、OpenAI、OpenRouter），语音识别要用 Whisper 那种 `/audio/transcriptions` 接口。
3. **打开 VRChat 的 OSC**：VRChat 圆盘菜单 → `Options` → `OSC` → `Enable`。
4. **设置语言**：在「自我翻译」里设目标语言（比如 `ja`、`en`），在「翻译他人」「空间截图翻译」里设你想看的译文语言（比如 `zh-CN`）。
5. **启动**：在右上角的服务卡片里启动要用的模式，或者点「全部启动」。需要看译文时点每行右边的「悬浮窗」。

不用的时候记得停掉服务，免得一直占用识别额度。

## 数据和隐私

- API Key 只保存在本机程序里，不会写进预设文件，也不会被上传到除对应服务商以外的地方。导出预设时如果选了带上 Key，文件里的 Key 是明文，只在自己的电脑之间用。
- 声音与文字发给你配置的识别和翻译服务，VR 空间截图在本机识别（开启「反向翻译」时还会用到 Google 翻译）。
- 预设、热词、术语、VR 设置、插件、个性化配置都存在安装目录里，升级覆盖安装不会丢。
- 插件和甘岚翻译在同一个进程里运行，能读写文件、联网。来路不明的插件不要装。

## 常见问题

<details>
<summary><b>自我翻译没有反应</b></summary>

- 自我翻译只在 VRChat 运行并且你开着麦的时候才识别。先确认 VRChat 已经启动、OSC 已打开、游戏里没闭麦。
- 在「自我翻译」里确认选对了麦克风。
- 看「核心设置」里的运行日志，有报错会显示在这里；点「分析错误」可以直接看原因和解决办法。

</details>

<details>
<summary><b>VRChat 聊天框不显示</b></summary>

- 确认 VRChat 的 `Options → OSC` 已启用，发送端口默认是 UDP 9000。
- 检查有没有别的程序占用了 9000 端口；用加速器时不要选「进程模式」。
- 「高级设置」里的兼容模式是给 Resonite 等其他游戏用的，VRChat 不要开。

</details>

<details>
<summary><b>日志里出现 401 / api-key is invalid</b></summary>

Key 和「国际版」开关对不上：国内站的 Key 不要勾「国际版」，国际站的 Key 要勾上。

</details>

<details>
<summary><b>翻译他人没有字幕</b></summary>

- 要先启动 VRChat，甘岚翻译只录 VRChat 这个程序的声音。
- 音调很接近的两个人可能会被标成同一个字母，这是从混音里分说话人的限制。

</details>

<details>
<summary><b>VR 手腕上看不到字幕</b></summary>

- 在主程序的 VR 控件中确认状态显示「VR 已连接」。
- 手腕卡片默认抬腕才显示：手心朝下抬起手腕，看向手背。
- 如果悬浮窗已收起，请用控制器射线点击小「显示」按钮。

</details>

## 从源码运行

需要 Python 3.13（开发和打包用的是这个版本），以及 Git（有一个依赖要从 GitHub 安装）。

```bash
git clone https://github.com/ganlanqwq/GanlanTranslate.git
cd GanlanTranslate
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 桌面窗口 + 托盘（和安装版一样）
.venv\Scripts\python run_ui.py

# 或者只开网页控制台，然后用浏览器打开 http://127.0.0.1:5001
.venv\Scripts\python ui\app.py
```

注意：安装版和源码版不要同时开，两个会抢同一个端口和麦克风。

### 打包安装包

安装程序是自己写的（`installer/`：C# 外壳 + 网页界面），需要 [.NET SDK 8](https://dotnet.microsoft.com/download) 和 .NET Framework 4.7.1 以上的开发包（Developer Pack）。第一次打包时会从 nuget.org 下载微软的 WebView2 SDK。

```bash
.venv\Scripts\python scripts\build_dev_exe.py
.venv\Scripts\python installer\build.py
```

安装包输出到 `build_installer\GanlanTranslate-Setup-<版本>.exe`。版本号在 `ui/app.py` 和 `vr_overlay/link.py` 里，两处要一起改，安装程序从 `ui/app.py` 读。安装界面需要 Microsoft Edge WebView2 运行库（Win11 自带，Win10 一般也有）。想在浏览器里预览安装界面：运行 `.venv\Scripts\python installer\preview.py`，打开 http://127.0.0.1:5098/ 。

### 目录说明

| 路径 | 内容 |
|---|---|
| `ui/` | 网页控制台（Flask 后端、页面、样式、脚本） |
| `qt_ui/`、`run_ui.py` | 桌面窗口和托盘 |
| `main.py`、`recognition_handler.py` | 自我翻译 |
| `others_pipeline.py`、`speaker_id.py` | 翻译他人、说话人区分 |
| `spatial_translation.py` | 空间截图翻译 |
| `vr_overlay/`、`vr_bridge.py` | SteamVR 字幕悬浮窗和内置设置 |
| `plugin_manager.py`、`docs/插件开发.md`、`docs/plugin-example/`、`docs/plugin-voice-control/` | 插件：加载和管理、开发说明、示例插件、语音控制插件 |
| `personalization.py`、`ui/static/js/personalize.js`、`ui/static/js/theme.js` | 个性化：配色、首页图片和文字 |
| `log_tools.py` | 导出日志、「分析错误」 |
| `speech_recognizers/`、`streaming_translation/` | 各家识别、翻译接口 |
| `hot_words/`、`terminology/` | 内置热词和术语 |
| `tailwind_build/` | 重新编译界面样式用的 Tailwind 配置 |

## 致谢

自我翻译的翻译流程参考了 febilly 的 [Yakutan](https://github.com/febilly/Yakutan)，感谢他的思路和代码。

用到或参考了这些开源项目：

- 阿里云 Fun-ASR 示例代码
- [LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator)（Google 翻译接口）
- [PuriPuly-heart](https://github.com/kapitalismho/PuriPuly-heart)（部分提示词）
- [LiveTranslate](https://github.com/TheDeathDragon/LiveTranslate)、[SenseVoice-python](https://github.com/lovemefan/SenseVoice-python)、[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[Qwen3-ASR-GGUF](https://github.com/HaujetZhao/Qwen3-ASR-GGUF)、[llama.cpp](https://github.com/ggml-org/llama.cpp)（本地识别）
- [Silero VAD](https://github.com/snakers4/silero-vad)（语音活动检测）
- [vrchat_oscquery](https://github.com/theepicsnail/vrchat_oscquery)、[pyopenvr](https://github.com/cmbruns/pyopenvr)、[PySide6](https://doc.qt.io/qtforpython-6/)、[Flask](https://flask.palletsprojects.com/)、[fast-langdetect](https://github.com/LlmKira/fast-langdetect)

特别鸣谢（不分先后）：nino、wood、苌梦、febilly。他们的故事写在软件「信息 → 贡献者」页里。

## 反馈

遇到问题或者有建议，欢迎提 [Issue](https://github.com/ganlanqwq/GanlanTranslate/issues)，或者用软件「信息 → 贡献者」页里的联系方式找我。

## 许可证

[MIT](LICENSE.md)
