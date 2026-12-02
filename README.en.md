<div align="center">

# Ganlan Translate · 甘岚翻译 (Lip Community Fork)

**Real-time speech & spatial screenshot translation, built for VRChat**

> This repository is a community fork based on [ganlanqwq/GanlanTranslate](https://github.com/ganlanqwq/GanlanTranslate) (MIT License), fully preserving the original copyright, credits, and built-in terminology.
> For issues or suggestions regarding this fork, please open an issue at **[passionlip2020/GanlanTranslate](https://github.com/passionlip2020/GanlanTranslate/issues)** rather than contacting the upstream author.

[简体中文](README.md) · **English** · [日本語](README.ja.md) · [한국어](README.ko.md)

[Download Latest Fork Release](https://github.com/passionlip2020/GanlanTranslate/releases/latest) · [Upstream Project](https://github.com/ganlanqwq/GanlanTranslate) · [MIT License](LICENSE.md)

<img src="images/screenshot-v2.png" alt="Ganlan Translate v2 main window" width="860">

</div>

## v2 Flagship New Features

### 1. In-VR Spatial Screenshot Translation
- **Raise Hand to Frame, In-Place World Translation**: Raise either controller beside your head for ~0.2s in SteamVR to bring up a centered obsidian-glass viewfinder (grip to resize/reposition distance, grip + thumbstick to nudge offset, one-click recenter in settings). Tap Trigger to capture and place translated text directly over the original text in VR space, with up to 3 pinned results at once.
- **Cloud Vision OCR / Local RapidOCR Dual Mode + D3D11 ROI Crop**: Choose between cloud multimodal OCR or offline zero-cost RapidOCR, accelerated by D3D11 GPU ROI cropping.
- **Point-to-Read Bilingual Tooltip (Zero VRChat AFK)**: Point your controller ray at any translated block to show an independent, unclipped tooltip displaying **both Original and Translation** side-by-side vertically — strictly passive (`VROverlayInputMethod_None`, zero VRChat AFK). Double-tap Trigger to dismiss.

### 2. In-VR Floating Virtual Keyboard
- **Trilingual IME + Laser & Direct-Poke Typing**: Built specifically for VRChat with zero AFK, supporting both controller laser-pointing and close-range direct poke typing across **Chinese (Pinyin with auto-correction & personal lexicon), Japanese (Kana/Kanji candidates), and English + Symbols**.
- **Wider Anti-Misclick Keys & Cursor Draft Editing**: Widened obsidian-glass layout (`1560×680`, `10px` gaps, default `0.68 m`) to prevent misclicks, with tap-to-place cursor in the preview bar, cursor left/right keys, voice dictation input, and one-tap Send.
- **Intuitive Spatial Gestures**: While grabbing the keyboard (**Grip**), **hold Trigger and push/pull forward or backward to scale in place** (seamlessly re-anchoring on release), or **push Thumbstick up/down to adjust distance**.

### 3. Self-Translation Confirm & AI Voice/Draft Correction
- **Review Before Sending**: With Confirm Mode enabled, your recognized speech and translated draft stay in the pending review area (with optional reverse translation) until you tap Send — eliminating embarrassing misrecognitions in VRChat chatbox.
- **Spoken AI Correction with Visual Diff**: Fix mistakes without re-speaking the whole sentence — simply tell it what to change (e.g., "change X to Y"), and the LLM updates the draft while showing a clear red/green diff highlight.
- **Keyboard Editing, Dictation & Undo**: Refine any pending draft with the VR virtual keyboard, append via dictation, or one-tap **Undo** / Clear.

### Additional v2 UX & Architecture Improvements
- **Instant Pure Switches (Default ON)**: Self / Others / Screenshot translation toggle softly in milliseconds while stopping audio capture & remote sessions immediately when OFF (zero idle billing); added **"Sync VRC Microphone State"** switch (default OFF).
- **Obsidian-Glass VR HUD (No SteamVR Dashboard)**: All settings migrated into the floating VR overlay; enlarged clickable **Self / Others / Screenshot** header pills with an adjacent anti-misclick padlock; expanded magnetic hit-zone & double-sided aiming for the collapsed restore pill.
- **Compact Desktop UI + Mixed-DPI Region Snip**: Fixed top bar, minimalist Home switches & 4-tab settings, auto dual-overlay startup (`--manual`, never auto-starts SteamVR), and global hotkey **`Alt+Shift+Q`** for per-monitor native-DPI region snipping with in-place cards and bilingual hover tooltips.

## What it does

Toggle self, others, and screenshot translation independently under Settings → Translation on the VR overlay.

| Mode | Listens to / looks at | Where the translation goes |
|---|---|---|
| **Self translation** | Your microphone | The VRChat chatbox (OSC) and the self overlay |
| **Translate others** | Other players' voices in VRChat | The others overlay, with speakers labeled A, B, C… |
| **Spatial capture translation** | Text in a selected region of your VR view | Translations displayed near the original text |

Also included:

- **VR wrist subtitles** let you read translations with your headset on. Raise your wrist to see them and use the overlay settings to switch modes or languages.
- **Words**: add your own recognition hot words (friends' names, world names, community slang) and decide how specific words should be translated.
- **Plugins**: drop a .zip plugin package onto the window to install it; each plugin can be turned on or off, configured and deleted on its own.
- **Personalize**: change the theme color (the whole palette follows), the home image (with cropping) and the home text, and export these settings on their own.
- **Four UI languages**: Simplified Chinese, English, Japanese and Korean. Follows your Windows display language by default.

## Features

### Self translation

- **Translates while you speak**: streaming LLM translation lets others see the meaning before you finish the sentence. This uses more tokens and can be turned off.
- **Choice of speech recognition**: Bailian mode uses real-time Qwen-Audio-3 on Alibaba Cloud Model Studio; OpenAI-compatible mode works with any Whisper-compatible transcription endpoint (`/audio/transcriptions`).
- **Translation by LLM**: any OpenAI-compatible endpoint works, for example Model Studio's compatible mode, DeepSeek or OpenRouter. You can set the formality (chatting with friends / first meeting / very polite) and sentence style.
- **Two languages at once**: set a second output language to show two translations in the chatbox. You can also set a fallback language that is used when you are already speaking the target language.
- **Follows your VRChat mic**: nothing is recognized (and nothing is billed) while you are muted in VRChat; recognition starts when you unmute. Toggling the mic twice within 0.8 seconds clears the chatbox (this can be turned off in Advanced).
- **Understands context**: recent sentences are included. With VRCX it also includes the current world and the player names in the instance, so names are less likely to be mistranslated.
- **Chatbox details**: automatic length trimming, typing indicator, Arabic / Hebrew reshaping, furigana for Japanese, pinyin for Chinese, Unicode fancy fonts and more.

### Translate others

- Records only the VRChat process, so your music, voice chat apps and system sounds are left out.
- Tells speakers apart by voice and labels them A–Z in the overlay.
- Detects the speaker's language automatically (about 176 languages), shows it next to the original text, then translates into the language you choose.
- The translation language for others is set separately from self translation, with quick-switch buttons on the overlay. Others are still translated even when self translation is set to "Recognition only".

### Spatial capture translation

- Turn on **Screenshot** under **Settings → Translation** on the VR overlay. Hold the trigger with the controller near the side of your head to toggle the VR viewfinder. Tap the trigger once the capture frame appears.
- RapidOCR reads the selected region locally and the translation service receives the extracted text. Set the screenshot target language in the web console or the VR translation settings.

### VR wrist subtitles (SteamVR)

- In the main window, set **Display** to **VR** and click **Launch** to start the VR companion. After that it starts automatically every time you open SteamVR.
- The VR and desktop overlays can run together. Use **Settings → Overlay** to place the VR overlay on either wrist or in front of you and adjust its size, opacity, and text size. Use **Pose & language** for position and angle.
- Use the **Others** page buttons to review subtitle history. Point at **Hide** to collapse the overlay and use the small **Show** button to reopen it.

### Words

- **Recognition hot words**: one list each for Chinese, English and Japanese, one word per line, shared by self translation and translate others.
- **Translation terms**: tell the model how to translate a keyword when it appears. Saved separately for each target language and used from the next sentence.
- The built-in lists are shown read-only. Your own entries are saved separately and survive upgrades.

### Plugins

- A plugin is a .zip package whose `plugin.json` records its name, version, author and settings. Drop it onto the Ganlan Translate window (any page works), or click **Import plugin** on the **Plugins** page.
- On the **Plugins** page you can enable, disable and delete plugins, and the gear button opens each plugin's own settings. **Info → App info** lists the installed plugins and opens the plugins folder.
- Plugins can change what you said before it is translated (anything they add gets translated too), change the text sent to the chatbox, and receive every translation. The example plugin, "Chatbox Prefix & Suffix", adds your own text before and after every sentence you say. The "Voice Control" plugin lets you start / stop translation, change the main and second language and set the VR wrist cards by voice (fixed phrases, or say a wake word and let the LLM work out what you mean); the command itself is not translated or sent to the chatbox.
- Plugins live in the `plugins` folder next to the program and are left alone when you upgrade. Plugins can run code, so only install ones you trust.
- To write your own, see the [plugin guide](docs/插件开发.md) (in Chinese) and the examples in [`docs/plugin-example/`](docs/plugin-example/) and [`docs/plugin-voice-control/`](docs/plugin-voice-control/).

### Personalize

- In **Personalize → Colors**, pick a preset or your own theme color (type a hex code or use the color picker). The whole palette follows the theme color while text contrast stays the same; background, cards, text, the home accent and the home overlay can also be set on their own.
- In **Personalize → Home**, change the home image: crop it after choosing (Banner 5:2, Wide 16:9, Ultrawide 21:9) and crop again later if you like; the overlay strength is adjustable. The small heading, the two title lines and the description can be replaced with your own words.
- Personalization is stored on its own in `personalization.json` and the `personalization` folder in the program folder, separate from presets. Export it as a single file (images included) and import it on another PC.

### More

- **Presets**: save a whole set of settings as a preset, switch between presets at any time, or export them to a file to share with friends. The exported file is named after the preset (for example `test.json`). API keys are left out by default; to include them you have to tick the option and confirm three warnings, and the keys are stored as plain text.
- **Run log**: the **Analyze errors** button in **Run Logs** on the **Core** page checks the log with built-in rules when no API key is filled in, and otherwise asks your translation model to explain the cause and fix in a pop-up (keys are removed before sending). **Info → App info** can export the log so you can send it to the developer.
- **Overlays**: the self and others overlays open separately and can float on top of other windows.
- **Tray**: closing the main window only minimizes it to the tray. Opening the program again brings back the existing window instead of starting a second copy. Right-click the tray icon to start or stop each mode and open or close each overlay.

## Download and install

1. Download `GanlanTranslate-Setup-<version>.exe` from [Releases](https://github.com/ganlanqwq/GanlanTranslate/releases/latest).
2. Run the installer. The default location is `C:\Program Files (x86)\Ganlan Translate`.
3. If Windows SmartScreen blocks the first run, click "More info" → "Run anyway".

Requirements: Windows 10 / 11 (64-bit). VR wrist subtitles need SteamVR.

When you install over a beta version (program name `GanLan.exe`), your presets, custom hot words and terms, VR companion settings and downloaded models are moved to the new folder automatically, and the old folder is removed.

To uninstall, click **Uninstall…** in **Info → App info**, or uninstall from **Settings → Apps** in Windows. You can choose to keep your presets, plugins, personalization, custom hot words and terms, and downloaded models (they are kept by default).

## Quick start

1. **Get a key**: the easiest way is to create an Alibaba Cloud Model Studio (Bailian / DashScope) API key in the [Model Studio console](https://modelstudio.console.aliyun.com/ap-southeast-1?tab=doc#/api-key); new accounts usually get a free quota.
2. **Enter it in the app**: open Ganlan Translate and pick a mode under **Core → API settings**. Settings are saved automatically.
   - **Bailian** (recommended): one Bailian key covers speech recognition and translation; no addresses to fill in. Tick **International** for keys from the international site. The two models are under **Models** and can be changed.
   - **OpenAI-compatible**: fill in the endpoint, key and model separately for speech recognition and translation (e.g. DeepSeek, OpenAI, OpenRouter); speech recognition needs a Whisper-style `/audio/transcriptions` endpoint.
3. **Turn on OSC in VRChat**: Action Menu → `Options` → `OSC` → `Enable`.
4. **Set your languages**: set the target language on the **Self translation** page (for example `ja` or `en`), and the language you want to read on the **Translate others** and **Spatial capture translation** pages (for example `en`).
5. **Start**: start the modes you need from the service card in the top right, or click **Start all**. Click **Overlay** on the right of each row when you want to see the translations.

Stop the service when you are not using it, so it doesn't keep using your recognition quota.

## Data and privacy

- API keys are stored only in the program on your PC. They are never written into preset files and never sent anywhere except to the matching service provider. If you choose to include keys when exporting a preset, they are stored in the file as plain text — only use such files between your own PCs.
- Voice and text go to the recognition and translation services you configure. VR spatial captures are processed locally (plus Google Translate when **Reverse Translation** is enabled).
- Presets, hot words, terms, VR settings, plugins and personalization are stored in the install folder and are kept when you upgrade.
- Plugins run inside the Ganlan Translate process and can read and write files and use the network. Do not install plugins from unknown sources.

## FAQ

<details>
<summary><b>Self translation doesn't respond</b></summary>

- Self translation only listens while VRChat is running and your mic is on. Check that VRChat is running, OSC is enabled, and you are not muted in the game.
- Check that the right microphone is selected on the **Self translation** page.
- Look at **Run Logs** on the **Core** page. Errors are shown there; click **Analyze errors** to see the cause and how to fix it.

</details>

<details>
<summary><b>Nothing appears in the VRChat chatbox</b></summary>

- Make sure `Options → OSC` is enabled in VRChat. The default port is UDP 9000.
- Check that no other program is using port 9000. If you use a game accelerator / VPN, don't use its "process mode".
- **Compatibility mode** in **Advanced** is for other games such as Resonite. Leave it off for VRChat.

</details>

<details>
<summary><b>401 / "api-key is invalid" in the logs</b></summary>

The key and the **International** checkbox don't match: leave **International** unticked for keys from the China site, and tick it for keys from the international site.

</details>

<details>
<summary><b>No subtitles for others</b></summary>

- Start VRChat first. Ganlan Translate only records the VRChat process.
- Two people with very similar voices may get the same letter. This is a limit of telling speakers apart from mixed audio.

</details>

<details>
<summary><b>No subtitles on my wrist in VR</b></summary>

- Open the VR controls in the main window and check for "VR connected".
- By default the wrist cards only appear when you raise your wrist: palm down, then look at the back of your hand.
- If the overlay is collapsed, point the controller at the small **Show** button.

</details>

## Run from source

You need Python 3.13 (the version used for development and packaging) and Git (one dependency is installed from GitHub).

```bash
git clone https://github.com/ganlanqwq/GanlanTranslate.git
cd GanlanTranslate
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# Desktop window + tray (same as the installed version)
.venv\Scripts\python run_ui.py

# Or only the web console, then open http://127.0.0.1:5001 in a browser
.venv\Scripts\python ui\app.py
```

Don't run the installed version and the source version at the same time. They fight over the same port and microphone.

### Build the installer

The installer is our own (`installer/`: a C# shell with a web UI). You need the [.NET SDK 8](https://dotnet.microsoft.com/download) and the .NET Framework 4.7.1 (or later) Developer Pack. The first build downloads Microsoft's WebView2 SDK from nuget.org.

```bash
.venv\Scripts\python scripts\build_dev_exe.py
.venv\Scripts\python installer\build.py
```

The installer is written to `build_installer\GanlanTranslate-Setup-<version>.exe`. The version number lives in both `ui/app.py` and `vr_overlay/link.py`; change them together (the installer reads it from `ui/app.py`). The setup window needs the Microsoft Edge WebView2 Runtime (built into Windows 11 and usually present on Windows 10). To preview the setup window in a browser, run `.venv\Scripts\python installer\preview.py` and open http://127.0.0.1:5098/.

### Project layout

| Path | Contents |
|---|---|
| `ui/` | Web console (Flask backend, pages, styles, scripts) |
| `qt_ui/`, `run_ui.py` | Desktop window and tray |
| `main.py`, `recognition_handler.py` | Self translation |
| `others_pipeline.py`, `speaker_id.py` | Translate others, speaker labels |
| `spatial_translation.py` | Spatial capture translation |
| `vr_overlay/`, `vr_bridge.py` | SteamVR subtitle overlay and in-overlay settings |
| `plugin_manager.py`, `docs/插件开发.md`, `docs/plugin-example/`, `docs/plugin-voice-control/` | Plugins: loading and management, developer guide, example plugin, Voice Control plugin |
| `personalization.py`, `ui/static/js/personalize.js`, `ui/static/js/theme.js` | Personalization: colors, home image and text |
| `log_tools.py` | Log export and **Analyze errors** |
| `speech_recognizers/`, `streaming_translation/` | Speech recognition and translation providers |
| `hot_words/`, `terminology/` | Built-in hot words and terms |
| `tailwind_build/` | Tailwind setup for rebuilding the UI styles |

## Acknowledgements

The self-translation flow is based on [Yakutan](https://github.com/febilly/Yakutan) by febilly. Thanks for the ideas and the code.

Open-source projects used or referenced:

- Alibaba Cloud Fun-ASR sample code
- [LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator) (Google Translate API)
- [PuriPuly-heart](https://github.com/kapitalismho/PuriPuly-heart) (some prompts)
- [LiveTranslate](https://github.com/TheDeathDragon/LiveTranslate), [SenseVoice-python](https://github.com/lovemefan/SenseVoice-python), [SenseVoice](https://github.com/FunAudioLLM/SenseVoice), [Qwen3-ASR-GGUF](https://github.com/HaujetZhao/Qwen3-ASR-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp) (local recognition)
- [Silero VAD](https://github.com/snakers4/silero-vad) (voice activity detection)
- [vrchat_oscquery](https://github.com/theepicsnail/vrchat_oscquery), [pyopenvr](https://github.com/cmbruns/pyopenvr), [PySide6](https://doc.qt.io/qtforpython-6/), [Flask](https://flask.palletsprojects.com/), [fast-langdetect](https://github.com/LlmKira/fast-langdetect)

Special thanks (in no particular order): nino, wood, 苌梦, febilly. Their stories are on the **Info → Contributors** page in the app.

## Feedback

Questions and suggestions are welcome in [Issues](https://github.com/ganlanqwq/GanlanTranslate/issues), or reach me through the contact on the **Info → Contributors** page in the app.

## License

[MIT](LICENSE.md)
