import re
import unittest
from collections import Counter
from pathlib import Path


HTML_PATH = Path(__file__).parent.parent / "chengcheng" / "index.html"
TOKENS_PATH = Path(__file__).parent.parent / "tokens.css"


class FrontendIdentityContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = HTML_PATH.read_text(encoding="utf-8")
        cls.tokens = TOKENS_PATH.read_text(encoding="utf-8")

    def test_identity_bootstrap_gates_the_companion_app(self):
        self.assertIn("body:not(.app-ready) .stage", self.html)
        self.assertIn("window.addEventListener('load',bootstrapIdentity)", self.html)
        self.assertIn("requestJson('/api/identity/status')", self.html)
        self.assertNotIn("localStorage.getItem('cc_met')", self.html)

    def test_all_required_identity_flows_are_present(self):
        for function_name in (
            "showHouseholdSetup",
            "showChildPicker",
            "openChildLogin",
            "showParentLogin",
            "showParentDashboard",
            "saveChildProfile",
            "switchProfile",
        ):
            self.assertIn(f"function {function_name}", self.html)
        for endpoint in (
            "/api/identity/setup",
            "/api/identity/profiles",
            "/api/identity/parent/login",
            "/api/identity/children",
            "/api/identity/child/login",
            "/api/identity/logout",
        ):
            self.assertIn(endpoint, self.html)

    def test_child_disclosure_is_server_acknowledged_and_explicit(self):
        self.assertIn("onboarding_acknowledged", self.html)
        self.assertIn("/api/identity/child/onboarding", self.html)
        self.assertIn("重要的事情可能会被长期记住", self.html)
        self.assertIn("家长可以看到这些长期重要记忆", self.html)
        self.assertIn("最近聊天内容不会出现在家长的长期记忆清单里", self.html)

    def test_child_login_lands_on_exploration_park_after_required_disclosure(self):
        child_entry = self.html.split("async function enterChildApp", 1)[1].split(
            "async function switchProfile", 1
        )[0]
        self.assertIn("if(!firstEntry) openPark('home')", child_entry)
        self.assertIn("😊 去探索乐园", child_entry)
        self.assertIn("fn:()=>openPark('home')", child_entry)
        self.assertNotIn("setTimeout(home", child_entry)
        self.assertIn("💬 和橙橙聊聊", self.html)
        self.assertIn("onclick=\"launchParkChat('chat')\"", self.html)

    def test_ai_encyclopedia_has_twenty_four_balanced_knowledge_cards(self):
        knowledge = self.html.split(
            "const PARK_KNOWLEDGE = Object.freeze([", 1
        )[1].split("]);", 1)[0]
        entries = re.findall(
            r"\bid:'([^']+)', category:'([^']+)', icon:'[^']+', title:'([^']+)'",
            knowledge,
        )
        self.assertEqual(24, len(entries))
        self.assertEqual(24, len({entry[0] for entry in entries}))
        self.assertEqual(
            {"how": 6, "judge": 6, "safe": 6, "create": 6},
            dict(Counter(entry[1] for entry in entries)),
        )
        for topic in (
            "什么是人工智能",
            "怎样核对 AI 的答案",
            "什么是 AI 换脸和深度伪造",
            "什么是以人为中心的 AI",
        ):
            self.assertIn(topic, knowledge)

    def test_ai_encyclopedia_filters_and_paginates_six_cards_at_a_time(self):
        encyclopedia = self.html.split("function renderParkEncyclopedia(){", 1)[
            1
        ].split("function renderParkArticle", 1)[0]
        self.assertIn("const PARK_ENCYCLOPEDIA_PAGE_SIZE = 6", self.html)
        self.assertIn(
            "filtered.slice(start,start+PARK_ENCYCLOPEDIA_PAGE_SIZE)",
            encyclopedia,
        )
        self.assertIn("setParkKnowledgeCategory", self.html)
        self.assertIn("setParkEncyclopediaPage", self.html)
        self.assertIn('class="park-topic-filter"', encyclopedia)
        self.assertIn('class="park-pagination"', encyclopedia)
        self.assertIn('aria-label="百科翻页"', encyclopedia)
        self.assertIn("24 张知识卡分成 4 个主题，每页只看 6 张", encyclopedia)
        self.assertIn(".park-topic-filter { flex-wrap:nowrap; overflow-x:auto", self.html)

    def test_ai_encyclopedia_articles_keep_navigation_and_references(self):
        article = self.html.split("function renderParkArticle(id){", 1)[1].split(
            "function answerParkQuiz", 1
        )[0]
        self.assertIn('class="park-article-meta"', article)
        self.assertIn('class="park-article-navigation"', article)
        self.assertIn("renderParkEncyclopedia()", article)
        for source in ("UNESCO", "UNICEF", "MIT RAISE", "Common Sense Education"):
            self.assertIn(source, self.html)

    def test_parent_panel_reads_only_agent_memory_and_safety_endpoints(self):
        dashboard = self.html.split("async function showParentDashboard", 1)[1].split(
            "async function imageFilePayload", 1
        )[0]
        memories = self.html.split("async function loadParentMemories", 1)[1].split(
            "function showMemoryDisclosure", 1
        )[0]
        self.assertIn("橙橙的长期记忆", dashboard)
        self.assertIn("/api/identity/memory-blocks?child_id=", memories)
        self.assertIn("/api/identity/safety-cases?child_id=", memories)
        self.assertNotIn("hot_context", dashboard + memories)
        self.assertNotIn("/chat", dashboard + memories)

    def test_parent_memory_codes_have_human_readable_labels(self):
        for label in (
            "喜欢和偏好",
            "同伴欺负或排挤",
            "先共情，再鼓励告诉可信任的大人",
            "归档了记忆",
            "当前连续性 agent id",
        ):
            self.assertIn(label, self.html)

    def test_identity_ui_has_mobile_reflow_and_reduced_motion(self):
        self.assertIn(".dashboard-grid { display:grid", self.html)
        self.assertIn(".form-row, .dashboard-grid { grid-template-columns:1fr; }", self.html)
        self.assertIn(
            ".stage { justify-content:flex-start; padding:var(--space-app-header) var(--space-sm) var(--space-md); }",
            self.html,
        )
        self.assertIn("@media (prefers-reduced-motion:reduce)", self.html)
        self.assertIn("button:focus-visible,input:focus-visible", self.html)

    def test_chat_workspace_has_a_distinct_header_and_separate_starter_prompts(self):
        stage_markup = self.html.split('<div class="stage" id="stage">', 1)[1].split(
            '<div class="input-area">', 1
        )[0]
        input_markup = self.html.split('<div class="input-area">', 1)[1].split(
            '<section class="park-overlay"', 1
        )[0]
        for contract in (
            'class="experience-bar"',
            'id="experienceTitle"',
            "AI 聊天角",
            "返回乐园",
            'id="starterPrompts"',
            "不知道从哪里开始",
        ):
            self.assertIn(contract, stage_markup)
        self.assertNotIn('id="starterPrompts"', input_markup)

        workspace_css = self.html.split(
            "/* ===== 聊天角与冒险页：与探索乐园统一的儿童工作台 ===== */",
            1,
        )[1].split("</style>", 1)[0]
        self.assertIn("overflow-y:auto", workspace_css)
        self.assertIn("calc(var(--space-app-header) + var(--space-lg))", workspace_css)
        self.assertIn(".experience-bar {", workspace_css)
        self.assertIn(".starter-prompts {", workspace_css)

    def test_normal_chat_reply_does_not_add_a_distracting_home_bar(self):
        user_say = self.html.split("async function userSay", 1)[1].split(
            "/* ============ 动态冒险任务播放器", 1
        )[0]
        self.assertNotIn("回到主页", user_say)
        self.assertIn("memoryEvents:Array.isArray(d.memory_events)", user_say)

    def test_adventure_workspace_updates_its_real_route_and_step(self):
        start_quest = self.html.split("async function startQuest(){", 1)[1].split(
            "function showCategoryQuests", 1
        )[0]
        render_step = self.html.split("function renderQuestStep(step){", 1)[1].split(
            "async function advanceQuest", 1
        )[0]
        home = self.html.split("function home(){", 1)[1].split(
            "function poke", 1
        )[0]
        self.assertIn('id="questTurn"', self.html)
        self.assertIn("setExperienceMode('quest'", start_quest)
        self.assertIn("QUEST_STEP_LABELS[step.type]", render_step)
        self.assertIn("第 ${questStepIndex+1} 站", render_step)
        self.assertIn("setExperienceMode('chat'", home)
        self.assertIn(".choices>.feed-area,.choices>.quest-input-area", self.html)
        self.assertIn("body:not(.quest-mode) .quest-world { display:none; }", self.html)
        workspace_css = self.html.split(
            "/* ===== 聊天角与冒险页：与探索乐园统一的儿童工作台 ===== */",
            1,
        )[1].split("</style>", 1)[0]
        quest_world_rule = workspace_css.split(".quest-world {", 1)[1].split(
            "}", 1
        )[0]
        self.assertIn("position:relative", quest_world_rule)
        self.assertNotIn("position:sticky", quest_world_rule)
        self.assertNotIn("inset-block-start", quest_world_rule)

    def test_child_header_keeps_park_and_profile_controls_in_one_layout_flow(self):
        header = self.html.split('<header class="app-header"', 1)[1].split(
            "</header>", 1
        )[0]
        self.assertIn('class="app-header-actions"', header)
        self.assertLess(header.index('class="park-launcher"'), header.index('id="profileBar"'))

        actions_rule = self.html.split(".app-header-actions {", 1)[1].split("}", 1)[0]
        park_rule = self.html.split(".park-launcher {", 1)[1].split("}", 1)[0]
        profile_rule = self.html.split(".profile-bar {", 1)[1].split("}", 1)[0]
        self.assertIn("display:flex", actions_rule)
        self.assertIn("gap:var(--space-sm)", actions_rule)
        self.assertIn("margin-inline-start:auto", actions_rule)
        self.assertIn("flex:0 0 auto", park_rule)
        self.assertNotIn("margin-inline-end", park_rule)
        self.assertNotIn("position:fixed", profile_rule)

    def test_quest_cards_wrap_long_text_inside_their_grid_track(self):
        data_card_rule = self.html.split(".data-card {", 1)[1].split("}", 1)[0]
        self.assertIn("min-width:0", data_card_rule)
        self.assertIn("overflow-wrap:anywhere", data_card_rule)
        self.assertIn("white-space:normal", data_card_rule)

    def test_new_quest_choices_are_scrolled_into_view(self):
        render_choices = self.html.split("function renderChoices(list){", 1)[1].split(
            "// 显示/隐藏输入区", 1
        )[0]
        self.assertIn("requestAnimationFrame", render_choices)
        self.assertIn("if(inQuest) stage.scrollTop=stage.scrollHeight", render_choices)
        self.assertNotIn("behavior:'smooth'", render_choices)

    def test_child_ui_avoids_dark_blocks_and_mascot_status_overlay(self):
        self.assertNotIn('content:"橙橙在线"', self.html)
        primary_choice = self.html.split(".choice.primary {", 1)[1].split("}", 1)[0]
        self.assertIn("background:var(--color-accent-soft)", primary_choice)
        self.assertNotIn("background:var(--color-ink)", primary_choice)

    def test_buttons_and_icons_use_warm_action_colors_instead_of_danger_red(self):
        self.assertIn("--color-accent: oklch(51% 0.16 58)", self.tokens)
        self.assertIn("--color-recording: oklch(63% 0.14 82)", self.tokens)
        self.assertNotIn("background:var(--color-danger)", self.html)
        recording_rule = self.html.split(
            ".mic-btn:active,.mic-btn.recording {", 1
        )[1].split("}", 1)[0]
        self.assertIn("background:var(--color-recording)", recording_rule)
        self.assertNotIn("var(--color-danger)", recording_rule)

    def test_avatar_upload_supports_editing_limits_and_emoji_fallback(self):
        for contract in (
            'type="file"',
            'accept="image/jpeg,image/png,image/webp,image/gif"',
            "MAX_AVATAR_IMAGE_BYTES = 500 * 1024",
            "file.size>MAX_AVATAR_IMAGE_BYTES",
            "avatar_image_base64",
            "/api/identity/children/update",
            "function beginEditChild",
            "remove_avatar_image",
            "不上传时使用备用表情",
        ):
            self.assertIn(contract, self.html)

    def test_parent_can_optionally_reset_child_login_password_while_editing(self):
        edit_flow = self.html.split("function beginEditChild", 1)[1].split(
            "async function saveChildProfile", 1
        )[0]
        save_flow = self.html.split("async function saveChildProfile", 1)[1].split(
            "async function loadParentMemories", 1
        )[0]
        for contract in (
            'id="childCodeLabel"',
            'id="childCodeHint"',
            "新登录密码（可选）",
            "留空则保留原密码",
            "退出孩子现有登录",
            "document.getElementById('newChildCode').value=''",
            "document.getElementById('newChildCode').required=false",
            "document.getElementById('childCodeField').hidden=false",
        ):
            self.assertIn(contract, self.html if contract.startswith('id=') else edit_flow)
        self.assertIn("const accessCode=document.getElementById('newChildCode').value.trim()", save_flow)
        self.assertIn("if(accessCode) body.access_code=accessCode", save_flow)
        self.assertIn("body.access_code=accessCode", save_flow)

    def test_minor_protection_ui_collects_age_and_shows_daily_usage(self):
        for contract in (
            'id="newChildAge"',
            'min="6" max="12"',
            "age:Number(document.getElementById('newChildAge').value)",
            'id="protectionPanel"',
            "/api/identity/protection?child_id=",
            "未成年人保护模式",
            "今日聊天",
            "今日被拦截",
        ):
            self.assertIn(contract, self.html)

    def test_all_profile_surfaces_share_the_image_avatar_renderer(self):
        self.assertIn("function avatarMarkup", self.html)
        self.assertGreaterEqual(self.html.count("avatarMarkup("), 5)
        self.assertIn("profileAvatar.innerHTML=profile&&profile.has_avatar_image", self.html)
        self.assertIn("object-fit:cover", self.html)
        self.assertIn("[hidden] { display:none !important; }", self.html)

    def test_html_is_not_cached_so_mobile_refresh_receives_voice_fixes(self):
        server = (HTML_PATH.parent / "server.py").read_text(encoding="utf-8")
        self.assertIn("headers={'Cache-Control': 'no-store'}", server)

    def test_voice_is_one_tap_auto_send_with_text_fallback_and_auto_playback(self):
        for contract in (
            'id="micButton"',
            "点一下话筒开始说话",
            "正在听，说完停一下就会自动发送",
            "micButton.addEventListener('click'",
            "if(voiceRecordingActive||voiceRecognition) stopVoiceRecording(true,'manual')",
            "window.SpeechRecognition||window.webkitSpeechRecognition",
            "recognition.lang='zh-CN'",
            "recognition.continuous=false",
            "recognition.interimResults=true",
            "recognition.onspeechend",
            "scheduleVoiceStop(recognition,hasFinal?650:2200)",
            "/api/speech/synthesize",
            "await replyAudio.play()",
            "replyAudio.addEventListener('play'",
            "buddy.classList.add('talking')",
            "也可以打字告诉橙橙",
        ):
            self.assertIn(contract, self.html)
        self.assertNotIn("micButton.addEventListener('pointerdown'", self.html)
        self.assertNotIn("recognition.continuous=true", self.html)

    def test_voice_recording_is_ephemeral_and_has_server_transcription_fallback(self):
        for contract in (
            "navigator.mediaDevices.getUserMedia",
            "new MediaRecorder",
            "function stopVoiceMediaCapture",
            "function transcribeVoiceBlob",
            "/api/speech/transcribe",
            "录音完成，正在变成文字",
        ):
            self.assertIn(contract, self.html)
        self.assertNotIn("audio_base64", self.html)
        self.assertIn("no-speech", self.html)
        self.assertIn("需要家长在浏览器里允许麦克风", self.html)
        self.assertNotIn("localStorage.setItem('audio", self.html)

    def test_voice_recognition_keeps_partial_text_and_recovers_from_mobile_failures(self):
        for contract in (
            "function currentVoiceTranscript",
            "if(heard){",
            "正在发送已经听到的话",
            "code==='network'&&retryCount<1",
            "正在自动重试",
            "if(voiceMediaReady){",
            "armVoiceFallbackTimer(delay=6500)",
            "reportVoiceClientEvent('fallback_armed'",
            "reportVoiceClientEvent('fallback_fired'",
            "retryVoiceRecognition(recognition)",
            "failVoiceRecognitionWithoutAudio(recognition)",
            "function startVoiceActivityWatch(stream)",
            "reportVoiceClientEvent('media_primary'",
            "reportVoiceClientEvent('vad_speech'",
            "armVoiceFallbackTimer(10000)",
            "function setVoiceButtonProcessing",
            "if(voiceBusy||voiceFinishPromise||voiceRecordingActive",
            "reportVoiceClientEvent('recording_stop'",
            "正在听｜说完停一下自动发送，也可以再点一次发送",
            "听完啦，正在变成文字",
            "/api/speech/client-event",
            "正在把刚才的声音变成文字",
            "new Error('start-timeout')",
            "},8000)",
            "},20000)",
        ):
            self.assertIn(contract, self.html)

    def test_voice_recognition_biases_and_normalizes_chengcheng_name(self):
        for contract in (
            "function normalizeRecognitionText",
            "window.SpeechRecognitionPhrase",
            "new RecognitionPhrase('橙橙',10)",
            "code==='phrases-not-supported'&&phraseBiasApplied",
            "beginVoiceRecording(null,false,retryCount)",
            "常常|程程|成成|晨晨|承承|诚诚|橙城",
            "normalizeRecognitionText(`${voiceTranscript}${voiceInterimTranscript}`)",
        ):
            self.assertIn(contract, self.html)

    def test_quest_cards_click_to_speak_and_drag_to_feed(self):
        for contract in (
            "el.draggable=true",
            "playCardSpeech(c.text)",
            "event.dataTransfer.setData('text/plain',c.card_id)",
            "zone.addEventListener('drop'",
            "function feedQuestCard",
            "function beginTouchCardDrag",
            "function moveTouchCardDrag",
            "touch-action:none",
            "先看看这些卡片，有问题可以问我",
        ):
            self.assertIn(contract, self.html)

    def test_quest_dialogue_has_auto_voice_and_play_pause_control(self):
        for contract in (
            'id="cardAudio"',
            "function sayQuest",
            "speechTextFromHtml",
            "say(text,{...opts,voiceText:speechText})",
            "playReplySpeech(speechText)",
            "sayQuest(textHtml(data.opening",
            "sayQuest(textHtml(d.reply)",
            "pause.disabled=true",
            "button.disabled=false",
            "pause.setAttribute('aria-label','暂停橙橙语音')",
            "function playCardSpeech",
        ):
            self.assertIn(contract, self.html)

    def test_voice_backend_keeps_tts_and_stt_audio_out_of_argv_and_storage(self):
        speech_source = (HTML_PATH.parent.parent / "chengcheng" / "speech.py").read_text(encoding="utf-8")
        self.assertIn("mmx", speech_source)
        self.assertIn("GoogleSpeechTranscriber", speech_source)
        self.assertIn("pipe:0", speech_source)
        self.assertIn("pipe:1", speech_source)
        self.assertNotIn("NamedTemporaryFile", speech_source)

    def test_chat_renders_search_sources_with_safe_dom_and_links(self):
        for contract in (
            "function safeSourceUrl",
            "url.protocol==='http:'||url.protocol==='https:'",
            "function appendSourceCards",
            "document.createElement('details')",
            "heading.textContent=title",
            "text.textContent=snippet",
            "heading.target='_blank'",
            "heading.rel='noopener noreferrer'",
            "sources:Array.isArray(d.sources)?d.sources:[]",
            "appendSourceCards(bubbleBody,opts.sources)",
        ):
            self.assertIn(contract, self.html)
        self.assertNotIn("innerHTML=source", self.html)

    def test_chat_polls_and_renders_private_generated_images(self):
        for contract in (
            "function safeMediaAssetUrl",
            "url.origin!==window.location.origin",
            "const route=kind==='stream'?'streams':'assets'",
            "new RegExp(`^/api/media/${route}/[A-Za-z0-9_-]{20,80}$`)",
            "function renderMediaJob",
            "function pollMediaJob",
            "function appendMediaJobs",
            "function revealMediaCard(card)",
            "credentials:'same-origin'",
            "image.alt='橙橙生成的图片'",
            "image.loading='eager'",
            "image.className='generated-media-image'",
            "image.addEventListener('click',openViewer)",
            "image.addEventListener('load',()=>revealMediaCard(card)",
            'id="mediaViewer"',
            "function openImageViewer",
            "function closeImageViewer",
            "saveButton.dataset.mediaSave='image'",
            "保存到相册",
            "navigator.share",
            "credentials:'same-origin'",
            "appendMediaJobs(bubbleBody,opts.media)",
            "media:Array.isArray(d.media)?d.media:[]",
        ):
            self.assertIn(contract, self.html)
        self.assertNotIn("image.innerHTML", self.html)

    def test_child_can_select_resize_preview_and_send_image_for_vision(self):
        for contract in (
            'id="visionImageInput"',
            'accept="image/jpeg,image/png,image/webp,image/heic,image/heif"',
            'id="imagePreview"',
            "function prepareVisionImage",
            "canvas.toBlob(resolve,'image/jpeg',0.86)",
            "function sendPendingVisionImage",
            "fetch('/api/vision/describe'",
            "credentials:'same-origin'",
            "image_description:imageDescription",
            "clearPendingVisionImage",
        ):
            self.assertIn(contract, self.html)

    def test_generated_song_uses_private_audio_player(self):
        for contract in (
            "job.kind==='song'",
            "document.createElement('audio')",
            "audio.controls=true",
            "function safeMediaStreamUrl",
            "audio.preload='auto'",
            "audio.setAttribute('playsinline','')",
            "data-song-player",
            "saveButton.dataset.mediaSave='song'",
            "savePrivateMedia({",
            "kind:'song'",
            "保存歌曲",
            "歌曲已经唱好啦，可以播放、拖动进度，也可以保存下来反复听。",
            "attempt>=240",
            "['image','song'].includes(job.kind)",
            "点播放就能边生成边听",
        ):
            self.assertIn(contract,self.html)


if __name__ == "__main__":
    unittest.main()
