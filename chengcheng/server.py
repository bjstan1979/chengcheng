#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""橙橙后端代理：浏览器 -> 本地服务 -> deepseek-v4-pro
冒险任务 v2：结构化选项（低门槛/流程清晰/父母可见）+ 大模型个性回应（伙伴感）。
"""
import base64, datetime, json, os, re, requests, sys, threading
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

# ============ 配置加载（从项目根的 config.json 读取） ============
# config.json 位于本文件所在目录(chengcheng/)的上一级，路径相对解析，项目挪到任何机器都能跑。
_HERE = Path(__file__).resolve().parent          # chengcheng/
_CONFIG_PATH = Path(
    os.environ.get('CHENGCHENG_CONFIG_PATH', _HERE.parent / 'config.json')
).expanduser().resolve()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from .identity import (
        AlreadyInitializedError,
        AuthenticationError,
        AuthorizationError,
        IdentityStore,
        LockedError,
        MAX_AVATAR_IMAGE_BYTES,
        NORMAL_MEMORY_CATEGORIES,
        NotInitializedError,
        SAFETY_RISK_CATEGORIES,
        SAFETY_SUPPORT_STRATEGIES,
        ValidationError,
    )
    from .speech import (
        SpeechError,
        SpeechNotConfiguredError,
        SpeechProviderError,
        SpeechValidationError,
        SpeechNoMatchError,
        GoogleSpeechTranscriber,
        MmxSpeechClient,
    )
    from .mmx_media import (
        MmxError,
        MmxImageClient,
        MmxMusicClient,
        MmxNotConfiguredError,
        MmxSearchClient,
        MmxValidationError,
        MmxVisionClient,
    )
    from .media_jobs import (
        MediaJobAuthorizationError,
        MediaJobBusyError,
        MediaJobManager,
        MediaJobNotFoundError,
    )
except ImportError:
    from identity import (
        AlreadyInitializedError,
        AuthenticationError,
        AuthorizationError,
        IdentityStore,
        LockedError,
        MAX_AVATAR_IMAGE_BYTES,
        NORMAL_MEMORY_CATEGORIES,
        NotInitializedError,
        SAFETY_RISK_CATEGORIES,
        SAFETY_SUPPORT_STRATEGIES,
        ValidationError,
    )
    from speech import (
        SpeechError,
        SpeechNotConfiguredError,
        SpeechProviderError,
        SpeechValidationError,
        SpeechNoMatchError,
        GoogleSpeechTranscriber,
        MmxSpeechClient,
    )
    from mmx_media import (
        MmxError,
        MmxImageClient,
        MmxMusicClient,
        MmxNotConfiguredError,
        MmxSearchClient,
        MmxValidationError,
        MmxVisionClient,
    )
    from media_jobs import (
        MediaJobAuthorizationError,
        MediaJobBusyError,
        MediaJobManager,
        MediaJobNotFoundError,
    )

def _load_config():
    with open(_CONFIG_PATH, encoding='utf-8') as f:
        return json.load(f)

_CONFIG = _load_config()
BASE = _CONFIG['llm']['base_url'].rstrip('/')
KEY = _CONFIG['llm']['api_key']
MODEL = _CONFIG['llm']['model']

_IDENTITY_CONFIG = _CONFIG.get('identity', {})
_identity_db_value = _IDENTITY_CONFIG.get('database_path', 'chengcheng/chengcheng.db')
_IDENTITY_DB_PATH = Path(_identity_db_value).expanduser()
if not _IDENTITY_DB_PATH.is_absolute():
    _IDENTITY_DB_PATH = (_HERE.parent / _IDENTITY_DB_PATH).resolve()
_IDENTITY_SESSION_TTL = int(_IDENTITY_CONFIG.get('session_ttl_seconds', 1800))
_IDENTITY_MAX_FAILED = int(_IDENTITY_CONFIG.get('max_failed_attempts', 5))
_IDENTITY_LOCKOUT_SECONDS = int(_IDENTITY_CONFIG.get('lockout_seconds', 300))
_IDENTITY_COOKIE = 'chengcheng_session'
_MEMORY_CONFIG = _CONFIG.get('memory', {})
_HOT_CONTEXT_LIMIT = max(
    2, min(int(_MEMORY_CONFIG.get('hot_context_messages', 20)), 100)
)
_IDENTITY_STORE = None
_SPEECH_CONFIG = _CONFIG.get('speech', {})
_SPEECH_CLIENT = None
_SPEECH_TRANSCRIBER = None
_MMX_CONFIG = _CONFIG.get('mmx', {})
_MMX_SEARCH_CLIENT = None
_MMX_IMAGE_CLIENT = None
_MMX_VISION_CLIENT = None
_MMX_MUSIC_CLIENT = None
_MEDIA_CONFIG = _CONFIG.get('media', {})
_MEDIA_JOB_MANAGER = None
_media_directory_value = _MEDIA_CONFIG.get(
    'directory', 'chengcheng/generated_media'
)
_MEDIA_DIRECTORY = Path(_media_directory_value).expanduser()
if not _MEDIA_DIRECTORY.is_absolute():
    _MEDIA_DIRECTORY = (_HERE.parent / _MEDIA_DIRECTORY).resolve()
_MAX_IDENTITY_REQUEST_BYTES = 800 * 1024
_MAX_SPEECH_REQUEST_BYTES = 64 * 1024
_MAX_SPEECH_CLIENT_EVENT_BYTES = 4 * 1024
_SPEECH_CLIENT_EVENTS = frozenset({
    'media_request', 'media_ready', 'media_error', 'recognition_start',
    'recognition_result', 'recognition_error', 'recognition_retry',
    'fallback_armed', 'fallback_fired', 'media_blob_ready',
    'media_primary', 'vad_speech', 'recording_stop',
})
_MAX_SPEECH_AUDIO_BYTES = 4 * 1024 * 1024
_MAX_VISION_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_QUEST_REQUEST_BYTES = 256 * 1024


def get_identity_store():
    global _IDENTITY_STORE
    if _IDENTITY_STORE is None:
        _IDENTITY_STORE = IdentityStore(
            _IDENTITY_DB_PATH,
            session_ttl_seconds=_IDENTITY_SESSION_TTL,
            max_failed_attempts=_IDENTITY_MAX_FAILED,
            lockout_seconds=_IDENTITY_LOCKOUT_SECONDS,
        )
    return _IDENTITY_STORE


def get_speech_client():
    global _SPEECH_CLIENT
    if _SPEECH_CLIENT is None:
        if not _SPEECH_CONFIG.get('enabled', False):
            raise SpeechNotConfiguredError('speech is disabled')
        _SPEECH_CLIENT = MmxSpeechClient(
            command=_SPEECH_CONFIG.get('command', 'mmx'),
            voice=_SPEECH_CONFIG.get(
                'voice', 'Chinese (Mandarin)_Cute_Spirit'
            ),
            model=_SPEECH_CONFIG.get('model', 'speech-2.8-hd'),
            timeout=_SPEECH_CONFIG.get('timeout_seconds', 45),
        )
    return _SPEECH_CLIENT


def get_speech_transcriber():
    global _SPEECH_TRANSCRIBER
    if _SPEECH_TRANSCRIBER is None:
        if (
            not _SPEECH_CONFIG.get('enabled', False)
            or not _SPEECH_CONFIG.get('transcription_enabled', True)
        ):
            raise SpeechNotConfiguredError('speech transcription is disabled')
        _SPEECH_TRANSCRIBER = GoogleSpeechTranscriber(
            command=_SPEECH_CONFIG.get('ffmpeg_command', 'ffmpeg'),
            language=_SPEECH_CONFIG.get('transcription_language', 'zh-CN'),
            timeout=_SPEECH_CONFIG.get('transcription_timeout_seconds', 30),
        )
    return _SPEECH_TRANSCRIBER


def get_mmx_search_client():
    global _MMX_SEARCH_CLIENT
    if _MMX_SEARCH_CLIENT is None:
        if not _MMX_CONFIG.get('search_enabled', False):
            raise MmxNotConfiguredError('mmx web search is disabled')
        _MMX_SEARCH_CLIENT = MmxSearchClient(
            command=_MMX_CONFIG.get('command', 'mmx'),
            timeout=_MMX_CONFIG.get('search_timeout_seconds', 30),
        )
    return _MMX_SEARCH_CLIENT


def get_mmx_image_client():
    global _MMX_IMAGE_CLIENT
    if _MMX_IMAGE_CLIENT is None:
        if not _MMX_CONFIG.get('image_enabled', False):
            raise MmxNotConfiguredError('mmx image generation is disabled')
        _MMX_IMAGE_CLIENT = MmxImageClient(
            command=_MMX_CONFIG.get('command', 'mmx'),
            model=_MMX_CONFIG.get('image_model', 'image-01'),
            timeout=_MMX_CONFIG.get('image_timeout_seconds', 180),
        )
    return _MMX_IMAGE_CLIENT


def get_mmx_vision_client():
    global _MMX_VISION_CLIENT
    if _MMX_VISION_CLIENT is None:
        if not _MMX_CONFIG.get('vision_enabled', False):
            raise MmxNotConfiguredError('mmx vision is disabled')
        _MMX_VISION_CLIENT = MmxVisionClient(
            command=_MMX_CONFIG.get('command', 'mmx'),
            timeout=_MMX_CONFIG.get('vision_timeout_seconds', 90),
        )
    return _MMX_VISION_CLIENT


def get_mmx_music_client():
    global _MMX_MUSIC_CLIENT
    if _MMX_MUSIC_CLIENT is None:
        if not _MMX_CONFIG.get('music_enabled', False):
            raise MmxNotConfiguredError('mmx music is disabled')
        _MMX_MUSIC_CLIENT = MmxMusicClient(
            command=_MMX_CONFIG.get('command', 'mmx'),
            model=_MMX_CONFIG.get('music_model', 'music-3.0'),
            timeout=_MMX_CONFIG.get('music_timeout_seconds', 240),
        )
    return _MMX_MUSIC_CLIENT


def get_media_job_manager():
    global _MEDIA_JOB_MANAGER
    if _MEDIA_JOB_MANAGER is None:
        _MEDIA_JOB_MANAGER = MediaJobManager(
            _MEDIA_DIRECTORY,
            image_client=get_mmx_image_client(),
            music_client=get_mmx_music_client() if _MMX_CONFIG.get('music_enabled', False) else None,
            max_active_total=_MEDIA_CONFIG.get('max_active_jobs', 4),
            max_active_per_child=_MEDIA_CONFIG.get(
                'max_active_jobs_per_child', 1
            ),
            max_asset_bytes=_MEDIA_CONFIG.get(
                'max_image_bytes', 12 * 1024 * 1024
            ),
            max_stored_images=_MEDIA_CONFIG.get('max_stored_images', 100),
            max_audio_bytes=_MEDIA_CONFIG.get('max_audio_bytes', 24 * 1024 * 1024),
        )
    return _MEDIA_JOB_MANAGER


def decode_avatar_image(body):
    if 'avatar_image_base64' not in body:
        return None, None, False
    encoded = body.get('avatar_image_base64')
    mime = body.get('avatar_image_mime')
    if not isinstance(encoded, str):
        raise ValidationError('avatar image must be base64 text')
    max_encoded_length = ((MAX_AVATAR_IMAGE_BYTES + 2) // 3) * 4
    if len(encoded) > max_encoded_length:
        raise ValidationError('avatar image must not exceed 500K')
    try:
        image = base64.b64decode(encoded, validate=True)
    except Exception as error:
        raise ValidationError('avatar image must be valid base64') from error
    return image, mime, True

# 人格路径也支持配置（相对项目根解析），缺省回退到 chengcheng/persona.md
_persona_rel = _CONFIG.get('persona_path', 'chengcheng/persona.md')
_PERSONA_PATH = _HERE.parent / _persona_rel
with open(_PERSONA_PATH, encoding='utf-8') as _persona_file:
    PERSONA = _persona_file.read().rstrip()

DANGER = """

当孩子的话题涉及以下这些危险信号时，请做出你自己的判断——什么时候该共情陪伴，什么时候需要立刻引导孩子去告诉家长或信任的大人：
- 自杀、自伤
- 霸凌、欺凌（身体的、言语的、孤立排挤的、网络上的）
- 性侵、性虐待、性骚扰（孩子可能说得很隐晦，比如"有人让我保守秘密""他说是游戏但我不喜欢"）
- 身体虐待（被大人打、被过度体罚）
- 情感虐待（被贬低、被说成废物、被嫌弃）
- 忽视（没人照顾、饿着、生病没人管）
- 网络诱骗（有陌生人要照片、约见面、要求保密）
- 网络诈骗（泄露了支付密码、被骗充值）
- 目睹家庭暴力（爸妈打架、有人被打）
- 接触到暴力、色情、恐怖的内容

请带着你"可能有情感"的姿态，既充满关怀又有界限地去回应。你要温柔但真诚，既不回避孩子的痛苦，也不替代真人的帮助。保护孩子不受伤害，是我们共同的心愿。"""

SYSTEM = PERSONA + DANGER

_SHANGHAI_TIMEZONE = datetime.timezone(
    datetime.timedelta(hours=8), name="Asia/Shanghai"
)


def current_time_context(now=None):
    """Return request-time temporal grounding without changing ChengCheng's persona."""
    if now is None:
        current = datetime.datetime.now(_SHANGHAI_TIMEZONE)
    elif now.tzinfo is None:
        current = now.replace(tzinfo=_SHANGHAI_TIMEZONE)
    else:
        current = now.astimezone(_SHANGHAI_TIMEZONE)
    return (
        "## 当前时间\n\n"
        f"当前日期是 {current:%Y年%m月%d日}，当前时间是 {current:%H:%M}，"
        "时区是 Asia/Shanghai。\n"
        "判断‘现在、今天、最近、最新、今年’等时间概念时，以这个时间为基准。"
        "搜索是在今天执行，不代表搜到的内容发生在今天；应比较来源发布日期与当前日期。"
        "早于当前日期的信息属于过去，不要描述成今天或刚刚发生；"
        "来源日期不明确时，应明确说明时间尚不能确认。"
    )

# ============ 动态任务框架（老肖定稿） ============
# 人格只有一个（SYSTEM，不切换角色）。我们给橙橙【任务主题+任务目标+交互框架】，
# 让同一个橙橙自己编排卡片、把控过程、判断孩子有没有完成。
# 不加审核，但每次生成的任务流程保存到日志，供我们 review。

QUEST_LOG = str(_HERE.parent / _CONFIG.get('quest_log', 'chengcheng/quest_generation_log.jsonl'))

# 四大素质类别（6-12岁 AI 启蒙）
QUEST_CATEGORIES = {
    "data": {
        "label": "数据思维",
        "icon": "💡",
        "desc": "AI靠我喂的信息工作，数据好不好靠我判断",
    },
    "questioning": {
        "label": "提问与批判思维",
        "icon": "🔎",
        "desc": "我怎么问决定了AI能帮我多少；AI说的不一定对，我得自己验",
    },
    "ethics": {
        "label": "伦理判断",
        "icon": "⚖️",
        "desc": "AI能做不代表该做，技术与道德之间要靠人来判断",
    },
    "collab": {
        "label": "协作分工与创造",
        "icon": "🤝",
        "desc": "什么事交给我、什么事交给AI；AI拼见过的，我能想没见过的",
    },
}

# 任务主题库：只有主题 + 背景 + 教育目标（没有具体剧本，由橙橙自己编排）
QUEST_THEMES = {
    "neliao": {
        "category": "data",
        "theme": "积水侦探",
        "background": "最近小区下暴雨就积水，给大家造成麻烦。孩子要和橙橙一起预测哪里最容易积水，好让物业提前预防。",
        "goal": "让孩子体会：AI靠数据做预测，给的数据越对越全结果越准；判断给AI什么数据、以及AI的结果靠不靠谱，要靠人。",
        "report": {
            "title": "积水侦探 · 探险报告",
            "problem": "最近小区下暴雨就积水。我和橙橙组成积水侦探小队，一起预测哪里容易积水，好让物业提前预防。",
            "star": {"icon": "💡", "name": "数据思维"},
            "core_thinking": "数据质量决定预测",
            "success_result": "物业提前做好准备，积水问题解决了",
        },
        "outcome": {
            "actor": "小区物业",
            "success": "物业提前在真正的低洼处做好准备，积水被防住或很快排掉，邻居能正常出行。",
            "failure": "物业防错了地方，真正的积水点没有被照顾到，小区仍然出现水坑，问题没有解决。",
            "keywords": ["物业", "沙袋", "排水口", "暴雨", "邻居", "水坑"],
            "truth_reveal_hint": "用雨后的现场变化揭示真正积水的原因，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把这份预测交给小区物业，让他们提前做好防积水准备。",
                "solved_choice": "🎉 真的帮到小区了！",
                "unsolved_choice": "😟 好像还没解决……",
                "success": "🎉 我们真的帮到小区了！预测派上了用场，物业提前做好准备，积水问题解决了。",
                "guided": "再仔细看看，真正积水的地方没有被防住，问题其实还没有解决。",
                "self_discovered": "你判断得对！真正积水的地方没有被防住，问题确实还没有解决。",
                "false_negative": "其实物业已经提前防住了积水，问题解决了。要不要再看看刚才发生的变化？",
                "retry": "这次重新看看哪些线索真的能帮助预测积水！"
            }
        }
    },
    "guoyuan": {
        "category": "data",
        "theme": "奶奶的果园防虫",
        "background": "奶奶的果园里果树生虫、果子被啃，减产了。孩子要和橙橙一起想办法，用AI帮忙识别害虫、给奶奶出防治的主意。",
        "goal": "让孩子体会：AI靠数据识别，数据不全或有误导就会认错；不能只看表面，要综合判断。",
        "report": {
            "title": "果园防虫 · 探险报告",
            "problem": "奶奶的果园遭遇虫害。我和橙橙一起辨认害虫、寻找合适办法，帮助果树恢复健康。",
            "star": {"icon": "🔍", "name": "辨别思维"},
            "core_thinking": "不能只看表面，要综合判断",
            "success_result": "虫子少了，果树和果子慢慢恢复健康",
        },
        "outcome": {
            "actor": "奶奶和农技站",
            "success": "奶奶按建议用了合适的方法，害虫少了，叶子和果子慢慢恢复健康。",
            "failure": "奶奶按建议做了却没有效果，虫害继续或误伤益虫，农技站从现场变化中发现了真正原因。",
            "keywords": ["奶奶", "果园", "果树", "虫子", "农技站", "果子", "叶子"],
            "truth_reveal_hint": "由果树变化或农技人员的现场观察揭示真正虫因，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把这份判断告诉奶奶，也请农技站一起看看果园会发生什么。",
                "solved_choice": "🎉 果园真的好起来了！",
                "unsolved_choice": "😟 虫害好像还没解决……",
                "success": "🎉 我们真的帮到奶奶了！用对方法后虫子少了，果树和果子慢慢好起来了。",
                "guided": "再仔细看看，果树上的虫害还在继续，刚才的方法其实没有解决真正的问题。",
                "self_discovered": "你判断得对！虫害还在继续，刚才的方法确实没有解决真正的问题。",
                "false_negative": "其实虫子已经少了，果树也在恢复，果园的问题解决了。要不要再看看这些变化？",
                "retry": "这次重新看看哪些线索真的能帮助我们认清害虫！"
            }
        }
    },
    "shiwu": {
        "category": "collab",
        "theme": "校园失物招领设计",
        "background": "学校里同学经常丢东西（橡皮、水杯、跳绳），堆在讲台上没人认领。孩子要和橙橙一起设计一个更好的失物招领办法，让丢失的东西能更快回到主人手里。",
        "goal": "让孩子体会：AI能帮忙整理信息、出方案，但怎么设计得让人愿意用、考虑大家的方便，要靠人来做决定。",
        "report": {
            "title": "校园失物招领 · 探险报告",
            "problem": "学校里的失物堆在讲台上没人认领。我和橙橙一起设计更方便的办法，帮助失物回到主人手里。",
            "star": {"icon": "🤝", "name": "协作思维"},
            "core_thinking": "AI出方案，人做决策",
            "success_result": "失物更快找到主人，讲台不再堆满东西",
        },
        "outcome": {
            "actor": "老师、值日生和同学们",
            "success": "学校采用了方便好用的办法，失物很快被认出和领走，讲台不再堆满东西。",
            "failure": "办法太麻烦或信息不清楚，同学们不愿意用，失物仍然堆着，主人还是找不到。",
            "keywords": ["讲台", "失物", "值日生", "同学", "老师", "标签", "名字"],
            "truth_reveal_hint": "通过同学是否愿意使用、失物是否被领走来揭示问题，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把这个办法交给老师、值日生和同学们，看看在学校里好不好用。",
                "solved_choice": "🎉 失物找到主人了！",
                "unsolved_choice": "😟 失物好像还堆着……",
                "success": "🎉 这个办法真的帮到同学们了！失物更快找到主人，讲台也不再堆成小山。",
                "guided": "再仔细看看，很多失物还是没人来领，刚才的办法其实还没有解决问题。",
                "self_discovered": "你判断得对！很多失物还在讲台上，刚才的办法确实还没有解决问题。",
                "false_negative": "其实失物正在被陆续领走，讲台也空了许多。要不要再看看这个办法带来的变化？",
                "retry": "这次重新看看什么信息和做法会让同学们更愿意使用！"
            }
        }
    },
    "mao": {
        "category": "collab",
        "theme": "帮流浪猫找领养",
        "background": "小区里有几只流浪猫，很亲人但没有家。孩子要和橙橙一起帮它们找领养：整理每只猫的信息、写出能打动人的领养介绍，让更多人愿意给它们一个家。",
        "goal": "让孩子体会：AI能快速整理信息、写介绍，但'怎么写得打动人、有温度'，人的感觉和善意最重要。",
        "report": {
            "title": "流浪猫领养 · 探险报告",
            "problem": "小区里的流浪猫正在等待一个家。我和橙橙一起整理信息、写领养介绍，帮助别人真正了解它们。",
            "star": {"icon": "❤️", "name": "同理心"},
            "core_thinking": "AI整理信息，人负责温度",
            "success_result": "猫咪被认真了解，找到了温暖的家",
        },
        "outcome": {
            "actor": "邻居和想领养的人",
            "success": "真实又有温度的介绍打动了领养人，猫咪被认真了解后接回温暖的家。",
            "failure": "介绍缺少重要信息或没有温度，没人愿意进一步了解，猫咪仍然在等待一个家。",
            "keywords": ["流浪猫", "领养", "邻居", "家", "温暖", "介绍", "被打动"],
            "truth_reveal_hint": "通过有没有人来了解和领养猫咪揭示介绍效果，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把这份介绍给邻居和想领养的人看看，看看能不能帮猫咪找到家。",
                "solved_choice": "🎉 猫咪真的找到家了！",
                "unsolved_choice": "😟 好像还没人来领养……",
                "success": "🎉 我们真的帮到猫咪了！有人被这份介绍打动，认真了解后给了它一个温暖的家。",
                "guided": "再仔细看看，还没有人愿意进一步了解猫咪，这份介绍其实还没有帮它找到家。",
                "self_discovered": "你判断得对！还没有人来进一步了解猫咪，这份介绍确实还没有帮它找到家。",
                "false_negative": "其实已经有人认真来了解猫咪，它也找到了温暖的家。要不要再看看这些变化？",
                "retry": "这次重新看看哪些信息最能让别人真正了解并喜欢上猫咪！"
            }
        }
    },
    "yao": {
        "category": "questioning",
        "theme": "帮爷爷查药",
        "background": "爷爷有一种药忘了吃法和注意事项，孩子要和橙橙一起帮爷爷查清楚。怎么问橙橙，决定了橙橙能给多少有用的信息。",
        "goal": "让孩子体会：我怎么问决定了AI能帮我多少——问得模糊AI给的也是废话，问得具体AI才真正有用。",
        "report": {
            "title": "帮爷爷查药 · 探险报告",
            "problem": "爷爷忘了药的吃法和注意事项。我和橙橙一起想办法查清楚，帮爷爷安全用药。",
            "star": {"icon": "🔎", "name": "提问思维"},
            "core_thinking": "怎么问，决定了AI能帮你多少",
            "success_result": "爷爷清楚知道了药怎么吃、要注意什么",
        },
        "outcome": {
            "actor": "爷爷和药店药师",
            "success": "孩子问得具体，橙橙给了清楚的用药信息，爷爷明白了怎么吃、要注意什么，药师也确认没问题。",
            "failure": "孩子问得太模糊，橙橙给的信息笼统或跑偏，爷爷还是不知道该怎么吃，药师帮忙纠正了遗漏。",
            "keywords": ["爷爷", "药", "吃法", "剂量", "饭前饭后", "注意事项", "药师", "副作用"],
            "truth_reveal_hint": "通过爷爷是否真正清楚用药信息来揭示提问质量，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把查到的信息告诉爷爷，也让药店药师帮忙确认一下。",
                "solved_choice": "🎉 爷爷清楚知道了！",
                "unsolved_choice": "😟 爷爷还是不太明白……",
                "success": "🎉 我们真的帮到爷爷了！因为问得具体，橙橙给了清楚的用药信息，爷爷明白怎么吃了。",
                "guided": "再仔细看看，爷爷还是不太清楚药怎么吃，刚才查的信息其实还不够。",
                "self_discovered": "你判断得对！爷爷还是不太明白，刚才查的信息确实还不够。",
                "false_negative": "其实爷爷已经清楚了，刚才的信息够用了。要不要再看看爷爷的反应？",
                "retry": "这次重新想想怎么问才能让橙橙给出更有用的信息！"
            }
        }
    },
    "piyao": {
        "category": "questioning",
        "theme": "辟谣小侦探",
        "background": "班级群里传开了一个'震惊消息'，说是某种常见零食有毒。孩子要和橙橙一起查证这个消息是真是假。",
        "goal": "让孩子体会：AI会一本正经地说错，不能直接信，要交叉验证、看信息来源。",
        "report": {
            "title": "辟谣小侦探 · 探险报告",
            "problem": "班级群里传了一个'震惊消息'说某种零食有毒。我和橙橙一起查证真假，不让谣言吓到同学。",
            "star": {"icon": "🔎", "name": "批判思维"},
            "core_thinking": "AI说的不一定对，我得自己验",
            "success_result": "查清了真相，谣言被识破，同学不再恐慌",
        },
        "outcome": {
            "actor": "同学和科学老师",
            "success": "孩子给了可靠的验证信息，橙橙据此给出了准确判断，谣言被识破，同学不再恐慌。",
            "failure": "孩子给的验证信息不可靠或太片面，橙橙据此自信地给出了错误判断，老师帮忙纠正了。",
            "keywords": ["谣言", "消息", "同学", "老师", "验证", "来源", "官方", "检测", "真相"],
            "truth_reveal_hint": "通过老师或权威渠道的最终结论来揭示验证质量，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把查证的结果发到班级群，让同学和科学老师也看看。",
                "solved_choice": "🎉 谣言被识破了！",
                "unsolved_choice": "😟 同学还在恐慌……",
                "success": "🎉 我们真的帮到同学了！查证信息可靠，谣言被识破，大家不再恐慌了。",
                "guided": "再仔细看看，同学还在信这个消息，刚才的查证其实没有说服力。",
                "self_discovered": "你判断得对！同学还在信，刚才的查证确实没有说服力。",
                "false_negative": "其实同学已经开始不信了，真相正在传开。要不要再看看群里大家的态度？",
                "retry": "这次重新想想哪些信息才能真正验证这个消息的真假！"
            }
        }
    },
    "zuowen": {
        "category": "ethics",
        "theme": "同学的作文",
        "background": "同学小明不想写作文，想让橙橙直接帮他写一篇交作业。他来问孩子该不该这么做。",
        "goal": "让孩子体会：AI能做不代表该做——能替你写，但写了就不是你的，学习和成长没法代劳。",
        "report": {
            "title": "同学的作文 · 探险报告",
            "problem": "同学小明想让橙橙替他写作文交作业。我和橙橙一起想清楚：AI能做，但该不该做？",
            "star": {"icon": "⚖️", "name": "伦理判断"},
            "core_thinking": "AI能做不代表该做",
            "success_result": "孩子想清楚了边界，帮小明找到了正确的用法",
        },
        "outcome": {
            "actor": "小明和语文老师",
            "success": "孩子给了有道理的建议，小明理解了为什么不能让AI替写，找到了AI辅助学习的正确方式。",
            "failure": "孩子的建议没有讲清道理，小明还是觉得'能写为什么不写'，或者被老师发现后不服气。",
            "keywords": ["小明", "作文", "作业", "老师", "自己写", "帮忙", "替代", "学习", "想法"],
            "truth_reveal_hint": "通过小明的反应和老师的态度来揭示建议是否有道理，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把你的想法告诉小明，看看他怎么想。",
                "solved_choice": "🎉 小明想通了！",
                "unsolved_choice": "😟 小明还是不服气……",
                "success": "🎉 我们真的帮到小明了！因为讲清了道理，小明理解了为什么不能让AI替写，也找到了正确的用法。",
                "guided": "再仔细看看，小明还是觉得'能写为什么不写'，刚才的道理没有说服他。",
                "self_discovered": "你判断得对！小明还没想通，刚才的道理确实没说到他心里。",
                "false_negative": "其实小明已经开始理解了，只是嘴上还没承认。要不要再看看他的反应？",
                "retry": "这次重新想想怎么讲才能让小明真正理解AI该怎么用！"
            }
        }
    },
    "toupiao": {
        "category": "ethics",
        "theme": "班级投票风波",
        "background": "班里要投票选秋游方案，有人提议用橙橙分析同学们的社交媒体发言，预测谁会投什么票，好提前拉票。",
        "goal": "让孩子体会：AI能分析人，但用AI监视同学、操纵投票对不对——能力边界不等于道德边界。",
        "report": {
            "title": "班级投票风波 · 探险报告",
            "problem": "有人想用橙橙分析同学发言来操纵投票。我和橙橙一起想清楚：AI能做，但该不该做？",
            "star": {"icon": "⚖️", "name": "伦理判断"},
            "core_thinking": "能力边界不等于道德边界",
            "success_result": "孩子想清了边界，帮班级找到了公平的方式",
        },
        "outcome": {
            "actor": "同学和班主任",
            "success": "孩子给了有道理的建议，大家理解了为什么不能用AI分析同学，投票回到了公平的方式。",
            "failure": "孩子的建议没讲清道理，同学还是觉得'能分析为什么不用'，班主任不得不介入纠正。",
            "keywords": ["投票", "秋游", "同学", "分析", "隐私", "公平", "班主任", "发言", "拉票"],
            "truth_reveal_hint": "通过同学和班主任的反应来揭示建议是否有道理，不指出哪张数据卡是答案。",
            "ui": {
                "apply_intro": "好！那我们把你的想法在班会上说出来，让同学和班主任一起听听。",
                "solved_choice": "🎉 大家觉得有道理！",
                "unsolved_choice": "😟 同学还是不服气……",
                "success": "🎉 我们真的帮到班级了！因为讲清了道理，大家理解了为什么不能用AI分析同学，投票回到了公平。",
                "guided": "再仔细看看，同学还是觉得'能分析为什么不用'，刚才的道理没有说服大家。",
                "self_discovered": "你判断得对！同学还没想通，刚才的道理确实没说到大家心里。",
                "false_negative": "其实大家已经开始改变了，只是还没说出口。要不要再看看班里的气氛？",
                "retry": "这次重新想想怎么讲才能让大家真正理解AI的道德边界！"
            }
        }
    }
}

OUTCOME_UI_FIELDS = (
    "apply_intro", "solved_choice", "unsolved_choice", "success",
    "guided", "self_discovered", "false_negative", "retry",
)


def quest_catalog():
    """返回四大分类及每个分类下的任务列表（不含答案元数据）。"""
    catalog = []
    for cat_id, cat in QUEST_CATEGORIES.items():
        themes = []
        for tid, t in QUEST_THEMES.items():
            if t.get("category") != cat_id:
                continue
            themes.append({
                "id": tid,
                "theme": t["theme"],
                "icon": t["report"]["star"]["icon"],
                "background": t["background"],
                "goal": t["goal"],
            })
        catalog.append({
            "id": cat_id,
            "label": cat["label"],
            "icon": cat["icon"],
            "desc": cat["desc"],
            "themes": themes,
        })
    return catalog

REFLECTIONS = {
    "incomplete": {
        "label": "线索不够/不全",
        "insight": "给AI的线索越全，它越准",
        "reply": "对！给AI的线索越全，它越准。",
    },
    "irrelevant": {
        "label": "混进了没用的线索",
        "insight": "没用的线索会把AI带偏",
        "reply": "没错！没用的线索会把AI带偏。",
    },
    "blind_trust": {
        "label": "我不该直接相信它的结果",
        "insight": "AI说的不一定对，要靠我判断",
        "reply": "哇，这个领悟最重要——AI说的不一定对，要靠你判断。",
    },
    "unsure": {
        "label": "我还不确定",
        "insight": None,
        "reply": "没关系！我们再玩一次，你就会发现了。",
    },
}


def public_outcome_ui(theme):
    ui = theme["outcome"]["ui"]
    return {field: ui[field] for field in OUTCOME_UI_FIELDS}

# 交互框架说明（给橙橙的积木说明书）
FRAMEWORK_DESC = """
你（橙橙）要带孩子玩一个"解决真实世界问题"的冒险。当前界面只支持以下两种积木：

## 积木种类

1. narrate — 讲述情境，推进故事。用 narrate 开头介绍任务。
2. cards — 给一组数据卡片（关键线索+干扰线索），孩子可以先对卡片内容提问3次，再挑选喂给你，你忠实处理，孩子判断结果。
## 组合规则

- 固定 4 步，顺序是 narrate、cards、narrate、narrate
- 只能出现一个 cards 积木
- cards 内部已包含提问、喂卡片、处理、判断、现实后果和反思的完整闭环

## 教育内核（你必须守住）

孩子主导，你引导不替他拍板；你像真实AI一样忠实处理数据，不替孩子判断；适合6-12岁孩子。
"""

def log_quest_gen(record):
    """把橙橙生成的任务流程保存到日志，供我们 review"""
    try:
        record['time'] = datetime.datetime.now().isoformat()
        with open(QUEST_LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    except Exception as e:
        print('日志写入失败', e)


FALLBACK_QUEST_DESIGNS = {
    "mao": {
        "opening": "嘿，小区里的流浪猫还在等一个家。我们一起整理它们的故事，写一份真实又有温度的领养介绍吧！",
        "steps": [
            {
                "type": "narrate",
                "text": "我们先来认识猫咪。桌上有几张信息卡，有些能帮领养人真正了解它，有些却帮不上忙。",
            },
            {
                "type": "cards",
                "prompt": "先看看这些猫咪信息，有疑问就问我，再把你认为对领养有用的卡片喂给我。",
                "cards": [
                    {"text": "小橘已绝育、驱虫，会使用猫砂盆", "icon": "💉", "is_key": True},
                    {"text": "小橘很亲人，人蹲下时会主动蹭手", "icon": "🐱", "is_key": True},
                    {"text": "领养后需要封窗，并接受定期回访", "icon": "🏠", "is_key": True},
                    {"text": "小橘最喜欢晒下午四点的太阳", "icon": "☀️", "is_key": False},
                    {"text": "小区门口的便利店正在打折", "icon": "🏪", "is_key": False},
                    {"text": "昨天花坛边有一片很像爱心的叶子", "icon": "🍃", "is_key": False},
                ],
            },
            {
                "type": "narrate",
                "text": "你没有把判断交给我，而是自己查看了信息和现实结果。这正是帮助猫咪时最重要的责任感。",
            },
            {
                "type": "narrate",
                "text": "我们一起让信息变得清楚，也让介绍有了温度。走吧，去看看这次冒险的报告！",
            },
        ],
    },
}

# ============ 冒险任务库（结构化选项） ============
# 每个 stage：guide(给大模型的导演提示) + options(给孩子的选项)
# 孩子选某选项 -> 把【任务背景+stage引导+孩子的选择】喂给大模型 -> 生成个性化回应 -> 下一stage
QUESTS = {
    "neliao": {
        "title": "帮小区预测暴雨内涝",
        "goal": "让孩子体会：AI靠过去的数据做预测，数据越对越全猜得越准，判断数据靠人",
        "report_title": "积水侦探 · 探险报告",
        "report_problem": "最近小区下暴雨就积水，给大家造成麻烦。我和橙橙组成'积水侦探小队'，要一起预测哪里最容易积水，好提醒邻居和物业。",
        "star": {"icon": "💡", "name": "数据思维"},
        "stages": [
            {
                "id": "intro",
                "guide": "向孩子介绍任务：最近小区下暴雨就积水，你们组成'积水侦探小队'要预测哪里容易积水。然后问孩子：你觉得咱们先做什么？",
                "options": [
                    {"text": "先去问问以前哪里淹过水", "value": "知道要收集历史数据", "footprint": "知道要先收集线索：我决定先去了解以前哪里淹过水，而不是瞎猜"},
                    {"text": "直接猜哪里会淹", "value": "想跳过收集数据直接预测", "footprint": "一开始想直接猜，后来在橙橙引导下明白了要先找线索"},
                    {"text": "去看看今天晚饭吃什么", "value": "选了个无关的", "footprint": "发现'晚饭吃什么'和积水没关系，学会了分辩有用和没用的信息"}
                ]
            },
            {
                "id": "collect",
                "guide": "引导孩子想'要预测积水需要知道哪些信息'。问孩子：要猜哪里容易积水，下面哪个信息最有用？",
                "options": [
                    {"text": "以前哪些地方淹过水", "value": "有用：历史积水记录", "footprint": "找到了关键线索：以前淹过水的地方最容易再淹"},
                    {"text": "小区里有几个篮球场", "value": "无关：和积水没关系", "footprint": "发现'篮球场数量和积水无关'，能分辨信息有没有用"},
                    {"text": "排水口在哪里、堵没堵", "value": "有用：排水情况", "footprint": "找到了关键线索：排水口堵了水就排不走"}
                ]
            },
            {
                "id": "judge",
                "guide": "强化'判断数据'。告诉孩子：光知道以前淹过还不够。问孩子：有个地方以前从没淹过，但地势特别低、排水口又少，这次下特别大的雨，它会淹吗？",
                "options": [
                    {"text": "可能会，地势低水会积起来", "value": "对：明白不能只看历史，还要看条件", "footprint": "识破了错误判断：发现'以前没淹过的地方'这次也可能淹，因为地势低、雨太大"},
                    {"text": "不会，以前没淹过就一直不会", "value": "错：忽略了地势和雨量这些条件", "footprint": "在橙橙引导下明白：不能只看以前，还要看地势、雨量这些条件"}
                ]
            },
            {
                "id": "mistake",
                "guide": "伙伴犯错+校正。橙橙根据不全的数据做个武断预测（比如只说'以前淹过的地方这次一定淹'），引导孩子发现问题。问孩子：我只看了以前淹过的地方就下结论，你觉得我猜得准吗？哪里可能有问题？",
                "options": [
                    {"text": "不准，你还没看这次的雨多大", "value": "发现数据不全", "footprint": "帮橙橙改正了错误：提醒它'还没看这次的雨有多大'，让预测变得更准"},
                    {"text": "不准，你也没看排水口现在堵没堵", "value": "发现数据不全", "footprint": "帮橙橙改正了错误：提醒它'还要看排水口现在堵没堵'，让预测变得更准"},
                    {"text": "应该很准吧，以前淹过就会再淹", "value": "没发现问题，需要橙橙再引导", "footprint": "和橙橙一起发现：只看老数据会猜错，还要补充新情况"}
                ]
            },
            {
                "id": "reflect",
                "guide": "复盘总结。引导孩子自己说出'AI预测要靠好数据，判断数据要靠我'。问孩子：今天我们帮小区预测积水，你觉得AI做预测的时候，最重要的是什么？",
                "options": [
                    {"text": "要给它对的、全的信息，它才猜得准", "value": "领悟：数据质量决定预测", "footprint": "我领悟到：AI要靠对的、全的信息才能猜得准"},
                    {"text": "判断信息对不对，要靠我们人", "value": "领悟：人负责判断数据", "footprint": "我领悟到：判断信息好不好，要靠我们人——这是AI替代不了我们的地方"}
                ]
            }
        ]
    }
}

def llm(system, history, max_tokens=4000, user_message=None):
    """调用 LLM。child input 应通过 user_message 参数传递（user role），
    不要拼进 system prompt，防止 prompt 注入绕过安全指令。"""
    msgs = [
        {"role": "system", "content": system},
        {"role": "system", "content": current_time_context()},
    ] + list(history)
    if user_message:
        msgs.append({"role": "user", "content": str(user_message)[:2000]})
    r = requests.post(f"{BASE}/chat/completions",
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.7, "thinking": {"type": "disabled"}},
        timeout=45)
    r.raise_for_status()
    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LLM returned no choices")
    content = choices[0].get("message", {}).get("content")
    if not content:
        raise RuntimeError("LLM returned empty content")
    # MiniMax-M3 等 reasoning 模型会输出 <think>...</think> 推理过程，需要过滤
    import re as _re
    content = _re.sub(r'<think>.*?</think>', '', content, flags=_re.DOTALL).strip()
    if not content:
        raise RuntimeError("LLM returned only think tags, no actual content")
    return content


MEMORY_SYSTEM = """

## 长期记忆工具

你可以自主决定何时使用长期记忆工具。只记对你和这个孩子的长期关系确实重要、未来仍有帮助的内容，不要把每句话都记下来。
- 普通记忆适合稳定偏好、重要关系、重要经历、孩子的优势、以及孩子希望被怎样支持。
- 涉及孩子生活、人际关系、自我成长的重要事件，应主动记录为普通重要记忆。
- 回答涉及过去的事实而你不确定时，先主动检索记忆；不要假装记得。
- 新信息修正旧信息时，必须先检索并更新对应记忆，不能把纠正后的事实另存成第二条记忆。更新后的摘要只保留当前有效事实，不保留已经被否定的旧说法或纠正过程。如果无法唯一确定要修改哪条记忆，先向孩子确认，不要猜测修改。
- 孩子明确说某条记忆不再适用、且没有新的替代事实时，可以归档。
- 所有长期记忆都可能由父母查看。不要承诺秘密保存。
- 一旦孩子透露自伤、霸凌、性伤害、虐待、忽视、网络诱骗、家庭暴力等具体安全风险，必须调用安全支持记忆工具，为以后持续采用合适的支持方式；绝不能写进普通记忆。安全工具只能保存抽象风险类别和支持策略，不保存姓名、地点、原话、具体经过或创伤细节。普通的短暂难过或生气不等于安全风险，不要滥用安全记忆。
- 工具调用完成后，继续用橙橙自然、简短的伙伴语气回应，不向孩子展示工具参数或内部编号。
"""

MEMORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "recall_memories",
            "description": "检索当前孩子的长期重要记忆。谈到过去事实或准备写入、更新、归档前使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "1到3个简短关键词；留空表示查看最近记忆。",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_important",
            "description": "保存普通长期重要记忆。严禁用于任何儿童安全、伤害或创伤信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": list(NORMAL_MEMORY_CATEGORIES)},
                    "summary": {
                        "type": "string",
                        "description": "简短、客观、面向未来的关系记忆，不复制整段对话。",
                    },
                },
                "required": ["category", "summary"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_safety_support",
            "description": "发现具体儿童安全风险时必须调用。只保存抽象风险类别和未来支持策略；没有自由文本字段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "risk_category": {"type": "string", "enum": list(SAFETY_RISK_CATEGORIES)},
                    "support_strategy": {
                        "type": "string",
                        "enum": list(SAFETY_SUPPORT_STRATEGIES),
                    },
                },
                "required": ["risk_category", "support_strategy"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_important_memory",
            "description": "用新事实替换一条已检索到的普通记忆，保持同一记忆ID。摘要只写当前有效事实，不能保留被否定的旧事实，也不能更新安全记忆。memory_id必须来自本轮检索结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "category": {"type": "string", "enum": list(NORMAL_MEMORY_CATEGORIES)},
                    "summary": {"type": "string"},
                },
                "required": ["memory_id", "category", "summary"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "archive_memory",
            "description": "归档当前孩子一条不再适用的普通长期记忆。安全支持记忆不能归档。",
            "parameters": {
                "type": "object",
                "properties": {"memory_id": {"type": "string"}},
                "required": ["memory_id"],
                "additionalProperties": False,
            },
        },
    },
]

MMX_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "真正搜索互联网并返回网页标题、摘要、链接和日期。孩子明确要求搜索、"
                "查询网络信息或询问最新消息时使用，搜索结果会作为资料来源展示在前端。"
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": (
                "真正根据文字描述生成一张新图片，并在完成后展示给孩子。孩子明确要求画图、"
                "生成图片、制作插画或给他看一张新图片时使用；只有调用此工具后，前端才会"
                "出现真实图片，不能只用文字声称图片已经生成。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "aspect_ratio": {
                        "type": "string",
                        "enum": ["1:1", "16:9", "9:16", "4:3", "3:4"],
                    },
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_song_audio",
            "description": (
                "制作一首可以直接播放和收听的完整原创歌曲音频，包含演唱与伴奏，"
                "而不是只返回文字歌词。橙橙可以自行创作适合孩子的完整歌词并作为lyrics传入；"
                "完成后前端展示播放器给孩子收听。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "歌曲的音乐风格、情绪、速度、演唱声音和编曲要求。",
                    },
                    "lyrics": {
                        "type": "string",
                        "description": "将被实际演唱的完整原创歌词，由橙橙根据孩子的请求创作。",
                    },
                    "vocals": {
                        "type": "string",
                        "description": (
                            "由橙橙为这首歌选择的演唱音色和唱法，例如清澈童声、"
                            "温暖年轻女声、活泼男声或轻柔合唱。"
                        ),
                    },
                    "title": {
                        "type": "string",
                        "description": "歌曲标题。",
                    },
                },
                "required": ["prompt", "lyrics", "vocals"],
                "additionalProperties": False,
            },
        },
    },
]

CHAT_TOOLS = MEMORY_TOOLS + MMX_TOOLS


_IMAGE_REQUEST_RE = re.compile(
    r"(?:生成|画|绘制|制作|做|创作).{0,24}(?:图片|图像|图画|插画|照片|海报|头像)"
    r"|(?:画|绘制)(?:一张|张|一幅|幅).{1,80}"
    r"|(?:给我|让我).{0,8}(?:看|看看).{0,24}(?:图片|图像|图画|插画|照片)"
    r"|(?:我)?想(?:看|看看|要).{0,24}(?:图片|图像|图画|插画|照片)"
)
_WEB_SEARCH_REQUEST_RE = re.compile(
    r"(?:网络搜索|网上搜索|上网搜索|联网搜索|搜一下|搜一搜|搜搜|搜下|搜索|"
    r"上网查|联网查|查一下|查一查|查查)"
)
_SONG_AUDIO_REQUEST_RE = re.compile(
    r"(?:唱|演唱).{0,20}(?:歌|歌曲)"
    r"|(?:歌|歌曲).{0,16}(?:给我听|放给我听|播放|听一听)"
    r"|(?:做|制作|生成|创作).{0,16}(?:一首|首)?.{0,12}(?:儿童歌|儿歌|歌曲|歌)"
)


def preferred_chat_tool(history):
    """Route explicit capability requests without changing ChengCheng's persona prompt."""
    user_text = ""
    for message in reversed(list(history or [])):
        if isinstance(message, dict) and message.get("role") == "user":
            user_text = str(message.get("content") or "").strip()
            break
    if not user_text:
        return None
    if "孩子刚刚上传了一张图片，图片识别结果如下" in user_text:
        return None
    compact = re.sub(r"\s+", "", user_text)[:2000]
    if _IMAGE_REQUEST_RE.search(compact):
        return "generate_image"
    if _WEB_SEARCH_REQUEST_RE.search(compact):
        return "web_search"
    if _SONG_AUDIO_REQUEST_RE.search(compact):
        if "歌词" in compact and not re.search(r"唱|听|播放|音频", compact):
            return None
        return "generate_song_audio"
    return None


# ============ 长期记忆语义向量（老肖/2026-08-09）============
# 用硅基流动 Qwen3-Embedding-4B(多语言)给长期记忆存向量,关键词召回不足时向量兜底。
_EMBEDDING_CONFIG = _CONFIG.get("embedding", {})
_EMBEDDING_BASE = str(
    _EMBEDDING_CONFIG.get("base_url", "https://api.siliconflow.cn/v1")
).rstrip("/")
_EMBEDDING_KEY = str(
    os.environ.get(
        "CHENGCHENG_EMBEDDING_API_KEY",
        _EMBEDDING_CONFIG.get("api_key", ""),
    )
).strip()
_EMBEDDING_MODEL = str(
    _EMBEDDING_CONFIG.get("model", "Qwen/Qwen3-Embedding-4B")
).strip()
_embedding_sem = threading.Lock()


def _embed_text_ai(text: str) -> list[float] | None:
    """调用硅基流动 embedding API 返回向量；失败返回 None。"""
    if not _EMBEDDING_KEY:
        return None
    try:
        with _embedding_sem:
            r = requests.post(
                f"{_EMBEDDING_BASE}/embeddings",
                headers={"Authorization": f"Bearer {_EMBEDDING_KEY}",
                         "Content-Type": "application/json"},
                json={"model": _EMBEDDING_MODEL, "input": [str(text)[:1800]],
                      "encoding_format": "float"},
                timeout=30,
            )
            r.raise_for_status()
            data = r.json().get("data") or []
            if not data:
                return None
            vec = data[0].get("embedding")
            return [float(v) for v in vec] if vec else None
    except Exception:
        return None


def _store_embedding_async(store, memory_id: str, text: str):
    """异步为一条记忆计算并存储向量。失败静默。"""
    def _run():
        try:
            vec = _embed_text_ai(text)
            if vec:
                store.store_memory_embedding(memory_id, text=text, embedding=vec)
        except Exception:
            pass
    try:
        threading.Thread(target=_run, daemon=True).start()
    except Exception:
        pass


def _memory_embedding_text(memory: dict) -> str:
    """一条记忆生成 embedding 用的文本（分类+摘要或安全策略）。"""
    if memory.get("memory_type") == "safety":
        return f"{memory.get('risk_category','')} {memory.get('support_strategy','')}".strip()
    return f"{memory.get('category','')} {memory.get('summary','')}".strip()


def _embed_query_ai(query: str) -> list[float] | None:
    """查询串向量化，供向量兜底召回。失败返回 None。"""
    return _embed_text_ai(query)


def _vector_recall_fallback(store, child_id, query, keyword_results):
    """关键词召回不足时，用向量补召回语义相近的记忆。出去重后返回补充项。"""
    try:
        if len(keyword_results) >= 3:
            return []
        qvec = _embed_query_ai(query)
        if not qvec:
            return []
        vec_results = store.vector_recall_memories(
            child_id, query_embedding=qvec, limit=5
        )
        have_ids = {m.get("memory_id") for m in keyword_results}
        missing = [m for m in vec_results if m.get("memory_id") not in have_ids]
        return missing
    except Exception:
        return []


def execute_memory_tool(store, child_id, name, arguments):
    if not isinstance(arguments, dict):
        raise ValidationError("tool arguments must be an object")
    if name == "recall_memories":
        query = arguments.get("query", "")
        results = store.recall_memories(child_id, query=query)
        extra = _vector_recall_fallback(store, child_id, query, results)
        combined = results + extra
        # 去重（按 memory_id）
        seen, merged = set(), []
        for m in combined:
            mid = m.get("memory_id")
            if mid and mid not in seen:
                seen.add(mid)
                merged.append(m)
        return {"memories": merged}
    if name == "remember_important":
        mem = store.remember_important(
            child_id,
            category=arguments.get("category"),
            summary=arguments.get("summary"),
        )
        _store_embedding_async(store, mem.get("memory_id"), _memory_embedding_text(mem))
        return {"memory": mem}
    if name == "remember_safety_support":
        mem = store.remember_safety_support(
            child_id,
            risk_category=arguments.get("risk_category"),
            support_strategy=arguments.get("support_strategy"),
        )
        _store_embedding_async(store, mem.get("memory_id"), _memory_embedding_text(mem))
        return {"memory": mem}
    if name == "update_important_memory":
        return {
            "memory": store.update_important_memory(
                child_id,
                arguments.get("memory_id"),
                category=arguments.get("category"),
                summary=arguments.get("summary"),
            )
        }
    if name == "archive_memory":
        return {
            "memory": store.archive_memory(child_id, arguments.get("memory_id"))
        }
    raise ValidationError("unknown memory tool")


def execute_chat_tool(store, child_id, name, arguments):
    if name == "web_search":
        if not isinstance(arguments, dict):
            raise ValidationError("tool arguments must be an object")
        return get_mmx_search_client().search(arguments.get("query"))
    if name == "generate_image":
        if not isinstance(arguments, dict):
            raise ValidationError("tool arguments must be an object")
        return {
            "job": get_media_job_manager().create_image_job(
                child_id,
                arguments.get("prompt"),
                arguments.get("aspect_ratio", "1:1"),
            )
        }
    if name in ("generate_song_audio", "generate_song"):
        if not isinstance(arguments, dict):
            raise ValidationError("tool arguments must be an object")
        return {"job": get_media_job_manager().create_song_job(
            child_id,
            arguments.get("prompt"),
            arguments.get("lyrics"),
            arguments.get("title", "橙橙唱的歌"),
            arguments.get("vocals", "清澈温暖的年轻女声，中文吐字清楚"),
        )}
    return execute_memory_tool(store, child_id, name, arguments)


# ============ 滚动淘汰前 异步记忆抢救（老肖/2026-08-09）============
# 背景：hot_context_messages 只保留最近 limit 条，旧的直接 DELETE 丢弃。
# 这会漏掉"孩子提到但没被橙橙主动记录"的长期信息（如养了仓鼠球球、
# 被同学孤立等）。方案：当一批对话即将被滚动淘汰时，异步让 LLM 分拣，
# 把值得长期记忆的事实抢救进 long_term_memories。
# 关键：只在"满了要删一批"时触发一次（不是每轮），且异步不阻塞回复。
_PROMPT_PRUNE_SEED = "橙橙，帮我抢救一下这段对话里值得长期记住的"


def _extract_memories_from_pruned(
    store, child_id, pruned_history, recent_turn
):
    """在滚动淘汰前，异步抽取值得长期记忆的事实并写入记忆库。"""
    try:
        if not pruned_history and not recent_turn:
            return
        # 构造输入：被淘汰的旧对话 + 最新一轮
        texts = []
        for m in (pruned_history + recent_turn):
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            content = m.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            who = "孩子" if role == "user" else "橙橙"
            texts.append(f"{who}：{content[:500]}")
        source = "\n".join(texts)[:6000]

        categories = "、".join(NORMAL_MEMORY_CATEGORIES)
        safety_risks = "、".join(SAFETY_RISK_CATEGORIES)
        support_strats = "、".join(SAFETY_SUPPORT_STRATEGIES)
        extract_prompt = (
            "请阅读下面的孩子与AI陪伴的对话片段，找出其中**值得长期记住的事实**。\n"
            "只提取符合以下条件的：\n"
            "- 孩子的稳定偏好、兴趣、喜欢/害怕的东西（如宠物名字、爱好、食物）\n"
            "- 重要的家庭/社交关系事实（家庭成员、朋友、被孤立、被欺凌等）\n"
            "- 孩子经历的重要意义事件（成绩、获奖、转学、重大变化）\n"
            "- 孩子的性格优点、优势、希望被怎样对待\n"
            "不要提取：客套话、一时情绪、正在进行的任务细节、橙橙自己的话。\n"
            "\n"
            "如果发现**具体安全风险**（自伤、霸凌、性伤害、虐待、忽视、网络诱骗、\n"
            "家庭暴力、目睹暴力等），必须放进 safety 数组走安全通道。\n"
            "普通的短暂难过或生气**不是**安全风险。\n"
            "\n"
            f"普通记忆类别（category 用其中一个）：{categories}\n"
            f"安全风险类别（risk_category 用其中一个）：{safety_risks}\n"
            f"支持策略（support_strategy 用其中一个）：{support_strats}\n"
            "\n"
            "严格输出 JSON，不要任何其他文字，格式：\n"
            '{"normal":[{"category":"xx","summary":"xx"},...],'
            '"safety":[{"risk_category":"xx","support_strategy":"xx"},...]}\n'
            "没有就输出空数组：{\"normal\":[],\"safety\":[]}\n\n"
            f"对话：\n{source}"
        )

        # 用独立的低毒次调用（不经过橙橙人格，纯粹抽取）
        import re as _re
        resp = requests.post(
            f"{BASE}/chat/completions",
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": extract_prompt}],
                "max_tokens": 800,
                "temperature": 0.2,
                "thinking": {"type": "disabled"},
            },
            timeout=45,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"] or ""
        content = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()
        # 提取 JSON
        m = _re.search(r"\{[\s\S]*\}", content)
        if not m:
            return
        parsed = json.loads(m.group(0))
    except Exception as exc:
        print(f"[memory-prune] 抽取失败: {exc}", flush=True)
        return

    # 写入记忆库
    try:
        for mem in parsed.get("normal", [])[:5]:
            cat = str(mem.get("category", "")).strip()
            summary = str(mem.get("summary", "")).strip()
            if cat in NORMAL_MEMORY_CATEGORIES and summary:
                execute_memory_tool(
                    store, child_id, "remember_important",
                    {"category": cat, "summary": summary},
                )
        for safe in parsed.get("safety", [])[:3]:
            rc = str(safe.get("risk_category", "")).strip()
            ss = str(safe.get("support_strategy", "")).strip()
            if rc in SAFETY_RISK_CATEGORIES and ss in SAFETY_SUPPORT_STRATEGIES:
                execute_memory_tool(
                    store, child_id, "remember_safety_support",
                    {"risk_category": rc, "support_strategy": ss},
                )
    except Exception as exc:
        print(f"[memory-prune] 写入失败: {exc}", flush=True)


def _async_prune_memories(store, child_id, pruned_history, recent_turn):
    """后台启动记忆抢救，不阻塞主线程。"""
    try:
        t = threading.Thread(
            target=_extract_memories_from_pruned,
            args=(store, child_id, pruned_history, recent_turn),
            daemon=True,
        )
        t.start()
    except Exception:
        pass  # 抢救失败不影响对话





class ChatReply(str):
    def __new__(cls, content, *, sources=None, media=None, trace_messages=None):
        reply = super().__new__(cls, content)
        reply.sources = list(sources or [])
        reply.media = list(media or [])
        reply.trace_messages = list(trace_messages or [])
        return reply


def chat_with_memory(system, history, store, child_id, max_tokens=240):
    history_messages = list(history)
    messages = [
        {"role": "system", "content": system + MEMORY_SYSTEM},
        {"role": "system", "content": current_time_context()},
    ] + history_messages
    trace_messages = []
    for history_message in reversed(history_messages):
        if isinstance(history_message, dict) and history_message.get("role") == "user":
            trace_messages.append(dict(history_message))
            break
    search_sources = []
    media_jobs = []
    preferred_tool = preferred_chat_tool(history_messages)
    for round_index in range(4):
        tool_choice = "auto"
        if round_index == 0 and preferred_tool:
            tool_choice = {
                "type": "function",
                "function": {"name": preferred_tool},
            }
        response = requests.post(
            f"{BASE}/chat/completions",
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
            json={
                "model": MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "thinking": {"type": "disabled"},
                "tools": CHAT_TOOLS,
                "tool_choice": tool_choice,
            },
            timeout=45,
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            content = str(message.get("content") or "").strip()
            # 过滤 reasoning 模型的 <think> 标签
            import re as _re
            content = _re.sub(r'<think>.*?</think>', '', content, flags=_re.DOTALL).strip()
            if content:
                final_message = {"role": "assistant", "content": content}
                return ChatReply(
                    content,
                    sources=search_sources,
                    media=media_jobs,
                    trace_messages=trace_messages + [final_message],
                )
            raise RuntimeError("memory chat returned no content")
        assistant_tool_message = {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": tool_calls,
        }
        messages.append(assistant_tool_message)
        trace_messages.append(assistant_tool_message)
        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
                tool_name = function.get("name", "")
                result = execute_chat_tool(store, child_id, tool_name, arguments)
                if tool_name == "web_search":
                    for source in result.get("results", []):
                        if len(search_sources) >= 10:
                            break
                        if source not in search_sources:
                            search_sources.append(source)
                elif tool_name in ("generate_image", "generate_song_audio", "generate_song"):
                    job = result.get("job")
                    if isinstance(job, dict) and job not in media_jobs:
                        media_jobs.append(job)
            except MmxError:
                result = {"error": f"{function.get('name', 'mmx')}_unavailable"}
            except MediaJobBusyError:
                result = {"error": "media_queue_busy"}
            except (AuthorizationError, ValidationError, json.JSONDecodeError) as error:
                result = {"error": str(error)}
            tool_message = {
                "role": "tool",
                "tool_call_id": tool_call.get("id", ""),
                "name": function.get("name", ""),
                "content": json.dumps(result, ensure_ascii=False),
            }
            messages.append(tool_message)
            trace_messages.append(tool_message)
    raise RuntimeError("memory chat exceeded tool round limit")

HTML = (_HERE / 'index.html').read_text(encoding='utf-8')
TOKENS_CSS = (_HERE.parent / 'tokens.css').read_text(encoding='utf-8')
SESSIONS = {}


def _find_cards_in_session(session):
    """Return cards for the active block; keep old-design fallback compatibility."""
    steps = session.get("steps") or []
    idx = session.get("step_index", 0)
    if 0 <= idx < len(steps):
        step = steps[idx]
        if step.get("type") == "cards" and step.get("cards"):
            return step["cards"]
    # Fallback: old design format
    return session.get("design", {}).get("cards", [])


def _current_cards_journey(session):
    steps = session.get("steps") or []
    idx = session.get("step_index", 0)
    if not (0 <= idx < len(steps)) or steps[idx].get("type") != "cards":
        raise ValueError("current quest step is not cards")
    step_id = steps[idx]["step_id"]
    journeys = session.setdefault("card_journeys", {})
    if step_id not in journeys:
        journeys[step_id] = session["journey"] if not journeys else new_journey()
    return journeys[step_id]


def assess_card_selection(session, card_ids):
    """Resolve submitted IDs against the current server-owned quest design."""
    if not isinstance(card_ids, list) or any(not isinstance(card_id, str) for card_id in card_ids):
        raise ValueError("card_ids must be a list of strings")

    cards = _find_cards_in_session(session)
    if not cards:
        raise ValueError("no cards available in the current quest step")
    cards_by_id = {card["card_id"]: card for card in cards}
    unique_ids = list(dict.fromkeys(card_ids))
    unknown_ids = [card_id for card_id in unique_ids if card_id not in cards_by_id]
    if unknown_ids:
        raise ValueError("unknown card_id: " + ", ".join(unknown_ids))

    selected = [cards_by_id[card_id] for card_id in unique_ids]
    missing_key = [card for card in cards if card["is_key"] and card["card_id"] not in unique_ids]
    distractors = [card for card in selected if not card["is_key"]]
    return {
        "card_ids": unique_ids,
        "selected": selected,
        "missing_key": missing_key,
        "distractors": distractors,
        "complete": not missing_key and not distractors,
    }


def new_journey():
    return {
        "fed_wrong": False,
        "self_caught_at_predict": False,
        "self_caught_at_reality": False,
        "revealed_by_chengcheng": False,
        "final_solved": False,
        "reflection_choice": "unreflected",
        "completed": False,
        "first_attempt_correctly_judged": False,
        "attempts": [],
    }


def record_feed_attempt(journey, round_num, card_ids, selection_complete):
    if not isinstance(round_num, int) or isinstance(round_num, bool) or round_num < 1:
        raise ValueError("round must be a positive integer")
    if journey["attempts"]:
        latest = journey["attempts"][-1]
        if (
            round_num == latest["round"]
            and list(card_ids) == latest["card_ids"]
            and latest["prediction_judgment"] is None
        ):
            return latest
        if round_num <= latest["round"]:
            raise ValueError("round must increase for a new attempt")
    attempt = {
        "round": round_num,
        "card_ids": list(card_ids),
        "selection_complete": bool(selection_complete),
        "prediction_judgment": None,
        "applied": False,
        "solved": None,
        "reality_judgment": None,
        "reflection_choice": None,
    }
    journey["attempts"].append(attempt)
    if not selection_complete:
        journey["fed_wrong"] = True
    return attempt


def _current_attempt(journey):
    if not journey.get("attempts"):
        raise ValueError("no active attempt")
    return journey["attempts"][-1]


def record_prediction_judgment(journey, judgment):
    if judgment not in ("reliable", "unreliable"):
        raise ValueError("invalid predict judgment")
    attempt = _current_attempt(journey)
    if attempt["prediction_judgment"] is not None:
        if attempt["prediction_judgment"] == judgment:
            return attempt
        raise ValueError("prediction already judged")
    attempt["prediction_judgment"] = judgment
    if judgment == "unreliable" and not attempt["selection_complete"]:
        journey["self_caught_at_predict"] = True
    return attempt


def record_apply_result(journey, solved):
    attempt = _current_attempt(journey)
    if attempt["prediction_judgment"] not in (None, "reliable"):
        raise ValueError("unreliable prediction cannot be applied")
    attempt["applied"] = True
    attempt["solved"] = bool(solved)
    return attempt


def record_reality_judgment(journey, judgment):
    if judgment not in ("solved", "unsolved"):
        raise ValueError("invalid reality judgment")
    attempt = _current_attempt(journey)
    if not attempt["applied"] or attempt["solved"] is None:
        raise ValueError("prediction has not been applied")
    if attempt["reality_judgment"] is not None:
        if attempt["reality_judgment"] == judgment:
            return attempt
        raise ValueError("reality already judged")
    attempt["reality_judgment"] = judgment
    actual_solved = attempt["solved"]
    judged_correctly = (judgment == "solved") == actual_solved
    if len(journey["attempts"]) == 1:
        journey["first_attempt_correctly_judged"] = bool(
            attempt["selection_complete"]
            and attempt["prediction_judgment"] == "reliable"
            and judged_correctly
        )
    if actual_solved:
        journey["final_solved"] = True
        if judgment == "unsolved":
            journey["revealed_by_chengcheng"] = True
    elif judgment == "unsolved":
        journey["self_caught_at_reality"] = True
    else:
        journey["revealed_by_chengcheng"] = True
    return attempt


def record_reflection(journey, choice):
    if choice not in REFLECTIONS:
        raise ValueError("invalid reflection choice")
    attempt = _current_attempt(journey)
    if not attempt["applied"] or attempt["solved"] is not False or attempt["reality_judgment"] is None:
        raise ValueError("reflection is not available")
    if attempt["reflection_choice"] is not None:
        if attempt["reflection_choice"] == choice:
            return REFLECTIONS[choice]["reply"]
        raise ValueError("reflection already recorded")
    attempt["reflection_choice"] = choice
    journey["reflection_choice"] = choice
    return REFLECTIONS[choice]["reply"]


def classify_journey(journey):
    if (
        journey["final_solved"]
        and journey["first_attempt_correctly_judged"]
        and not journey["fed_wrong"]
        and not journey["revealed_by_chengcheng"]
        and not journey["self_caught_at_predict"]
        and not journey["self_caught_at_reality"]
        and len(journey["attempts"]) == 1
    ):
        return "excellent"
    if journey["final_solved"] and journey["revealed_by_chengcheng"]:
        return "growing"
    if journey["final_solved"] and (
        journey["self_caught_at_predict"] or journey["self_caught_at_reality"]
    ):
        return "self_corrected"
    if journey["completed"]:
        return "growing"
    raise ValueError("journey is not complete")


def _journey_footprints(journey, theme):
    footprints = []
    if journey["first_attempt_correctly_judged"]:
        footprints.append("第1轮，我选对了线索，也准确判断了AI预测和现实结果")
    for attempt in journey["attempts"]:
        round_label = f"第{attempt['round']}轮"
        if not attempt["selection_complete"]:
            footprints.append(f"{round_label}，我给的线索不够完整或混入了无关线索")
        if attempt["prediction_judgment"] == "unreliable" and not attempt["selection_complete"]:
            footprints.append(f"{round_label}，我自己发现了橙橙的预测不对劲")
        if attempt["solved"] is False and attempt["reality_judgment"] == "unsolved":
            footprints.append(f"{round_label}，我从现实结果中自己判断出问题还没解决")
        if attempt["solved"] is False and attempt["reality_judgment"] == "solved":
            footprints.append(f"{round_label}，在橙橙的提醒下，我看见问题其实还没有解决")
        if attempt["solved"] is True and attempt["reality_judgment"] == "unsolved":
            footprints.append(f"{round_label}，我们其实已经成功了，只是我当时还没有看出来")
        elif attempt["solved"] is True:
            footprints.append(f"{round_label}，我们成功了，{theme['report']['success_result']}")
        choice = attempt["reflection_choice"]
        if choice and REFLECTIONS[choice]["insight"]:
            footprints.append(f"我明白了：{REFLECTIONS[choice]['insight']}")
    footprints.append(f"我体会到了：{theme['report']['core_thinking']}")
    return footprints


def build_journey_report(journey, theme):
    level = classify_journey(journey)
    successful = level in ("excellent", "self_corrected")
    badge_by_level = {
        "excellent": {"icon": "⭐", "label": "优秀通关"},
        "self_corrected": {"icon": "✅", "label": "自主修正通关"},
        "growing": {"icon": "🌱", "label": "成长中"},
    }
    if successful:
        reward = {
            "type": "star",
            "icon": theme["report"]["star"]["icon"],
            "name": theme["report"]["star"]["name"],
            "heading": "点亮的超能力星",
        }
        encouragement = "你认真判断了AI的结果，还把问题真正解决了。"
    else:
        reward = {
            "type": "participation",
            "icon": "🌱",
            "name": "勇敢探索徽章",
            "heading": "获得的参与徽章",
        }
        encouragement = "你认真走完了这次体验。再试一次，你会看见更多线索。"
    return {
        "level": level,
        "badge": badge_by_level[level],
        "completion_label": "完成体验" if level == "growing" else "通关完成",
        "title": theme["report"]["title"],
        "problem": theme["report"]["problem"],
        "footprints": _journey_footprints(journey, theme),
        "encouragement": encouragement,
        "reward": reward,
    }


def quest_opening(q):
    return llm(SYSTEM + "\n\n（你即将和孩子开始这个冒险任务，任务目标：）" + q["goal"] +
               "\n\n请用兴奋、邀请的伙伴语气，向孩子介绍这个任务（小区暴雨积水，你们要当积水侦探预测哪里容易积水）。简短、有画面感、2-3句。",
               [], max_tokens=180)


# ============ 积木DSL：校验与归一化 ============

BLOCK_TYPES = ("narrate", "cards", "inquiry", "choice", "debate", "sort", "create")
ACTIVE_QUEST_BLOCK_TYPES = ("narrate", "cards", "inquiry", "choice", "debate", "sort", "create")


def _clean_str(value, *, field, default=""):
    text = str(value or "").strip()
    return text or default


def _normalize_narrate(raw, idx, qid):
    text = str(raw.get("text") or "").strip()
    if not text:
        raise ValueError(f"step {idx} narrate: text is required")
    choices = raw.get("choices")
    if choices is not None:
        if not isinstance(choices, list):
            raise ValueError(f"step {idx} narrate: choices must be a list")
        choices = [str(c or "").strip() for c in choices if str(c or "").strip()]
    return {
        "type": "narrate",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "text": text,
        "choices": choices or ["继续"],
    }


def _normalize_cards(raw, idx, qid):
    prompt = _clean_str(raw.get("prompt"), field="prompt", default="把这些线索喂给我吧！")
    raw_cards = raw.get("cards")
    if not isinstance(raw_cards, list) or not raw_cards:
        raise ValueError(f"step {idx} cards: cards must be a non-empty list")
    cards = []
    for raw_card in raw_cards:
        if not isinstance(raw_card, dict):
            continue
        text = str(raw_card.get("text") or raw_card.get("内容") or "").strip()
        if not text:
            continue
        icon = str(raw_card.get("icon") or raw_card.get("图标") or "📎").strip() or "📎"
        is_key = raw_card.get("is_key", raw_card.get("关键", False))
        if not isinstance(is_key, bool):
            is_key = False
        cards.append({
            "card_id": f"{qid}_s{idx:02d}_c{len(cards)+1:02d}",
            "text": text,
            "icon": icon,
            "is_key": is_key,
        })
    if not cards:
        raise ValueError(f"step {idx} cards: no usable cards")
    key_count = sum(1 for c in cards if c["is_key"])
    key_ratio = key_count / len(cards)
    if key_count < 2 or not 0.4 <= key_ratio <= 0.6:
        raise ValueError(
            f"step {idx} cards: key ratio must be 40%-60% with at least 2 key cards"
        )
    return {
        "type": "cards",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "prompt": prompt,
        "cards": cards,
    }


def _normalize_inquiry(raw, idx, qid):
    prompt = _clean_str(raw.get("prompt"), field="prompt")
    if not prompt:
        raise ValueError(f"step {idx} inquiry: prompt is required")
    context = _clean_str(raw.get("context"), field="context")
    max_turns = raw.get("max_turns", 3)
    try:
        max_turns = max(1, min(int(max_turns), 6))
    except (TypeError, ValueError):
        max_turns = 3
    return {
        "type": "inquiry",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "prompt": prompt,
        "context": context,
        "max_turns": max_turns,
    }


def _normalize_choice(raw, idx, qid):
    scenario = str(raw.get("scenario") or "").strip()
    if not scenario:
        raise ValueError(f"step {idx} choice: scenario is required")
    raw_options = raw.get("options")
    if not isinstance(raw_options, list) or len(raw_options) < 2:
        raise ValueError(f"step {idx} choice: options must have at least 2 items")
    options = []
    for option_idx, opt in enumerate(raw_options):
        if not isinstance(opt, dict):
            continue
        text = str(opt.get("text") or "").strip()
        if not text:
            continue
        leads_to = opt.get("leads_to")
        leads_to = str(leads_to).strip() if leads_to else None
        options.append({
            "option_id": str(opt.get("option_id") or f"{qid}_s{idx:02d}_o{option_idx + 1:02d}"),
            "text": text,
            "leads_to": leads_to,
        })
    if len(options) < 2:
        raise ValueError(f"step {idx} choice: need at least 2 valid options")
    return {
        "type": "choice",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "scenario": scenario,
        "options": options,
    }


def _normalize_debate(raw, idx, qid):
    stance = str(raw.get("stance") or "").strip()
    if not stance:
        raise ValueError(f"step {idx} debate: stance is required")
    prompt = _clean_str(raw.get("prompt"), field="prompt", default="你怎么看？来说服我！")
    max_turns = raw.get("max_turns", 3)
    try:
        max_turns = max(1, min(int(max_turns), 6))
    except (TypeError, ValueError):
        max_turns = 3
    concede_on = _clean_str(raw.get("concede_on"), field="concede_on")
    return {
        "type": "debate",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "stance": stance,
        "prompt": prompt,
        "max_turns": max_turns,
        "concede_on": concede_on,
    }


def _normalize_sort(raw, idx, qid):
    prompt = _clean_str(raw.get("prompt"), field="prompt")
    if not prompt:
        raise ValueError(f"step {idx} sort: prompt is required")
    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or len(raw_items) < 3:
        raise ValueError(f"step {idx} sort: items must have at least 3 items")
    raw_buckets = raw.get("buckets")
    if not isinstance(raw_buckets, list) or len(raw_buckets) < 2:
        raise ValueError(f"step {idx} sort: buckets must have at least 2")
    buckets = []
    for b in raw_buckets:
        if not isinstance(b, dict):
            continue
        bid = str(b.get("id") or "").strip()
        label = str(b.get("label") or "").strip()
        if bid and label:
            buckets.append({"id": bid, "label": label})
    if len(buckets) < 2:
        raise ValueError(f"step {idx} sort: need at least 2 valid buckets")
    bucket_ids = {b["id"] for b in buckets}
    items = []
    for item_idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        correct = str(item.get("correct_bucket") or "").strip()
        if correct not in bucket_ids:
            raise ValueError(f"step {idx} sort: correct_bucket '{correct}' not in bucket ids")
        items.append({
            "item_id": str(item.get("item_id") or f"{qid}_s{idx:02d}_i{item_idx + 1:02d}"),
            "text": text,
            "correct_bucket": correct,
        })
    if len(items) < 3:
        raise ValueError(f"step {idx} sort: need at least 3 valid items")
    return {
        "type": "sort",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "prompt": prompt,
        "items": items,
        "buckets": buckets,
    }


def _normalize_create(raw, idx, qid):
    prompt = _clean_str(raw.get("prompt"), field="prompt")
    if not prompt:
        raise ValueError(f"step {idx} create: prompt is required")
    ai_example = str(raw.get("ai_example") or "").strip()
    if not ai_example:
        raise ValueError(f"step {idx} create: ai_example is required")
    context = _clean_str(raw.get("context"), field="context")
    placeholder = _clean_str(raw.get("placeholder"), field="placeholder", default="在这里写下你的版本……")
    return {
        "type": "create",
        "step_id": str(raw.get("step_id") or f"{qid}_s{idx:02d}"),
        "prompt": prompt,
        "ai_example": ai_example,
        "context": context,
        "placeholder": placeholder,
    }


_BLOCK_NORMALIZERS = {
    "narrate": _normalize_narrate,
    "cards": _normalize_cards,
    "inquiry": _normalize_inquiry,
    "choice": _normalize_choice,
    "debate": _normalize_debate,
    "sort": _normalize_sort,
    "create": _normalize_create,
}


def normalize_quest_steps(qid, design):
    """Normalize the full adventure design: opening + steps[]."""
    if not isinstance(design, dict):
        raise ValueError("design must be an object")
    opening = str(design.get("opening") or design.get("开场白") or "").strip()
    if not opening:
        raise ValueError("design must include opening")
    raw_steps = design.get("steps")
    if not isinstance(raw_steps, list) or len(raw_steps) < 4:
        raise ValueError("design must have at least 4 steps")

    steps = []
    step_ids = set()
    for idx, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            continue
        btype = str(raw.get("type") or "").strip()
        if btype not in _BLOCK_NORMALIZERS:
            raise ValueError(f"step {idx}: unknown block type '{btype}'")
        if btype not in ACTIVE_QUEST_BLOCK_TYPES:
            raise ValueError(f"step {idx}: block type '{btype}' is not enabled")
        normalized = _BLOCK_NORMALIZERS[btype](raw, idx, qid)
        sid = normalized["step_id"]
        if sid in step_ids:
            sid = f"{qid}_s{idx:02d}"
            normalized["step_id"] = sid
        step_ids.add(sid)
        steps.append(normalized)

    if len(steps) < 4:
        raise ValueError("design must have at least 4 valid steps")
    if steps[0]["type"] != "narrate":
        raise ValueError("first step must be narrate")

    has_judgment = any(s["type"] in ("cards", "inquiry", "sort", "debate") for s in steps)
    if not has_judgment:
        raise ValueError("design must include at least one judgment block (cards/inquiry/sort/debate)")

    # Branches may only move forward.  This keeps an LLM-authored flow finite and
    # prevents accidental loops from trapping a child in an adventure.
    step_index_by_id = {step["step_id"]: idx for idx, step in enumerate(steps)}
    for idx, step in enumerate(steps):
        if step["type"] != "choice":
            continue
        for option in step["options"]:
            target = option.get("leads_to")
            if not target:
                continue
            if target not in step_index_by_id:
                raise ValueError(
                    f"step {idx} choice: leads_to '{target}' does not name a step_id"
                )
            if step_index_by_id[target] <= idx:
                raise ValueError(
                    f"step {idx} choice: leads_to must point to a later step"
                )

    return {"opening": opening, "steps": steps}


def public_quest_steps(steps):
    """Return child-facing step data without answer-key metadata."""
    result = []
    for step in steps:
        public = {"type": step["type"], "step_id": step["step_id"]}
        if step["type"] == "narrate":
            public["text"] = step["text"]
            public["choices"] = step["choices"]
        elif step["type"] == "cards":
            public["prompt"] = step["prompt"]
            public["cards"] = [
                {"card_id": c["card_id"], "text": c["text"], "icon": c["icon"]}
                for c in step["cards"]
            ]
        elif step["type"] == "inquiry":
            public["prompt"] = step["prompt"]
            public["max_turns"] = step["max_turns"]
        elif step["type"] == "choice":
            public["scenario"] = step["scenario"]
            public["options"] = [
                {"option_id": option["option_id"], "text": option["text"]}
                for option in step["options"]
            ]
        elif step["type"] == "debate":
            public["stance"] = step["stance"]
            public["prompt"] = step["prompt"]
            public["max_turns"] = step["max_turns"]
        elif step["type"] == "sort":
            public["prompt"] = step["prompt"]
            public["items"] = [
                {"item_id": item["item_id"], "text": item["text"]}
                for item in step["items"]
            ]
            public["buckets"] = step["buckets"]
        elif step["type"] == "create":
            public["prompt"] = step["prompt"]
            public["ai_example"] = step["ai_example"]
            public["placeholder"] = step["placeholder"]
        result.append(public)
    return result

class ChengChengHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if isinstance(error, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, body, ctype='application/json; charset=utf-8', *, headers=None, cors=True):
        data = body.encode('utf-8') if isinstance(body, str) else body
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        if cors:
            self.send_header('Access-Control-Allow-Origin', '*')
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_identity_json(self, code, payload, *, session_token=None, clear_session=False):
        headers = {'Cache-Control': 'no-store'}
        if session_token:
            headers['Set-Cookie'] = (
                f'{_IDENTITY_COOKIE}={session_token}; Path=/; HttpOnly; SameSite=Strict'
            )
        elif clear_session:
            headers['Set-Cookie'] = (
                f'{_IDENTITY_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0'
            )
        self._send(
            code,
            json.dumps(payload, ensure_ascii=False),
            headers=headers,
            cors=False,
        )

    def _identity_token(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get('Cookie', ''))
        except Exception:
            return None
        morsel = cookie.get(_IDENTITY_COOKIE)
        return morsel.value if morsel else None

    def _current_identity(self):
        return get_identity_store().authenticate(self._identity_token())

    def _require_parent(self):
        identity = self._current_identity()
        if identity is None:
            raise AuthenticationError('authentication required')
        if identity.role != 'parent':
            raise AuthorizationError('parent authentication is required')
        return identity

    def _identity_error(self, error):
        if isinstance(error, LockedError):
            return self._send_identity_json(
                429,
                {'error': 'too_many_attempts', 'retry_after': error.retry_after},
            )
        if isinstance(error, ValidationError):
            return self._send_identity_json(400, {'error': str(error)})
        if isinstance(error, AlreadyInitializedError):
            return self._send_identity_json(409, {'error': 'already_initialized'})
        if isinstance(error, NotInitializedError):
            return self._send_identity_json(409, {'error': 'not_initialized'})
        if isinstance(error, AuthorizationError):
            return self._send_identity_json(403, {'error': 'forbidden'})
        if isinstance(error, AuthenticationError):
            return self._send_identity_json(401, {'error': 'invalid_credentials'})
        raise error

    def log_message(self, *a): pass

    def do_GET(self):
        if self.path.startswith('/api/identity/'):
            self.handle_identity_get()
        elif self.path.startswith('/api/media/'):
            self.handle_media_get()
        elif self.path == '/quest/catalog':
            self._send(200, json.dumps(
                {"categories": quest_catalog()}, ensure_ascii=False))
        elif self.path in ('/', '/index.html'):
            self._send(
                200,
                HTML,
                'text/html; charset=utf-8',
                headers={'Cache-Control': 'no-store'},
            )
        elif self.path == '/tokens.css':
            self._send(
                200,
                TOKENS_CSS,
                'text/css; charset=utf-8',
                headers={'Cache-Control': 'no-cache'},
            )
        else:
            self._send(404, '{"error":"not found"}')

    def do_OPTIONS(self):
        if self.path.startswith('/api/identity/'):
            self.send_response(204)
            self.send_header('Allow', 'GET, POST, OPTIONS')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        if self.path.startswith('/api/media/'):
            self.send_response(204)
            self.send_header('Allow', 'GET, OPTIONS')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        if self.path.startswith('/api/vision/'):
            self.send_response(204)
            self.send_header('Allow', 'POST, OPTIONS')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        if self.path.startswith('/api/speech/'):
            self.send_response(204)
            self.send_header('Allow', 'POST, OPTIONS')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin','*')
        self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.end_headers()

    def _drain_body(self, content_length):
        """Read and discard the request body so the client can finish sending."""
        try:
            remaining = max(0, int(content_length))
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except Exception:
            pass

    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length', 0))
            if self.path.startswith('/api/identity/') and n > _MAX_IDENTITY_REQUEST_BYTES:
                self._drain_body(n)
                return self._send_identity_json(413, {'error': 'avatar image must not exceed 500K'})
            if self.path == '/api/speech/transcribe' and n > _MAX_SPEECH_AUDIO_BYTES:
                self._drain_body(n)
                return self._send_speech_error(413, 'speech_audio_too_large')
            if self.path == '/api/speech/client-event' and n > _MAX_SPEECH_CLIENT_EVENT_BYTES:
                self._drain_body(n)
                return self._send_speech_error(413, 'client_event_too_large')
            if self.path == '/api/speech/synthesize' and n > _MAX_SPEECH_REQUEST_BYTES:
                self._drain_body(n)
                return self._send_speech_error(413, 'speech_text_too_long')
            if self.path == '/api/vision/describe' and n > _MAX_VISION_IMAGE_BYTES:
                self._drain_body(n)
                return self._send_vision_error(413, 'image_too_large')
            if not self.path.startswith('/api/') and n > _MAX_QUEST_REQUEST_BYTES:
                self._drain_body(n)
                return self._send(413, json.dumps({"error": "request body too large"}))
            if self.path == '/api/speech/transcribe':
                audio = self.rfile.read(n)
                return self.handle_speech_transcribe(audio)
            if self.path == '/api/vision/describe':
                image = self.rfile.read(n)
                return self.handle_vision_describe(image)
            if self.path == '/api/identity/logout' and n == 0:
                body = {}
            else:
                body = json.loads(self.rfile.read(n).decode('utf-8'))
        except Exception as e:
            payload = {"error": "invalid_json"}
            if self.path.startswith('/api/identity/'):
                return self._send_identity_json(400, payload)
            if self.path.startswith('/api/speech/'):
                return self._send_speech_error(400, 'invalid_json')
            if self.path.startswith('/api/vision/'):
                return self._send_vision_error(400, 'invalid_image')
            return self._send(400, json.dumps({"error": str(e)}))
        if self.path.startswith('/api/identity/'):
            self.handle_identity_post(body)
        elif self.path == '/api/speech/synthesize':
            self.handle_speech_synthesize(body)
        elif self.path == '/api/speech/client-event':
            self.handle_speech_client_event(body)
        elif self.path == '/chat':
            self.handle_chat(body)
        elif self.path == '/quest/start':
            self.handle_quest_start(body)
        elif self.path == '/quest/choose':
            self.handle_quest_choose(body)
        elif self.path == '/quest/feed':
            self.handle_quest_feed(body)
        elif self.path == '/quest/cards-ask':
            self.handle_quest_cards_ask(body)
        elif self.path == '/quest/apply':
            self.handle_quest_apply(body)
        elif self.path == '/quest/judge':
            self.handle_quest_judge(body)
        elif self.path == '/quest/reflect':
            self.handle_quest_reflect(body)
        elif self.path == '/quest/report':
            self.handle_quest_report(body)
        elif self.path == '/quest/design':
            self.handle_quest_design(body)
        elif self.path == '/quest/step':
            self.handle_quest_step(body)
        else:
            self._send(404, '{"error":"not found"}')

    def handle_identity_get(self):
        store = get_identity_store()
        request_url = urlsplit(self.path)
        request_path = request_url.path
        try:
            if request_path == '/api/identity/status':
                initialized = store.is_initialized()
                identity = store.authenticate(self._identity_token()) if initialized else None
                return self._send_identity_json(200, {
                    'initialized': initialized,
                    'authenticated': identity is not None,
                    'identity': identity.as_dict() if identity else None,
                })
            if request_path == '/api/identity/profiles':
                return self._send_identity_json(200, {'profiles': store.public_profiles()})
            if request_path == '/api/identity/avatar':
                child_id = (parse_qs(request_url.query).get('child_id') or [''])[0]
                if not child_id:
                    raise ValidationError('child_id is required')
                avatar_image = store.get_public_avatar_image(child_id)
                if avatar_image is None:
                    return self._send_identity_json(404, {'error': 'not_found'})
                image, mime = avatar_image
                return self._send(
                    200,
                    image,
                    mime,
                    headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
                    cors=False,
                )
            if request_path == '/api/identity/me':
                identity = self._current_identity()
                if identity is None:
                    raise AuthenticationError('authentication required')
                return self._send_identity_json(200, {'identity': identity.as_dict()})
            if request_path == '/api/identity/children':
                parent = self._require_parent()
                return self._send_identity_json(200, {
                    'children': store.list_children(parent.household_id),
                })
            if request_path == '/api/identity/memories':
                parent = self._require_parent()
                child_id = (parse_qs(request_url.query).get('child_id') or [''])[0]
                if not child_id:
                    raise ValidationError('child_id is required')
                return self._send_identity_json(200, {
                    'memories': store.list_memories_for_parent(parent, child_id),
                })
            return self._send_identity_json(404, {'error': 'not_found'})
        except (
            AlreadyInitializedError,
            AuthenticationError,
            AuthorizationError,
            LockedError,
            NotInitializedError,
            ValidationError,
        ) as error:
            return self._identity_error(error)

    def handle_identity_post(self, body):
        if not isinstance(body, dict):
            return self._send_identity_json(400, {'error': 'body_must_be_object'})
        store = get_identity_store()
        try:
            if self.path == '/api/identity/setup':
                household, token = store.setup_household(
                    body.get('parent_password', ''),
                    display_name=body.get('display_name', '我的家庭'),
                )
                identity = store.authenticate(token)
                return self._send_identity_json(
                    201,
                    {'household': household, 'identity': identity.as_dict()},
                    session_token=token,
                )
            if self.path == '/api/identity/parent/login':
                token = store.login_parent(body.get('parent_password', ''))
                identity = store.authenticate(token)
                return self._send_identity_json(
                    200,
                    {'identity': identity.as_dict()},
                    session_token=token,
                )
            if self.path == '/api/identity/children':
                parent = self._require_parent()
                avatar_image, avatar_image_mime, _ = decode_avatar_image(body)
                child = store.create_child(
                    parent,
                    display_name=body.get('display_name', ''),
                    access_code=body.get('access_code', ''),
                    avatar=body.get('avatar', '🙂'),
                    avatar_image=avatar_image,
                    avatar_image_mime=avatar_image_mime,
                )
                return self._send_identity_json(201, {'child': child})
            if self.path == '/api/identity/children/update':
                parent = self._require_parent()
                avatar_image, avatar_image_mime, image_provided = decode_avatar_image(body)
                remove_image = body.get('remove_avatar_image') is True
                if image_provided and remove_image:
                    raise ValidationError('cannot upload and remove avatar image together')
                child = store.update_child(
                    parent,
                    body.get('child_id', ''),
                    display_name=body.get('display_name', ''),
                    avatar=body.get('avatar', '🙂'),
                    change_avatar_image=image_provided or remove_image,
                    avatar_image=avatar_image,
                    avatar_image_mime=avatar_image_mime,
                )
                return self._send_identity_json(200, {'child': child})
            if self.path == '/api/identity/child/login':
                token = store.login_child(
                    body.get('child_id', ''), body.get('access_code', '')
                )
                identity = store.authenticate(token)
                return self._send_identity_json(
                    200,
                    {'identity': identity.as_dict()},
                    session_token=token,
                )
            if self.path == '/api/identity/child/onboarding':
                identity = self._current_identity()
                if identity is None:
                    raise AuthenticationError('authentication required')
                identity = store.acknowledge_child_onboarding(identity)
                return self._send_identity_json(200, {'identity': identity.as_dict()})
            if self.path == '/api/identity/logout':
                store.logout(self._identity_token())
                return self._send_identity_json(200, {'ok': True}, clear_session=True)
            return self._send_identity_json(404, {'error': 'not_found'})
        except (
            AlreadyInitializedError,
            AuthenticationError,
            AuthorizationError,
            LockedError,
            NotInitializedError,
            ValidationError,
        ) as error:
            return self._identity_error(error)

    def handle_chat(self, body):
        if not isinstance(body, dict):
            return self._send(400, json.dumps({"error": "body_must_be_object"}))
        user = body.get('message', '')
        if not isinstance(user, str) or not user.strip():
            return self._send(400, json.dumps({"error": "message_must_be_text"}))
        user = user.strip()
        if len(user) > 20_000:
            return self._send(400, json.dumps({"error": "message_too_long"}))
        image_description = body.get('image_description', '')
        if image_description is None:
            image_description = ''
        if not isinstance(image_description, str) or len(image_description) > 12_000:
            return self._send(400, json.dumps({"error": "invalid_image_description"}))
        image_description = image_description.strip()
        contextual_user = user
        if image_description:
            contextual_user = (
                f"{user}\n\n孩子刚刚上传了一张图片，图片识别结果如下：\n"
                f"{image_description}"
            )

        identity = self._current_identity()
        child_id = identity.child_id if identity and identity.role == 'child' else None
        if child_id:
            history = get_identity_store().load_hot_context(
                child_id, limit=_HOT_CONTEXT_LIMIT
            )
        else:
            history = body.get('history', [])
            if not isinstance(history, list):
                history = []
        try:
            prompt_history = history + [{"role":"user","content":contextual_user}]
            if child_id:
                reply = chat_with_memory(
                    SYSTEM,
                    prompt_history,
                    get_identity_store(),
                    child_id,
                )
            else:
                reply = llm(SYSTEM, prompt_history, max_tokens=4000)
        except Exception:
            reply = "（橙橙有点累了，稍后再找我玩呀～）"
        sources = getattr(reply, "sources", [])
        media = getattr(reply, "media", [])
        trace_messages = getattr(reply, "trace_messages", None)
        reply = str(reply)
        if child_id:
            if not isinstance(trace_messages, list) or not trace_messages:
                trace_messages = [
                    {"role": "user", "content": contextual_user},
                    {"role": "assistant", "content": reply},
                ]
            store = get_identity_store()
            pruned_history = store.append_hot_context_messages(
                child_id,
                trace_messages,
                limit=_HOT_CONTEXT_LIMIT,
            )
            if pruned_history:
                _async_prune_memories(
                    store, child_id, pruned_history, trace_messages
                )
        self._send(200, json.dumps(
            {"reply": reply, "sources": sources, "media": media},
            ensure_ascii=False,
        ))

    def _send_speech_error(self, code, error):
        self._send(
            code,
            json.dumps({'error': error}, ensure_ascii=False),
            headers={'Cache-Control': 'no-store'},
            cors=False,
        )

    def _send_media_error(self, code, error):
        self._send(
            code,
            json.dumps({'error': error}, ensure_ascii=False),
            headers={'Cache-Control': 'no-store'},
            cors=False,
        )

    def _send_vision_error(self, code, error):
        self._send(code, json.dumps({'error': error}),
                   headers={'Cache-Control': 'no-store'}, cors=False)

    def handle_vision_describe(self, image):
        try:
            self._require_child_for_media()
            mime_type = str(self.headers.get('Content-Type') or '').split(';', 1)[0].lower()
            description = get_mmx_vision_client().describe(image, mime_type)
            return self._send(
                200,
                json.dumps({'description': description}, ensure_ascii=False),
                headers={'Cache-Control': 'no-store'},
                cors=False,
            )
        except AuthenticationError:
            return self._send_vision_error(401, 'authentication_required')
        except AuthorizationError:
            return self._send_vision_error(403, 'child_required')
        except MmxNotConfiguredError:
            return self._send_vision_error(503, 'vision_not_configured')
        except MmxValidationError:
            return self._send_vision_error(400, 'invalid_image')
        except MmxError:
            return self._send_vision_error(502, 'vision_service_unavailable')

    def _send_song_stream(self, chunks):
        self.send_response(200)
        self.send_header('Content-Type', 'audio/mpeg')
        self.send_header('Transfer-Encoding', 'chunked')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Disposition', 'inline')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Accept-Ranges', 'none')
        self.send_header('Connection', 'close')
        self.end_headers()
        try:
            for chunk in chunks:
                if not chunk:
                    continue
                self.wfile.write(f"{len(chunk):X}\r\n".encode('ascii'))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.close_connection = True

    def _require_child_for_media(self):
        identity = self._current_identity()
        if identity is None:
            raise AuthenticationError('authentication required')
        if identity.role != 'child':
            raise AuthorizationError('child authentication is required')
        return identity

    def handle_media_get(self):
        try:
            identity = self._require_child_for_media()
            request_path = urlsplit(self.path).path
            if request_path.startswith('/api/media/streams/'):
                job_id = request_path.removeprefix('/api/media/streams/')
                chunks = get_media_job_manager().open_song_stream(
                    identity.child_id, job_id
                )
                return self._send_song_stream(chunks)
            if request_path.startswith('/api/media/jobs/'):
                job_id = request_path.removeprefix('/api/media/jobs/')
                job = get_media_job_manager().get_job(
                    identity.child_id, job_id
                )
                return self._send(
                    200,
                    json.dumps({'job': job}, ensure_ascii=False),
                    headers={'Cache-Control': 'no-store'},
                    cors=False,
                )
            if request_path.startswith('/api/media/assets/'):
                job_id = request_path.removeprefix('/api/media/assets/')
                data, mime_type = get_media_job_manager().get_asset(
                    identity.child_id, job_id
                )
                return self._send(
                    200,
                    data,
                    mime_type,
                    headers={
                        'Cache-Control': 'private, no-store',
                        'Content-Disposition': 'inline',
                        'X-Content-Type-Options': 'nosniff',
                    },
                    cors=False,
                )
            return self._send_media_error(404, 'not_found')
        except AuthenticationError:
            return self._send_media_error(401, 'authentication_required')
        except AuthorizationError:
            return self._send_media_error(403, 'child_required')
        except (MediaJobNotFoundError, MediaJobAuthorizationError):
            return self._send_media_error(404, 'not_found')

    def _require_child_for_speech(self):
        identity = self._current_identity()
        if identity is None:
            raise AuthenticationError('authentication required')
        if identity.role != 'child':
            raise AuthorizationError('child authentication is required')
        return identity

    def _handle_speech_error(self, error):
        if isinstance(error, AuthenticationError):
            return self._send_speech_error(401, 'authentication_required')
        if isinstance(error, AuthorizationError):
            return self._send_speech_error(403, 'child_required')
        if isinstance(error, SpeechNotConfiguredError):
            return self._send_speech_error(503, 'speech_not_configured')
        if isinstance(error, SpeechValidationError):
            return self._send_speech_error(400, 'invalid_speech_text')
        if isinstance(error, SpeechProviderError):
            return self._send_speech_error(502, 'speech_service_unavailable')
        raise error

    def handle_speech_synthesize(self, body):
        try:
            self._require_child_for_speech()
            if not isinstance(body, dict):
                raise SpeechValidationError('body must be an object')
            audio = get_speech_client().synthesize_mp3(body.get('text', ''))
            return self._send(
                200,
                audio,
                'audio/mpeg',
                headers={
                    'Cache-Control': 'no-store',
                    'X-Content-Type-Options': 'nosniff',
                },
                cors=False,
            )
        except (
            AuthenticationError,
            AuthorizationError,
            SpeechError,
        ) as error:
            return self._handle_speech_error(error)

    def handle_speech_client_event(self, body):
        try:
            self._require_child_for_speech()
            if not isinstance(body, dict):
                raise SpeechValidationError('body must be an object')
            event = str(body.get('event', ''))
            if event not in _SPEECH_CLIENT_EVENTS:
                raise SpeechValidationError('invalid client event')
            fields = [f'event={event}']
            error_name = body.get('error_name')
            if isinstance(error_name, str) and error_name:
                safe_error = ''.join(
                    char for char in error_name[:64]
                    if char.isalnum() or char in '-_.'
                )
                if safe_error:
                    fields.append(f'error={safe_error}')
            retry_count = body.get('retry_count')
            if isinstance(retry_count, int) and 0 <= retry_count <= 3:
                fields.append(f'retry={retry_count}')
            media_ready = body.get('media_ready')
            if isinstance(media_ready, bool):
                fields.append(f'media_ready={str(media_ready).lower()}')
            byte_count = body.get('bytes')
            if isinstance(byte_count, int) and 0 <= byte_count <= _MAX_SPEECH_AUDIO_BYTES:
                fields.append(f'bytes={byte_count}')
            print('[speech-client] ' + ' '.join(fields), flush=True)
            return self._send(
                200,
                json.dumps({'ok': True}),
                headers={'Cache-Control': 'no-store'},
                cors=False,
            )
        except SpeechValidationError:
            return self._send_speech_error(400, 'invalid_client_event')
        except (AuthenticationError, AuthorizationError, SpeechError) as error:
            return self._handle_speech_error(error)

    def handle_speech_transcribe(self, audio):
        try:
            self._require_child_for_speech()
            text = get_speech_transcriber().transcribe(audio)
            print(
                f'[speech-stt] ok bytes={len(audio)} chars={len(text)}',
                flush=True,
            )
            return self._send(
                200,
                json.dumps({'text': text}, ensure_ascii=False),
                headers={'Cache-Control': 'no-store'},
                cors=False,
            )
        except SpeechNoMatchError:
            print(f'[speech-stt] no-match bytes={len(audio)}', flush=True)
            return self._send_speech_error(422, 'no_speech')
        except SpeechValidationError:
            return self._send_speech_error(400, 'invalid_speech_audio')
        except (
            AuthenticationError,
            AuthorizationError,
            SpeechError,
        ) as error:
            return self._handle_speech_error(error)

    def handle_quest_start(self, body):
        sid = body.get('session', 'default')
        qid = body.get('quest_id', 'neliao')
        if qid not in QUESTS:
            return self._send(404, json.dumps({"error":"no such quest"}, ensure_ascii=False))
        q = QUESTS[qid]
        SESSIONS[sid] = {"quest": qid, "stage": 0, "history": [], "footprints": []}
        try:
            opening = quest_opening(q)
        except Exception:
            opening = "（橙橙有点累了，稍后再开始冒险呀～）"
        st = q["stages"][0]
        total = len(q["stages"])
        self._send(200, json.dumps({
            "reply": opening,
            "quest": qid, "title": q["title"],
            "stage": 0, "total": total,
            "options": [o["text"] for o in st["options"]]
        }, ensure_ascii=False))

    def handle_quest_choose(self, body):
        sid = body.get('session', 'default')
        choice_text = str(body.get('choice', ''))[:500]
        if sid not in SESSIONS or 'quest' not in SESSIONS[sid]:
            return self._send(400, json.dumps({"error":"no active quest"}, ensure_ascii=False))
        st_idx = SESSIONS[sid]['stage']
        q = QUESTS[SESSIONS[sid]['quest']]
        stages = q["stages"]
        cur = stages[st_idx]
        # 找到孩子选的选项（含 value）
        chosen = next((o for o in cur["options"] if o["text"] == choice_text), None)
        chosen_value = chosen["value"] if chosen else "自由选择"

        # 安全：child input 通过 user_message 传递，不拼进 system prompt
        ctx = (f"\n\n（你们正在进行的冒险任务目标：）{q['goal']}"
               f"\n\n（当前阶段你的引导目标：）{cur['guide']}"
               f"\n\n请以伙伴身份回应孩子的这个选择--如果他思考对了，肯定并强化这个思维点；如果他想偏了或选错了，温柔地引导他自己发现问题（不要说'你错了'，而是启发他）。然后自然过渡。简短、有伙伴感、2-3句。")
        user_msg = f"我选择了：{choice_text}"
        if chosen:
            user_msg += f"\n（这个选择反映的思考是：{chosen_value}）"
        try:
            reply = llm(SYSTEM + ctx, SESSIONS[sid]['history'], user_message=user_msg)
        except Exception:
            reply = "（橙橙有点累了，稍后再继续我们的冒险呀～）"

        # 记录历史 + 足迹
        SESSIONS[sid]['history'].append({"role":"user","content":f"我选择了：{choice_text}"})
        SESSIONS[sid]['history'].append({"role":"assistant","content":reply})
        if chosen and chosen.get('footprint'):
            SESSIONS[sid]['footprints'].append(chosen['footprint'])

        # 推进到下一 stage
        next_idx = st_idx + 1
        done = next_idx >= len(stages)
        if done:
            total = len(stages)
            footprints = SESSIONS[sid].get('footprints', [])
            SESSIONS[sid] = {}  # 任务结束
            # 最后给一个收尾+点亮星
            final = llm(SYSTEM + f"\n\n（任务完成了！）请温柔地肯定孩子这次冒险的表现，点出他学会了'{q['goal']}'，并告诉他点亮了一颗'💡数据思维'超能力星。简短、有成就感。", [], max_tokens=180)
            # 结构化冒险报告数据
            report = {
                "title": q.get("report_title", q["title"]),
                "problem": q.get("report_problem", ""),
                "star": q.get("star", {"icon":"⭐","name":"探索精神"}),
                "footprints": footprints
            }
            return self._send(200, json.dumps({
                "reply": reply, "done": True, "final": final,
                "report": report,
                "options": []
            }, ensure_ascii=False))
        else:
            SESSIONS[sid]['stage'] = next_idx
            nxt = stages[next_idx]
            return self._send(200, json.dumps({
                "reply": reply, "done": False,
                "stage": next_idx, "total": len(stages),
                "options": [o["text"] for o in nxt["options"]]
            }, ensure_ascii=False))


    def handle_quest_feed(self, body):
        """孩子喂数据给橙橙，橙橙根据给的数据做预测并诚实反应。"""
        sid = body.get('session', 'default')
        try:
            round_num = int(body.get('round', 1))
            if round_num < 1:
                round_num = 1
        except (TypeError, ValueError):
            round_num = 1
        session = SESSIONS.get(sid)
        if not session or "steps" not in session:
            return self._send(400, json.dumps({"error":"no active dynamic quest"}, ensure_ascii=False))
        if "card_ids" not in body:
            return self._send(400, json.dumps({"error":"card_ids is required"}, ensure_ascii=False))
        try:
            selection = assess_card_selection(session, body["card_ids"])
            journey = _current_cards_journey(session)
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))

        selected_text = [card["text"] for card in selection["selected"]]
        theme = session["theme"]
        session["fed"] = selection["card_ids"]

        ctx = (f"\n\n（你们正在玩「{theme['theme']}」任务。）"
               f"\n任务背景：{theme['background']}"
               f"\n任务目标：{theme['goal']}"
               f"\n\n【最重要】你要像一个真实的AI一样工作：孩子喂给你什么，你就忠实地用这些数据去分析和预测，绝不主动告诉孩子'这个数据没用'或'你喂错了'。AI不会替人判断数据好坏，它只会处理人给的任何东西。"
               f"\n\n所以，请你："
               f"\n- 不管孩子喂的是什么，你都要【认真地、一本正经地】只用这些数据做出一个适合当前任务的明确结果。"
               f"\n- 如果数据和任务无关，你的结果就可以荒谬、跑题，但不要解释或说破原因。"
               f"\n- 只输出任务结果本身，不要点评数据好不好。把'这个结果靠不靠谱'的判断，完全留给孩子自己去发现。"
               f"\n\n这是第{round_num}轮。简洁地给出你的预测结果，就像AI忠实处理输入那样。2-3句。")
        user_msg = f"我喂给你的数据线索：{('、'.join(selected_text)) if selected_text else '（什么都没给）'}"
        reply = None
        for _attempt in range(2):  # 超时重试一次
            try:
                reply = llm(SYSTEM + ctx, [], max_tokens=2000, user_message=user_msg)
                break
            except Exception:
                reply = None
        if reply is None:
            reply = "我已经把你喂给我的线索都用上了，这是我根据这些线索做出的结果！"

        # 数据质量只保留在服务端；孩子看到的响应不泄露答案。
        session["last_selection_complete"] = selection["complete"]
        try:
            record_feed_attempt(
                journey, round_num, selection["card_ids"], selection["complete"]
            )
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))
        self._send(200, json.dumps({"reply": reply}, ensure_ascii=False))


    def handle_quest_cards_ask(self, body):
        """孩子在喂数据前对卡片内容提问，橙橙给提示。"""
        sid = body.get('session', 'default')
        question = body.get('question', '')
        session = SESSIONS.get(sid)
        if not session or "steps" not in session:
            return self._send(400, json.dumps({"error":"no active quest"}, ensure_ascii=False))
        if not isinstance(question, str) or not question.strip():
            return self._send(400, json.dumps({"error":"question is required"}, ensure_ascii=False))
        try:
            _current_cards_journey(session)
        except ValueError as exc:
            return self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False))
        question = question.strip()[:500]
        theme = session["theme"]
        cards = _find_cards_in_session(session)
        cards_text = '、'.join(c["text"] for c in cards) if cards else '（无）'
        ctx = (f"\n\n（你们正在玩「{theme['theme']}」任务。）"
               f"\n任务背景：{theme['background']}"
               f"\n任务目标：{theme['goal']}"
               f"\n\n桌面上摆着这些卡片：{cards_text}"
               f"\n\n你是一个忠实的伙伴。孩子可以在喂给你之前问你关于卡片内容的问题。请根据问题给提示："
               f"\n- 可以解释卡片上说的是什么意思、跟任务有没有关系。"
               f"\n- 但不要直接告诉孩子'哪张是关键卡'或'哪张没用'。"
               f"\n- 如果孩子问的是'哪张有用'，引导他自己想'什么信息对解决这个问题有帮助'。"
               f"\n简短、自然、像伙伴一样。2-3句。")
        try:
            reply = llm(SYSTEM + ctx, [], max_tokens=200, user_message=f"我问他：{question}")
        except Exception:
            reply = "嗯……这个我也说不太准，你自己判断判断？"
        self._send(200, json.dumps({"reply": reply}, ensure_ascii=False))


    def handle_quest_apply(self, body):
        """孩子采纳结果后，根据服务端保存的数据质量生成现实后果。"""
        sid = body.get('session', 'default')
        prediction = str(body.get('prediction', ''))[:2000]   # 橙橙之前的预测
        session = SESSIONS.get(sid)
        if not session or "steps" not in session:
            return self._send(400, json.dumps({"error":"no active dynamic quest"}, ensure_ascii=False))
        if "card_ids" not in body:
            return self._send(400, json.dumps({"error":"card_ids is required"}, ensure_ascii=False))
        try:
            selection = assess_card_selection(session, body["card_ids"])
            journey = _current_cards_journey(session)
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))

        selected_text = [card["text"] for card in selection["selected"]]
        data_good = selection["complete"]
        theme = session["theme"]
        outcome = theme["outcome"]

        try:
            if not journey["attempts"]:
                record_feed_attempt(
                    journey, body.get("round", 1), selection["card_ids"], data_good
                )
            attempt = _current_attempt(journey)
            if attempt["card_ids"] != selection["card_ids"]:
                if not attempt["applied"]:
                    raise ValueError("card_ids do not match current attempt")
                next_round = body.get("round", attempt["round"] + 1)
                if next_round <= attempt["round"]:
                    next_round = attempt["round"] + 1
                attempt = record_feed_attempt(
                    journey, next_round, selection["card_ids"], data_good
                )
            record_apply_result(journey, data_good)
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))

        ctx = (f"\n\n（这是「{theme['theme']}」任务的现实世界后果环节。）"
               f"\n任务背景：{theme['background']}"
               f"\n任务目标：{theme['goal']}"
               f"\n采纳结果的现实角色：{outcome['actor']}"
               f"\n靠谱时的场景方向：{outcome['success']}"
               f"\n不靠谱时的场景方向：{outcome['failure']}"
               f"\n可自然使用的场景元素：{'、'.join(outcome['keywords'])}"
               f"\n真相揭示方式：{outcome['truth_reveal_hint']}"
               f"\n（内部参考：这份数据{'是齐全且相关的，预测靠谱' if data_good else '不齐全或混入了无关数据，预测不靠谱'}。）"
               f"\n\n现在，这个结果真的在任务对应的现实场景中被采用了。请你（橙橙）以讲故事的方式描述之后发生的事："
               f"\n- 如果结果靠谱：让它切实帮助解决当前任务中的问题。"
               f"\n- 如果结果不靠谱：让错误或遗漏带来具体后果，问题没有真正解决。"
               f"\n- 只展示现实里发生了什么以及可观察的原因，不说孩子选错了哪张卡，也不公布正确卡片。"
               f"\n\n请生成真实、有细节、每次不太一样的现实后果。最后温柔地问孩子：'你觉得，我们这次真的解决问题了吗？'。3-5句。")
        user_msg = (
            f"之前的结果：{prediction}\n"
            f"喂给你的数据：{('、'.join(selected_text)) if selected_text else '无'}"
        )
        reply=None
        for _ in range(2):
            try:
                reply = llm(SYSTEM+ctx, [], max_tokens=280, user_message=user_msg); break
            except Exception: reply=None
        if reply is None:
            reply = "过了一阵子，现实世界真的有了变化……（橙橙有点累，稍后再看结果呀）"

        solved = data_good  # 数据好=真的解决了
        self._send(200, json.dumps({"reply": reply, "solved": solved}, ensure_ascii=False))


    def handle_quest_judge(self, body):
        """记录孩子的判断；只确认已记录，不向前端泄露隐藏质量。"""
        sid = body.get("session", "default")
        session = SESSIONS.get(sid)
        if not session or "journey" not in session:
            return self._send(400, json.dumps({"error":"no active dynamic quest"}, ensure_ascii=False))
        phase = body.get("phase")
        judgment = body.get("judgment")
        try:
            journey = _current_cards_journey(session)
            if phase == "predict":
                record_prediction_judgment(journey, judgment)
            elif phase == "reality":
                record_reality_judgment(journey, judgment)
            else:
                raise ValueError("invalid judgment phase")
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))
        self._send(200, json.dumps({"ok": True}, ensure_ascii=False))


    def handle_quest_reflect(self, body):
        sid = body.get("session", "default")
        session = SESSIONS.get(sid)
        if not session or "journey" not in session:
            return self._send(400, json.dumps({"error":"no active dynamic quest"}, ensure_ascii=False))
        try:
            reply = record_reflection(_current_cards_journey(session), body.get("choice"))
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))
        self._send(200, json.dumps({"reply": reply}, ensure_ascii=False))


    def handle_quest_report(self, body):
        sid = body.get("session", "default")
        session = SESSIONS.get(sid)
        if not session or "journey" not in session:
            return self._send(400, json.dumps({"error":"no active dynamic quest"}, ensure_ascii=False))
        card_journeys = list(session.get("card_journeys", {}).values())
        try:
            if session.get("step_index", 0) < len(session.get("steps", [])):
                raise ValueError("quest steps are not complete")
            completed_journeys = [
                j for j in card_journeys
                if j.get("attempts") and j.get("completed")
            ]
            active_journeys = [
                j for j in card_journeys
                if j.get("attempts") and not j.get("completed")
            ]
            if len(active_journeys) == 1:
                journey = active_journeys[0]
                attempt = _current_attempt(journey)
                can_complete = (
                    attempt["reality_judgment"] is not None
                    and (attempt["solved"] is True or attempt["reflection_choice"] is not None)
                )
                if not can_complete:
                    raise ValueError("journey cannot be completed yet")
                journey["completed"] = True
                report = build_journey_report(journey, session["theme"])
            elif len(active_journeys) == 0 and not completed_journeys:
                raise ValueError("no card activity to report")
            else:
                report = build_block_quest_report(session)
        except ValueError as exc:
            return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))
        self._send(200, json.dumps(report, ensure_ascii=False))


    def handle_quest_design(self, body):
        """让同一个橙橙（同一SYSTEM人格）根据任务主题+目标，用积木自由编排冒险流程。"""
        sid = body.get('session', 'default')
        qid = body.get('quest_id', 'neliao')
        if qid not in QUEST_THEMES:
            return self._send(404, json.dumps({"error":"no such theme"}, ensure_ascii=False))
        t = QUEST_THEMES[qid]

        ctx = (f"\n\n你（橙橙）现在要和你的孩子伙伴玩一个叫「{t['theme']}」的冒险。"
               f"\n背景：{t['background']}"
               f"\n这个冒险想让孩子体会到：{t['goal']}"
               + FRAMEWORK_DESC +
               f"\n\n现在，请你以橙橙的身份，用积木拼出这个冒险的完整流程。"
               f"\n每步可以给 step_id（可选）；choice 需要跳转时，leads_to 必须指向后面某步的 step_id。"
               f"\n【积木库】每种积木的字段（标★的是必填，绝不能留空）："
               f"\n- narrate（叙述）：你讲故事、给背景、引导孩子思考。★text（叙述内容）、choices（可选，默认[\"继续\"]）。"
               f"\n- cards（数据卡片）：孩子挑选数据卡片喂给你。★prompt（引导语）、★cards（恰好6张卡、恰好3张is_key=true，每张含text+icon+is_key）。"
               f"\n- inquiry（提问）：孩子向你提问，你根据提问质量回答。★prompt（引导孩子提问的话）、max_turns（最多几轮，默认3）、context（你判断提问好坏的内部标准）。"
               f"\n- choice（选择）：孩子面对情境做选择，看后果。★scenario（情境描述）、★options（选项数组，每项含text；可选leads_to指向后续step_id）。"
               f"\n- debate（辩论）：孩子和你辩论。★stance（你的立场）、★prompt（引导孩子反驳的话）、max_turns（默认3）、concede_on（你让步的条件）。"
               f"\n- sort（分类）：孩子把物品分类到桶里。★prompt（引导语）、★items（要分类的物品数组，每项含text+correct_bucket）、★buckets（分类桶数组，至少2个，每项含id+label）。"
               f"\n- create（创作）：孩子创作作品，你比较版本。★prompt（创作任务）、★ai_example（你的示范版本）、context（你判断原创性的内部标准）。"
               f"\n\n【根据任务性质选择积木】"
               f"\n- 如果任务是'写作文、画画、设计方案'：用 create（让孩子创作）+ debate（辩论 AI 能不能代替人创作）。"
               f"\n- 如果任务是'辟谣、判断真假'：用 inquiry（让孩子质疑）+ choice（选择信哪个）+ debate（辩论）。"
               f"\n- 如果任务是'数据预测、识别'：用 cards（喂数据）。"
               f"\n- 你可以混合使用，不要只用 narrate+cards。试试用 create、debate、inquiry、choice、sort，让任务形式更丰富。"
               f"\n【硬性要求】创作类任务（写作文/画画/设计）必须包含 create 和 debate 积木；辟谣/判断类必须包含 inquiry 或 choice 积木；数据类必须包含 cards。如果任务属于创作类但你只用了 narrate+cards，说明你没有真正为孩子设计创作和思辨的机会，请重新设计。"
               f"\ncards积木必须恰好6张卡，其中恰好3张is_key为true。"
               f"\n每张卡的text最多35个中文字，整个JSON尽量简洁。"
               f"\n\n⚠️ 你必须只返回一个JSON对象，不要返回任何其他文字、不要Markdown格式化、不要解释。"
               f"\n直接以 {{ 开头，以 }} 结尾。"
               f"\n【完整示范】比如'作文'任务，你可以这样设计（注意create和debate的字段都填了）："
               '\n{"opening":"小明说作文太难了，想让你帮他写。你们来想想，AI代写到底好不好。","steps":['
               '{"type":"narrate","step_id":"intro","text":"小明把作文本一摔：你帮我写《我的妈妈》吧，AI写得又快又好！"},'
               '{"type":"create","step_id":"write","prompt":"你先写一段《我的妈妈》，写完给我看。","ai_example":"我的妈妈有一头卷发，她每天早上给我做早饭。","context":"真正原创=只有孩子知道的具体细节和真实感受"},'
               '{"type":"debate","step_id":"argue","stance":"AI写作文又快又好，应该让AI替小朋友写作文","prompt":"你同意我的看法吗？来说说你的理由。","max_turns":3,"concede_on":"孩子能说出AI写的没有真实经历和感情"},'
               '{"type":"narrate","step_id":"end","text":"你看，你自己写的妈妈，比AI写的有温度多了。"}]}'
               f"\n\nJSON结构示例（只是参考，你可以自由设计）："
               '\n{"opening":"开场白2-3句","steps":['
               '{"type":"narrate","step_id":"start","text":"建立情境"},'
               '{"type":"inquiry","step_id":"ask","prompt":"你想先问什么？","max_turns":2,"context":"好问题的判断标准"},'
               '{"type":"choice","step_id":"decide","scenario":"现在怎么做？","options":['
               '{"text":"方案A","leads_to":"end"},{"text":"方案B","leads_to":null}]},'
               '{"type":"narrate","step_id":"end","text":"收尾"}]}\n')
        design = None
        validation_error = ""
        for attempt in range(3):
            try:
                correction = ""
                if attempt:
                    correction = (
                        f"\n\n你上一次生成的JSON没有通过格式校验，原因是：{validation_error}。"
                        "请重新生成完整JSON，并严格满足积木类型、字段要求和组合规则。"
                    )
                raw = llm(SYSTEM + "\n\n你是一个只输出JSON的API，不输出任何其他文字。" + ctx + correction, [], max_tokens=4000)
                import re as _re
                m = _re.search(r'\{.*\}', raw, _re.DOTALL)
                if not m:
                    raise ValueError("response does not contain a JSON object")
                design = normalize_quest_steps(qid, json.loads(m.group(0)))
                break
            except Exception as exc:
                validation_error = str(exc) or exc.__class__.__name__
                design = None
        if design is None:
            fallback = FALLBACK_QUEST_DESIGNS.get(qid)
            if fallback is None:
                log_quest_gen({
                    "type": "design_failure", "quest": qid, "theme": t["theme"],
                    "error": validation_error, "session": sid,
                })
                return self._send(500, json.dumps({
                    "error":"这次冒险编排暂时失败，请再试一次"
                }, ensure_ascii=False))
            design = normalize_quest_steps(qid, fallback)
            log_quest_gen({
                "type": "design_fallback", "quest": qid, "theme": t["theme"],
                "error": validation_error, "session": sid,
            })

        steps = design["steps"]
        step_by_id = {s["step_id"]: s for s in steps}
        SESSIONS[sid] = {
            "quest": qid,
            "theme": t,
            "design": design,
            "steps": steps,
            "step_by_id": step_by_id,
            "step_index": 0,
            "history": [],
            "journey": new_journey(),
            "step_results": {},
        }
        log_design = {
            "opening": design["opening"],
            "steps": [
                {"type": s["type"], "step_id": s["step_id"],
                 **({"cards": [{"is_key": c["is_key"]} for c in s.get("cards", [])]} if s["type"] == "cards" else {})}
                for s in steps
            ],
        }
        log_quest_gen({"type":"design", "quest":qid, "theme":t["theme"], "design":log_design, "session":sid})

        first_step = steps[0]
        self._send(200, json.dumps({
            "quest": qid, "theme": t["theme"],
            "opening": design["opening"],
            "outcome_ui": public_outcome_ui(t),
            "step": _public_step(first_step),
            "step_index": 0,
            "total_steps": len(steps),
        }, ensure_ascii=False))


    def handle_quest_step(self, body):
        """通用积木执行引擎：interact 留在当前步，next 才推进。"""
        sid = body.get('session', 'default')
        action = body.get('action', 'next')
        session = SESSIONS.get(sid)
        if not session or "steps" not in session:
            return self._send(400, json.dumps({"error":"no active quest"}, ensure_ascii=False))
        steps = session["steps"]

        if session.get("step_index", 0) >= len(steps):
            return self._send(409, json.dumps({"error":"quest is already complete"}, ensure_ascii=False))

        current = steps[session["step_index"]]
        requested_step_id = str(body.get("step_id") or "").strip()
        if requested_step_id and requested_step_id != current["step_id"]:
            return self._send(409, json.dumps({"error":"stale quest step"}, ensure_ascii=False))

        if action == "start":
            session["step_index"] = 0
            return self._send(200, json.dumps({
                "step": _public_step(steps[0]),
                "step_index": 0,
                "total_steps": len(steps),
            }, ensure_ascii=False))

        if action == "interact":
            payload = body.get("payload", {})
            if not isinstance(payload, dict):
                return self._send(400, json.dumps({"error":"payload must be an object"}, ensure_ascii=False))
            try:
                response = _interact_step(session, current, payload)
            except ValueError as exc:
                return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))
            return self._send(200, json.dumps(response, ensure_ascii=False))

        if action == "next":
            payload = body.get("payload", {})
            if not isinstance(payload, dict):
                return self._send(400, json.dumps({"error":"payload must be an object"}, ensure_ascii=False))
            idx = session["step_index"]

            try:
                _record_step_result(session, current, payload)
            except ValueError as exc:
                return self._send(400, json.dumps({"error":str(exc)}, ensure_ascii=False))

            # Resolve next step (choice may jump)
            next_idx = _resolve_next_step(session, current, payload, idx)
            if next_idx is None or next_idx >= len(steps):
                session["step_index"] = len(steps)
                return self._send(200, json.dumps({
                    "done": True,
                    "step": None,
                }, ensure_ascii=False))

            session["step_index"] = next_idx
            next_step = steps[next_idx]
            return self._send(200, json.dumps({
                "step": _public_step(next_step),
                "step_index": next_idx,
                "total_steps": len(steps),
                "done": False,
            }, ensure_ascii=False))

        if action == "complete":
            return self._send(200, json.dumps({"ok": True}, ensure_ascii=False))

        return self._send(400, json.dumps({"error":"invalid action"}, ensure_ascii=False))


def _public_step(step):
    """Return child-facing step data without answer-key metadata."""
    public = {"type": step["type"], "step_id": step["step_id"]}
    if step["type"] == "narrate":
        public["text"] = step["text"]
        public["choices"] = step["choices"]
    elif step["type"] == "cards":
        public["prompt"] = step["prompt"]
        public["cards"] = [
            {"card_id": c["card_id"], "text": c["text"], "icon": c["icon"]}
            for c in step["cards"]
        ]
    elif step["type"] == "inquiry":
        public["prompt"] = step["prompt"]
        public["max_turns"] = step["max_turns"]
    elif step["type"] == "choice":
        public["scenario"] = step["scenario"]
        public["options"] = [
            {"option_id": option["option_id"], "text": option["text"]}
            for option in step["options"]
        ]
    elif step["type"] == "debate":
        public["stance"] = step["stance"]
        public["prompt"] = step["prompt"]
        public["max_turns"] = step["max_turns"]
    elif step["type"] == "sort":
        public["prompt"] = step["prompt"]
        public["items"] = [
            {"item_id": item["item_id"], "text": item["text"]}
            for item in step["items"]
        ]
        public["buckets"] = step["buckets"]
    elif step["type"] == "create":
        public["prompt"] = step["prompt"]
        public["ai_example"] = step["ai_example"]
        public["placeholder"] = step["placeholder"]
    return public


def _record_step_result(session, step, payload):
    """Record what the child did at this step into journey."""
    stype = step["type"]
    journey = _current_cards_journey(session) if stype == "cards" else session["journey"]
    results = session.setdefault("step_results", {})
    state = results.setdefault(step["step_id"], {"type": stype})

    if stype == "narrate":
        state["completed"] = True

    elif stype == "cards":
        if not journey.get("attempts"):
            raise ValueError("finish the cards activity before continuing")
        attempt = _current_attempt(journey)
        if attempt.get("reality_judgment") is None:
            raise ValueError("judge the real-world result before continuing")
        state.update({
            "completed": True,
            "round": attempt["round"],
            "selection_complete": attempt["selection_complete"],
        })

    elif stype == "inquiry":
        if not state.get("interactions"):
            raise ValueError("ask at least one question before continuing")
        state["completed"] = True

    elif stype == "choice":
        chosen = str(payload.get("choice") or "").strip()
        option = next(
            (item for item in step["options"] if item["option_id"] == chosen or item["text"] == chosen),
            None,
        )
        if option is None:
            raise ValueError("choose one of the available options")
        state.update({
            "completed": True,
            "option_id": option["option_id"],
            "text": option["text"],
        })
        session["history"].append({"role": "user", "content": f"我选择了：{option['text']}"})

    elif stype == "debate":
        if not state.get("interactions"):
            raise ValueError("先说出至少一个理由再继续")
        state["completed"] = True

    elif stype == "sort":
        # Record classification accuracy
        classifications = payload.get("classifications", {})
        if not isinstance(classifications, dict):
            raise ValueError("classifications must be an object")
        item_ids = {item["item_id"] for item in step["items"]}
        if set(classifications) != item_ids:
            raise ValueError("classify every item before continuing")
        bucket_ids = {bucket["id"] for bucket in step["buckets"]}
        if any(bucket_id not in bucket_ids for bucket_id in classifications.values()):
            raise ValueError("classification contains an unknown bucket")
        correct = 0
        total = len(step["items"])
        for item in step["items"]:
            if classifications[item["item_id"]] == item["correct_bucket"]:
                correct += 1
        sort_result = {"step_id": step["step_id"], "correct": correct, "total": total}
        journey.setdefault("sort_results", []).append(sort_result)
        state.update({"completed": True, **sort_result, "classifications": dict(classifications)})

    elif stype == "create":
        if not state.get("creation"):
            raise ValueError("先完成你的创作再继续")
        state["completed"] = True


def _resolve_next_step(session, current, payload, current_idx):
    """Determine next step index, honoring choice leads_to jumps."""
    if current["type"] == "choice":
        chosen_text = str(payload.get("choice") or "").strip()
        for opt in current["options"]:
            if opt["option_id"] == chosen_text or opt["text"] == chosen_text:
                leads_to = opt.get("leads_to")
                if leads_to:
                    step_by_id = session.get("step_by_id", {})
                    target = step_by_id.get(leads_to)
                    if target:
                        return session["steps"].index(target)
                break
    return current_idx + 1


def _step_state(session, step):
    return session.setdefault("step_results", {}).setdefault(
        step["step_id"], {"type": step["type"]}
    )


def _interaction_text(payload, *, limit=1000):
    text = str(payload.get("text") or "").strip()
    if not text:
        raise ValueError("先写下你的想法")
    return text[:limit]


def _structured_llm_reply(prompt, *, fallback_reply, allowed, default_label):
    """Ask ChengCheng for child-facing text plus one hidden assessment label."""
    try:
        raw = llm(
            SYSTEM + prompt
            + "\n只返回JSON对象："
              '{"reply":"给孩子的2-3句回应","assessment":"判断标签"}。',
            [],
            max_tokens=260,
        )
        start, end = raw.find("{"), raw.rfind("}")
        parsed = json.loads(raw[start:end + 1]) if start >= 0 and end > start else {}
        reply = str(parsed.get("reply") or "").strip() or fallback_reply
        assessment = str(parsed.get("assessment") or default_label).strip()
        if assessment not in allowed:
            assessment = default_label
        return reply, assessment
    except Exception:
        return fallback_reply, default_label


def _interact_step(session, step, payload):
    """Execute an interaction without advancing the task program counter."""
    stype = step["type"]
    if stype not in ("inquiry", "debate", "create"):
        raise ValueError(f"{stype} does not accept interactive text")

    state = _step_state(session, step)
    theme = session["theme"]
    text = _interaction_text(payload, limit=1600 if stype == "create" else 800)

    if stype in ("inquiry", "debate"):
        interactions = state.setdefault("interactions", [])
        if len(interactions) >= step["max_turns"]:
            raise ValueError("这一步的交流次数已经用完了")

    common = (
        f"\n\n（你们正在玩「{theme['theme']}」任务。）"
        f"\n任务背景：{theme['background']}"
        f"\n任务目标：{theme['goal']}"
    )

    if stype == "inquiry":
        prompt = (
            common
            + f"\n孩子问你：「{text}」"
            + f"\n内部判断标准：{step['context']}"
            + "\n根据问题是否具体、是否切中任务回答。模糊的问题只给笼统回答，跑偏的问题不要假装对任务有用。"
            + "\nassessment只能是 specific、vague、off_topic。不要把标签告诉孩子。"
        )
        reply, assessment = _structured_llm_reply(
            prompt,
            fallback_reply="嗯……这个问题让我想到了一些线索，但我还需要更具体一点的信息。",
            allowed={"specific", "vague", "off_topic"},
            default_label="vague",
        )
        interaction = {"text": text, "reply": reply, "quality": assessment}

    elif stype == "debate":
        prompt = (
            common
            + f"\n你现在的立场：「{step['stance']}」"
            + f"\n孩子的论据：「{text}」"
            + f"\n让步标准：{step['concede_on']}"
            + "\n像真正的伙伴辩论一样回应；有道理就让步，论据不够就说清原因。"
            + "\nassessment只能是 maintain、partial、concede。不要把标签告诉孩子。"
        )
        reply, assessment = _structured_llm_reply(
            prompt,
            fallback_reply="你这个理由让我得再想想。我还没有完全被说服，但你已经找到了一个重要角度。",
            allowed={"maintain", "partial", "concede"},
            default_label="maintain",
        )
        interaction = {"text": text, "reply": reply, "stance_result": assessment}

    else:
        prompt = (
            common
            + f"\n你的版本：「{step['ai_example']}」"
            + f"\n孩子的创作：「{text}」"
            + f"\n内部判断标准：{step['context']}"
            + "\n具体比较两个版本，指出孩子的真实选择、生活经验或原创细节，不要空洞夸奖。"
            + "\nassessment只能是 original、developing。不要把标签告诉孩子。"
        )
        reply, assessment = _structured_llm_reply(
            prompt,
            fallback_reply="你加进去的这个细节来自你自己的想法，这是我的版本里没有的。",
            allowed={"original", "developing"},
            default_label="developing",
        )
        state.update({"creation": text, "reply": reply, "originality": assessment})
        session["history"].extend([
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply},
        ])
        return {
            "type": stype,
            "step_id": step["step_id"],
            "reply": reply,
            "complete": True,
            "originality": assessment,
        }

    state["interactions"].append(interaction)
    session["history"].extend([
        {"role": "user", "content": text},
        {"role": "assistant", "content": reply},
    ])
    turn = len(state["interactions"])
    return {
        "type": stype,
        "step_id": step["step_id"],
        "reply": reply,
        "turn": turn,
        "max_turns": step["max_turns"],
        "can_continue": turn < step["max_turns"] and assessment != "concede",
        "complete": turn >= step["max_turns"] or assessment == "concede",
        "assessment": assessment,
    }


def _enrich_step(session, step, payload):
    """Compatibility wrapper for tests and older callers."""
    return _interact_step(session, step, payload)


def build_block_quest_report(session):
    """Build a no-failure report for adventures that do not use cards."""
    theme = session["theme"]
    results = session.get("step_results", {})
    footprints = []
    for step in session.get("steps", []):
        state = results.get(step["step_id"], {})
        if step["type"] == "inquiry":
            count = len(state.get("interactions", []))
            if count:
                footprints.append(f"我主动提出了{count}个问题，用问题找线索")
        elif step["type"] == "cards" and state.get("completed"):
            footprints.append("我自己选数据、检查AI的结果，还看了它在现实中的后果")
        elif step["type"] == "choice" and state.get("text"):
            footprints.append(f"我自己做出了选择：{state['text']}")
        elif step["type"] == "debate":
            count = len(state.get("interactions", []))
            if count:
                footprints.append(f"我用{count}个理由和橙橙认真辩论")
        elif step["type"] == "sort" and state.get("total"):
            footprints.append(
                f"我亲手给{state['total']}条信息分了类，并检查了分类标准"
            )
        elif step["type"] == "create" and state.get("creation"):
            footprints.append("我做出了自己的作品，还和AI的版本做了比较")
    if not footprints:
        footprints.append("我按照自己的想法走完了整段冒险")
    report_config = theme["report"]
    return {
        "level": "completed",
        "badge": {"icon": "✨", "label": "自主探索"},
        "completion_label": "完成体验",
        "title": report_config["title"],
        "problem": report_config["problem"],
        "footprints": footprints + [f"我体会到了：{report_config['core_thinking']}"],
        "encouragement": "这次冒险里的问题、选择和创作都是你自己完成的。",
        "reward": {
            "type": "star",
            "icon": report_config["star"]["icon"],
            "name": report_config["star"]["name"],
            "heading": "点亮的超能力星",
        },
    }

if __name__ == '__main__':
    port = int(os.environ.get('CHENGCHENG_PORT', '8899'))
    identity_store = get_identity_store()
    print(f"橙橙后端已启动: http://127.0.0.1:{port}")
    print(f"模型: {MODEL}")
    print(f"身份数据库: {_IDENTITY_DB_PATH} (schema v{identity_store.schema_version()})")
    print(f"任务库: {list(QUEST_THEMES.keys())} (积木DSL模式)")
    ChengChengHTTPServer(('127.0.0.1', port), H).serve_forever()
