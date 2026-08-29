"""
## Documentation
Quickstart: https://github.com/google-gemini/cookbook/blob/main/quickstarts/Get_started_LiveAPI.py

## Setup

To install the dependencies for this script, run:

```
pip install google-genai opencv-python pyaudio pillow mss
```
"""
import os
import aioconsole
import asyncio
import base64
import io
import traceback
import cv2
import PIL.Image
import glob
import numpy as np
from google import genai
from google.genai import types
import sys
import websockets
import soundfile as sf
from datetime import datetime, timedelta
import scipy.signal
from collections import deque
from aiohttp import web
import base64

# 音频传输debug
buffer = bytearray()
SAMPLE_RATE = 44100  # 可根据 iOS 侧实际配置调整
CHANNELS = 1
BYTES_PER_SAMPLE = 2  # 16-bit PCM
# 
live_api_enabled = True

MAX_CHUNK_SIZE = 1024
TARGET_IDENTITY = "visionpro_audioRecv"

# FORMAT = pyaudio.paInt16
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
# MODEL = "models/gemini-2.0-flash-live-001" # 纯语音+文本模型就可以换成 models/gemini-2.5-flash-preview-native-audio-dialog
# MODEL = "models/gemini-2.5-flash-preview-native-audio-dialog"
MODEL = "models/gemini-2.5-flash-native-audio-preview-09-2025" #CHI改稿更新模型
if not os.environ.get("GEMINI_API_KEY"):
    raise RuntimeError("请先设置环境变量 GEMINI_API_KEY（例如 export GEMINI_API_KEY=...）")


if sys.version_info < (3, 11, 0):
    import taskgroup, exceptiongroup
    asyncio.TaskGroup = taskgroup.TaskGroup
    asyncio.ExceptionGroup = exceptiongroup.ExceptionGroup


client = genai.Client(
    http_options={"api_version": "v1beta"},
    api_key=os.environ.get("GEMINI_API_KEY"),
)

CONFIG = {
    "response_modalities": ["AUDIO"],
    "output_audio_transcription": {},
    "media_resolution":"MEDIA_RESOLUTION_MEDIUM",
    "speech_config":{
        # "language_code": "cmn-CN",
        "voice_config": {
            "prebuilt_voice_config": {
                "voice_name": "Zephyr"
            }
        }
    },
    "context_window_compression":types.ContextWindowCompressionConfig(
        trigger_tokens=25600,
        sliding_window=types.SlidingWindow(target_tokens=12800),
    )
}
            
class AudioLoop:
    def __init__(self):
        self.audio_in_queue = None
        self.out_queue = None

        self.session = None

        self.send_text_task = None
        self.receive_audio_task = None
        self.play_audio_task = None
        self.ws_clients = {}
        self.audio_buffer = deque(maxlen=50)  # 存放最近 50 个语音帧
        self.last_frame_base64 = None
        self.dialogue_history = []
        self.last_response_time = None
        self.current_response_text = ""
        self.frame_index = 0 # gemini的帧
        self.frame_skip_interval = 5
        self.frame_counter = 0 # vision pro的帧（gemini的5倍）
        
    def add_ws_client(self, identity, websocket):
        self.ws_clients[identity] = websocket
        print(f"✅ 当前客户端数量: {len(self.ws_clients)}")
        # 如果是语音接收者，推送当前缓冲区语音
        if identity == TARGET_IDENTITY:
            print(f"📻 {identity} 重新连接，推送缓存语音 {len(self.audio_buffer)} 段")
            for chunk in list(self.audio_buffer):
                asyncio.create_task(
                    self._safe_send_audio_chunk(websocket, chunk)
                )

    async def _safe_send_audio_chunk(self, ws, bytestream):
        try:
            for i in range(0, len(bytestream), MAX_CHUNK_SIZE):
                chunk = bytestream[i:i+MAX_CHUNK_SIZE]
                await asyncio.wait_for(ws.send(b"AUD" + chunk), timeout=0.5)
        except Exception as e:
            print(f"❌ 缓冲语音发送失败: {e}")

    async def send_text(self):
        while True:
            text = await aioconsole.ainput("message > ")
            if text.lower() == "q":
                break
            await self.session.send_realtime_input(text=text)

    async def read_words(self, text):
        if not self.session:
            print("❌ No active session to send text")
            return
        try:
            await self.session.send_realtime_input(text=text)
        except Exception as e:
            print(f"❌ Failed to send text: {e}")

    def _get_frame(self):
        frame_dir = "./frames"

        # 匹配所有 stream_*.jpg 文件
        image_files = glob.glob(os.path.join(frame_dir, "stream_*.jpg"))

        if not image_files:
            return None

        # 提取最大编号的文件
        def extract_number(filename):
            basename = os.path.basename(filename)
            number_part = basename.replace("stream_", "").replace(".jpg", "")
            return int(number_part) if number_part.isdigit() else -1

        latest_file = max(image_files, key=extract_number)
        
        # 读取图片
        frame = cv2.imread(latest_file)
        if frame is None:
            return None

        # BGR -> RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(frame_rgb)
        img.thumbnail([1024, 1024])

        image_io = io.BytesIO()
        img.save(image_io, format="jpeg")
        image_io.seek(0)

        mime_type = "image/jpeg"
        image_bytes = image_io.read()
        if hasattr(audioLoop, "last_frame_base64"):
            audioLoop.last_frame_base64 = base64.b64encode(image_bytes).decode()
            # print("🏁 更新最新画面")
        return {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode()}

    async def get_frames(self):
        while True:
            frame_data = await asyncio.to_thread(self._get_frame)
            # 获取不到图像
            if frame_data is None:
                # print("🗑 读取图像为空")
                await asyncio.sleep(0.2)
                continue

            self.frame_counter += 1
            if self.frame_counter % self.frame_skip_interval == 0:
                await self.out_queue.put(frame_data)
                # print("🏁 gemini获取画面")

            await asyncio.sleep(0.2)
            

    async def send_realtime(self):
        while True:
            msg = await self.out_queue.get()
            await self.session.send(input=msg)

    async def receive_audio(self):
        "Background task to reads from the websocket and write pcm chunks to the output queue"
        while True:
            turn = self.session.receive()
            async for response in turn:
                # 把音频数据暂时放入 audio_in_queue
                if data := response.data:
                    # print(response.data[:10])
                    self.audio_buffer.append(data)  # 存入缓冲池
                    self.audio_in_queue.put_nowait(data)
                if response.server_content is not None:
                    if response.server_content.output_transcription is not None:
                        # print("Transcript:")
                        text = response.server_content.output_transcription.text
                        print(text, end="", flush=True)
                        now = datetime.now()
                        self.current_response_text += text
                        self.last_response_time = now
                # if text := response.text:
                #     print(response.text[:10])
                #     print(text, end="") 
                continue

            # If you interrupt the model, it sends a turn_complete.
            # For interruptions to work, we need to stop playback.
            # So empty out the audio queue because it may have loaded
            # much more audio than has played yet.
            while not self.audio_in_queue.empty():
                self.audio_in_queue.get_nowait()

    async def play_audio(self):
        while True:
                bytestream = await self.audio_in_queue.get()
                ws = self.ws_clients.get(TARGET_IDENTITY)
                if not ws:
                    continue
                try:
                    for i in range(0, len(bytestream), MAX_CHUNK_SIZE):
                        chunk = bytestream[i:i+MAX_CHUNK_SIZE]
                        await asyncio.wait_for(ws.send(b"AUD" + chunk), timeout=0.5)
                except asyncio.TimeoutError:
                    print(f"⏱️ 音频发送超时，跳过")
                except Exception as e:
                    print(f"❌ WebSocket {TARGET_IDENTITY} 发送失败: {e}")
                    del self.ws_clients[TARGET_IDENTITY]

    async def run(self):
        try:
            async with (
                client.aio.live.connect(model=MODEL, config=CONFIG) as session,
                asyncio.TaskGroup() as tg,
            ):
                self.session = session

                self.audio_in_queue = asyncio.Queue()
                self.out_queue = asyncio.Queue(maxsize=5)

                send_text_task = tg.create_task(self.send_text())
                tg.create_task(self.send_realtime())
                tg.create_task(self.get_frames())

                tg.create_task(self.receive_audio())
                tg.create_task(self.play_audio())  # 启用播放（实际是广播）
                tg.create_task(self._dialogue_timeout_checker())

                await send_text_task
                raise asyncio.CancelledError("User requested exit")

        except asyncio.CancelledError:
            pass
        except ExceptionGroup as EG:
            traceback.print_exception(EG)

    async def _dialogue_timeout_checker(self):
        while True:
            await asyncio.sleep(1)
            if self.current_response_text and self.last_response_time:
                now = datetime.now()
                if (now - self.last_response_time).total_seconds() > 5:
                    self.dialogue_history.append({
                        "time_stamp": (datetime.now() - timedelta(seconds=5)).isoformat(),
                        "response": self.current_response_text
                    })
                    self.current_response_text = ""
                    self.last_response_time = None


async def handler(websocket):
    websocket.pong_handler = lambda data: print(f"收到 pong: {data}")
    path = websocket.request.path
    identity = path.strip("/").split("/")[-1] or "default"
    print(f"🔌 Connected: {identity}")
    audioLoop.add_ws_client(identity, websocket)
    router = WebSocketRouter(websocket, identity)
    try:
        await router.route()
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"⚠️ WebSocket {identity} closed unexpectedly: {e}")
    except Exception as e:
        print(f"❌ WebSocket {identity} handler error: {e}")
    finally:
        print(f"🔌 Disconnected: {identity}")
        if identity in audioLoop.ws_clients and audioLoop.ws_clients[identity] == websocket:
            del audioLoop.ws_clients[identity]

class WebSocketRouter:
    def __init__(self, websocket, identity):
        self.websocket = websocket
        self.identity = identity
        self.audio_receiver = WebSocketAudioReceiver(identity)
        self.image_receiver = WebSocketImageReceiver(identity)

    async def route(self):
        print(f"🚦 Routing WebSocket messages for {self.identity}...")
        async for message in self.websocket:
            # print(message[0:14])
            if not isinstance(message, bytes):
                continue
            if message.startswith(b"IMG"):
                await self.image_receiver.handle(message)
            elif message.startswith(b"AUD"):
                global buffer
                buffer += message.removeprefix(b"AUD")
                await self.audio_receiver.handle(message)
            else:
                print("⚠️ Unknown message prefix, ignored.")
                            
# websocket读取vision pro的图像
class WebSocketImageReceiver:
    def __init__(self, identity="default"):
        self.identity = identity
        existing = glob.glob("frames/*.jpg")
        self.frame_index = 0
        os.makedirs("frames", exist_ok=True)

    async def handle(self, message: bytes):
        image_data = message.removeprefix(b"IMG")
        self.save_image(image_data)

    def save_image(self, data: bytes):
        if len(data) < 10 * 1024:  # 小于 10KB
            print("⚠️ Skipping empty or invalid image")
            return
        # filename = f"frames/{self.identity}_{self.frame_index:05d}.jpg"
        # with open(filename, "wb") as f:
        #     f.write(data)
        # print(f"✅ Saved image: {filename}")
        # 删除旧图像，只保留当前帧
        for f in glob.glob("frames/*.jpg"):
            os.remove(f)
        filename = f"frames/{self.identity}_00000.jpg"
        with open(filename, "wb") as f:
            f.write(data)
        self.frame_index += 1
        audioLoop.frame_index = self.frame_index

# websocket读取vision pro的语音                     
class WebSocketAudioReceiver:
    def __init__(self, identity="default"):
        self.identity = identity
    # vision pro音频格式转换
    def resample_audio(self, raw_bytes: bytes, original_rate=48000, target_rate=SEND_SAMPLE_RATE):
        if not raw_bytes:
            return None

        # 将 bytes 转成 numpy int16 数组
        audio_np = np.frombuffer(raw_bytes, dtype=np.int16)

        # 重采样
        number_of_samples = round(len(audio_np) * float(target_rate) / original_rate)
        resampled = scipy.signal.resample(audio_np, number_of_samples)

        # 转成 int16 再转回 bytes
        resampled_int16 = np.asarray(resampled, dtype=np.int16)
        return resampled_int16.tobytes()

    async def handle(self, message: bytes):
        audio_data = message.removeprefix(b"AUD")
        # print(f"📥 Received audio: {len(audio_data)} bytes")
        pcm_16k = self.resample_audio(audio_data)
        if not pcm_16k:
            return

        # 音频debug要注释回来
        if live_api_enabled:
            await audioLoop.out_queue.put({
                "data": pcm_16k,
                "mime_type": "audio/pcm;rate=16000"
            })
            # await audioLoop.out_queue.put({"data": pcm_16k, "mime_type": "audio/pcm"})

        # print(audioLoop.out_queue)

# 保存接收到的音频文件
async def wav_saver():
    global buffer
    while True:
        await asyncio.sleep(5)
        if len(buffer) == 0:
            continue
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"audio_{timestamp}.wav"
        
        # ✅ 拷贝数据，避免与 np.frombuffer 共用内存
        buffer_copy = bytes(buffer)  # 或 buffer[:]
        
        pcm_array = np.frombuffer(buffer_copy, dtype=np.int16)
        sf.write(filename, pcm_array, samplerate=SAMPLE_RATE)
        print(f"Saved: {filename}")
        
        buffer.clear()

async def get_current_frame(request):
    if not hasattr(audioLoop, "last_frame_base64") or not audioLoop.last_frame_base64:
        return web.json_response({"count": 0, "img_base64": ""})
    return web.json_response({
        "count": audioLoop.frame_counter,  # 若需要帧编号可拓展 frame_index
        "img_base64": audioLoop.last_frame_base64
    })

async def get_dialogue_context(request):
    return web.json_response(audioLoop.dialogue_history)


# New handler for /readWords
async def read_words_handler(request):
    try:
        data = await request.json()
        text = data.get("text", "")
        if not text:
            return web.json_response({"error": "Missing 'text' parameter"}, status=400)
        await audioLoop.read_words(text)
        return web.json_response({"status": "ok", "text": text})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)

async def main():
    # 删除 ./frames 目录下的所有文件
    frames_dir = os.path.join(os.path.dirname(__file__), 'frames')
    if os.path.exists(frames_dir):
        files = glob.glob(os.path.join(frames_dir, '*'))
        for f in files:
            if os.path.isfile(f):
                os.remove(f)
    global audioLoop
    audioLoop = AudioLoop()

    # 启动 aiohttp REST API
    app = web.Application()
    app.add_routes([
        web.get("/getCurrentFrame", get_current_frame),
        web.get("/getDialogueContext", get_dialogue_context),
        web.post("/readWords", read_words_handler),
    ])
    runner = web.AppRunner(app)
    await runner.setup()
    rest_site = web.TCPSite(runner, "0.0.0.0", 29003)
    print("✅ REST_API server running on ws://0.0.0.0:29003")
    # 启动 websocket server
    start_server = await websockets.serve(handler, "0.0.0.0", 8080, ping_interval=20, ping_timeout=10)    # 每20秒发送 ping, 10秒内未收到 pong 则断开
    print("✅ WebSocket server running on ws://0.0.0.0:8080")

    if live_api_enabled:
        await asyncio.gather(
            rest_site.start(),
            audioLoop.run(),
            start_server.wait_closed()
        )
    else:
        await rest_site.start()
        await start_server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())