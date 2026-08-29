import threading
import time
import requests
import cv2
import numpy as np
import json
import os
from openai import OpenAI
# from memoryModule.item_structure import find_or_create_obj, BoundingBox
from PIL import Image
import base64, io
import websocket
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'memoryModule'))
from item_structure import find_or_create_obj, BoundingBox, load_memory_from_json,get_summarize_prompt, vlm_chat_mock, encode_image_to_base64, AIResponse, save_memory_to_json
from typing import Literal

TriggerType = Literal[
    "眼动焦点注视单一物体超过六秒钟",
    "手部坐标与物体坐标重叠",
    "语音唤醒",
    "按钮按下",
    "其他"
]

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("请先设置环境变量 OPENAI_API_KEY（例如 export OPENAI_API_KEY=...）")

JSON_MEMORY_FILE = os.path.join(PROJECT_ROOT, "object_nodes.json")
client = OpenAI()

def image_from_base64(base64_str):
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return img


class StreamTrigger:
    def __init__(self, stream_source, listener_func, trigger_action, check_interval=0.1):
        """
        :param stream_source: 视频流（含音频）的数据源，可以是摄像头、文件或网络流
        :param listener_func: 监听函数，接收一帧数据，返回True/False
        :param trigger_action: 触发时执行的函数
        :param check_interval: 检查间隔（秒）
        """
        self.listener_func = listener_func
        self.trigger_action = trigger_action
        self.check_interval = check_interval
        self.running = False
        self.latest_payload = None
        self._feed_thread = threading.Thread(target=self._feed_loop, args=(stream_source,), daemon=True)

    def start(self):
        self.running = True
        self._feed_thread.start()
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.running = False

    def _feed_loop(self, stream_source):
        for ret, payload in stream_source:
            if not self.running:
                break
            if ret:
                self.latest_payload = payload

    def _run(self):
        while self.running:
            payload = self.latest_payload
            # print(payload)
            if payload is not None:
                trigger = self.listener_func(payload)
                if trigger != False:
                    payload["trigger_type"] = trigger
                    self.trigger_action(payload)
            time.sleep(self.check_interval)

# def mjpeg_stream_reader(url):
#     # 生成器：不断yield (ret, frame)
#     stream = requests.get(url, stream=True)
#     # print(stream)
#     bytes_data = b''
#     for chunk in stream.iter_content(chunk_size=1024):
#         bytes_data += chunk
#         a = bytes_data.find(b'\xff\xd8')
#         b = bytes_data.find(b'\xff\xd9')
#         if a != -1 and b != -1:
#             jpg = bytes_data[a:b+2]
#             bytes_data = bytes_data[b+2:]
#             frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
#             yield True, frame
def detect_feed_reader(url):
    # 生成器：不断yield payload（dict，含frame和detection）
    with requests.get(url, stream=True) as resp:
        for line in resp.iter_lines():
            if line and line.startswith(b"data: "):
                data = line[6:]
                try:
                    payload = json.loads(data)
                    if isinstance(payload, str):
                        payload = json.loads(payload)
                    # print(payload["detection"])
                    yield True, payload
                except Exception as e:
                    print("解析detect_feed数据出错：", e)
# 示例用法
def chat_with_mllm(prompt,frame_b64 = None):
    if frame_b64 is not None:
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}}
        ]
    else:
        # 如果没有frame_b64，则只发送文本内容
        content = [{"type": "text", "text": prompt}]
    # print(content)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": content
            }
        ],
        max_tokens=2048
    )
    # print(response.choices[0].message.content)
    # print(f"与LLM对话，frame_b64长度: {len(frame_b64) if frame_b64 else 0}, prompt: {prompt}")
    return response.choices[0].message.content
def chat_with_mllm_messages(messages):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=2048
    )
    # print(response.choices[0].message.content)
    return response.choices[0].message.content
# def rag_memory(frame_b64,bbox,mllm_ret,database_rag):
#     if frame_b64:
#         frame_bytes = base64.b64decode(frame_b64)
#         frame_img = Image.open(io.BytesIO(frame_bytes)).convert("RGB")
#     else:
#         frame_img = None
#     if bbox and frame_img:
#         bbox_obj = BoundingBox(xmin=bbox[0], ymin=bbox[1], xmax=bbox[2], ymax=bbox[3])
#         obj_node = find_or_create_obj(frame_img, bbox_obj, mllm_ret, database_rag)
#         print(obj_node)

def get_current_frame(api_url="http://localhost:29003/getCurrentFrame"):
    try:
        resp = requests.get(api_url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            img_base64 = data.get("img_base64")
            count = data.get("count")
            # print(count,img_base64)
            # print("GETTING COUNT AND BASE64")
            return img_base64, count
    except Exception as e:
        print(f"获取视点图失败: {e}")
    return None, None


def get_dialogue_context(api_url="http://localhost:29003/getDialogueContext",cache = 3):
    try:
        resp = requests.get(api_url, timeout=5)
        if resp.status_code == 200:
            # print(resp.json())
            if len(resp.json())<4:
                ret = resp.json()
            else:
                ret = resp.json()[:cache]
            return ret
    except Exception as e:
        print(f"获取对话上下文失败: {e}")
    return []

# def current_frame_stream(api_url="http://localhost:29003/getCurrentFrame", interval=0.1):
#     """生成器：不断yield (True, {'frame': img_base64, 'count': count})"""
#     while True:
#         img_base64, count = get_current_frame(api_url)
#         if img_base64:
#             yield True, {'frame': img_base64, 'count': count}
#         else:
#             yield False, {}
#         time.sleep(interval)


def unified_frame_stream(api_url="http://localhost:29003", yolo_url="http://127.0.0.1:5000/yolo_process", interval=0.1):
    """生成器：每次yield (True, {'frame': base64, 'count': count, 'detection': ...})"""
    while True:
        img_base64, count = get_current_frame(api_url+"/getCurrentFrame")
        context = get_dialogue_context(api_url+"/getDialogueContext")
        if img_base64:
            try:
                resp = requests.post(yolo_url, json={"frame": img_base64, "count": count}, timeout=5)
                if resp.status_code == 200:
                    payload = resp.json()
                    payload["context"] = context
                    yield True, payload
                else:
                    yield False, {}
            except Exception as e:
                print("YOLO处理请求失败:", e)
                yield False, {}
        else:
            yield False, {}
        time.sleep(interval)
# def get_current_frame(ws_url="ws://localhost:8080"):
#     """
#     通过WebSocket获取当前帧（假设服务端主动推送或你需要发送请求后获取）
#     """
#     try:
#         ws = websocket.create_connection(ws_url, timeout=5)
#         # 如果需要发送请求，可取消注释下一行
#         ws.send(json.dumps({"action": "getCurrentFrame"}))
#         result = ws.recv()
#         ws.close()
#         # result 应为json字符串
#         data = json.loads(result)
#         img_base64 = data.get("img_base64")
#         count = data.get("count")
#         return img_base64, count
#     except Exception as e:
#         print(f"WebSocket获取视点图失败: {e}")
#     return None, None
def point_in_box(pt, box, margin=0):
    """判断点是否在框内；box = [x1,y1,x2,y2]，允许加 margin 作为抖动冗余"""
    if pt is None or box is None: 
        return False
    x, y = pt
    x1, y1, x2, y2 = box
    left, right = (min(x1, x2) - margin, max(x1, x2) + margin)
    top, bottom = (min(y1, y2) - margin, max(y1, y2) + margin)
    return (left <= x <= right) and (top <= y <= bottom)

def make_obj_key(det):
    """给物体做稳定 key：优先 track_id；否则用量化后的 bbox 字符串"""
    tid = det.get("name", None)
    if tid is not None:
        return f"id:{tid}"
    b = det.get("box")
    if not b: 
        return None
    # 量化到 8 像素网格，抗抖动
    q = [int(round(v/8.0)*8) for v in b]
    return f"box:{q[0]}_{q[1]}_{q[2]}_{q[3]}"

def bbox_iou(boxA, boxB):
    # box: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    areaA = max(0, (boxA[2] - boxA[0])) * max(0, (boxA[3] - boxA[1]))
    areaB = max(0, (boxB[2] - boxB[0])) * max(0, (boxB[3] - boxB[1]))
    if areaA == 0 or areaB == 0:
        return 0
    return interArea / min(areaA, areaB)
def get_feedback_and_new_node(situation, node):
    available_feedback_strategies = {
        "Object Recognition":{
            "specific_categories": ["<Existence>", "<Attribute>", "Affordance"],
            "modality_combination": ["text_label","short_voice"]
            },
            "Error Checking":{
            "specific_categories": ["<sequence error>", "<execution error>"],
            "modality_combination": ["visual_overlay","detailed_voice"]
            },
            "Knowledge Recall":{
            "specific_categories": ["<factual review>", "<rationale>"],
            "modality_combination": ["text_label","detailed_voice"]
            },
            "action plannning":{
            "specific_categories": ["<procedural guidance>", "<object selection>", "<timing alert>"],
            "modality_combination": ["visual_overlay","short_voice"]
            }
    }

    fn_prompt = f'''
    你是一个协作式AI助手的中心认知核心。你的首要目标是成为用户深思熟虑的战略伙伴。你将收到三方面信息：1）关于用户当前状况的实时分析，2）相关的历史记忆， 3）反馈行动策略。你的任务是综合这些信息，以制定一个完整的计划，该计划包括如何响应用户，以及从本次交互中学到什么。你的最终输出必须是一个单一的、结构化的JSON对象。

    你将收到以下JSON格式的信息：
    1. <current_situation>:来自前置感知模块的JSON对象，描述了用户的当前行为、目标物体和推断意图。
    2. <retrieved_memories>: 从我们的共享记忆中检索出的、最相关的“对象卡片”列表。这代表了我们的共享历史。如果列表为空，说明这是一个新情境。
    3. <available_feedback_strategies>: 你可以从中选择的、可用的反馈策略列表[...]。

    首先，结合retrieved_memories来分析current_situation。为你的内部思考过程简要回答以下问题：
    1. 我们的共享历史与用户现在的行为有何关联？
    2. 检索的历史记忆中的AI_response、relationship是否需要更新？
    3. 基于当前的用户需求，AI最需要什么样的辅助？

    基于以上的综合分析，决定一个对用户最有用且干扰最小的行动。你的反馈应该解决与用户意图对应的潜在需求。并且输出一个 <feedback_plan>。格式必须遵守我给你的json格式。
    你必须从available_feedback_strategies列表中选择一个策略类型<category>，以及具体的一个子策略<specific_categories>，严格按照反馈模态组合<modality_combination>的要求生成对应的<text_label>,或<detailed_voice>,或<short_voice>,或<visual_overlay>的对象的ID。
    现在<available_feedback_strategies> = {available_feedback_strategies}
    你输出的“content_to_generate”的内容必须严格遵守对应策略中<modality_combination>的要求。如果反馈模态组合中包含<visual overlay>，则不要提供这个字段。<detailed_voice>和<short_voice>不能同时出现，只能提供一个
    尽量在后期少选择<Object Recognition>相关的策略；在咖啡机操作等程序性任务中，提供更多的<action plannning>,<Knowledge Recall>；在书籍分类等分类型任务中，提供更多的<action plannning>和<Error Checking>,<Knowledge Recall>；在电路板检查等诊断型任务中，提供<Error Checking>;
    总之，请你尽量提供不一样的策略。


    基于这次新的交互，决定我们的共享历史记忆是否需要更新。你的选项是UPDATE（更新），更新可以是空的。


    你的最终输出必须是一个单一的JSON对象，包含两个主体：<feedback_plan>和<memory_update_plan>。
    以下是格式说明以及对应的一个案例。
    {{
    "feedback_plan": {{
        "category": "Knowledge Recall", // 从available_feedback_strategies中选择一个策略类型
        "specific_categories": "factual review", // 从该策略类型的specific_categories中选择一个具体子策略
        "reason": "用户长时间注视这个咖啡机的按钮，结合之前他想要制作一杯美式咖啡的意图，他此刻很有可能遗忘了这个按钮的功能", // 选择该反馈策略的原因，要求详细具体
        "content_to_generate": {{ // 严格按照反馈模态组合<modality_combination>的要求生成对应的<text_label>,或<detailed_voice>,或<short_voice>,或<visual_overlay>, 其中<text_label>是简短的标签，<detailed_voice>是较长的语音描述，<short_voice>是简短的语音提示，<visual_overlay>是True
            "text_label": "意式浓缩按钮", 
            "detailed_voice": "如果你需要一杯意式浓缩咖啡，你应该按下这个按钮" 
        }}
    }},
    "memory_update_plan": {{
        "activity_description":"当前用户的交互活动描述，要求详细具体",
        "user_intent":"用户的意图描述，要求详细具体",
        "new_AI_response":{{ // 根据已有的AI response更新一条新的AI response
            "triggering_intent": "用户询问按钮功能", // 当时是什么意图触发了这个响应
            "response_generated": {{ // AI当时具体做了什么
                "category": "existence",
                "modality": "voice + text_label",
                "content": "这是电源开关"
                }},
            "outcome": "success", // 这次响应的结果是什么
            "user_feedback_details": "用户听完后直接按下了按钮" // 具体的反馈细节，来自于situation的用户行为活动和意图描述
            }}
        }}
    }}

    现在开始你的任务：
    <current_situation> = {situation}

    <retrieved_memories> = {node if node else "[]"}

    你的回复必须和上面的格式严格一致，不能有任何多余的内容或解释。"content_to_generate"中给我中文的内容
    '''
    messages = [
        {"role":"user", "content": fn_prompt},

    ]
    ret = chat_with_mllm_messages(messages)
    return ret

def extract_and_parse_json(text_with_json: str):
    try:
        # Step 1: Find the start of the JSON object
        start_index = text_with_json.find('{')
        # Step 2: Find the end of the JSON object (search from the right)
        end_index = text_with_json.rfind('}')

        if start_index != -1 and end_index != -1 and end_index > start_index:
            # Step 3: Extract the potential JSON string
            json_string = text_with_json[start_index : end_index + 1]
            
            # Step 4: Parse the extracted string
            data = json.loads(json_string)
            # Step 5: Safely extract and return the values
            print(data)
            return data
        else:
            print("Error: Could not find a valid JSON object block (missing '{' or '}').")
            return {}
    except json.JSONDecodeError:
        print(f"Error: The extracted text is not a valid JSON format. Extracted text: '{json_string}'")
        return {}
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return {}

def _deep_merge(dst: dict, src: dict):
    # 轻量深合并：dict 递归，其它类型直接覆盖
    if not src:
        return
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v

def update_feedback_plan(delta: dict):
    st = __import__("builtins")
    if not delta:
        return
    with st._feedback_lock:
        _deep_merge(st._feedback_state["plan"], delta)
        st._feedback_state["version"] += 1
        st._feedback_state["updated_at"] = time.time()

def get_feedback_plan_snapshot():
    """给其他线程/接口读取当前计划（不修改）"""
    import copy
    st = __import__("builtins")
    with st._feedback_lock:
        return {
            "plan": copy.deepcopy(st._feedback_state["plan"]),
            "version": st._feedback_state["version"],
            "updated_at": st._feedback_state["updated_at"]
        }

from flask import Flask, jsonify, request, make_response, send_from_directory

try:
    app  # 如果其他文件里已经创建了 app，这里就不重复创建
except NameError:
    app = Flask(__name__)


@app.route("/feedback", methods=["GET"])
def feedback_snapshot():
    snap = get_feedback_plan_snapshot()
    payload = {
        "version": snap["version"],
        "updated_at": snap["updated_at"],
        "plan": snap["plan"]
    }
    body = json.dumps(payload, ensure_ascii=False)  # 关键：关闭 ASCII 转义
    # body = {"version": 3, "updated_at": 1754998280.725591, "plan": {"category": "Object Recognition", "specific_categories": "Existence", "reason": "用户对设备有直接的物理互动，显示其希望了解设备的存在及基本功能", "content_to_generate": {"text_label": "设备顶部", "short_voice": "这是一个智能音箱"}, "node_id": "771e1d60-92c7-4a8f-87c9-7727dcf7752e", "crop_image_url": "http://localhost:5001/files/771e1d60-92c7-4a8f-87c9-7727dcf7752e.jpg"}}
    resp = make_response(body, 200)
    # resp = jsonify(payload)
    return resp

@app.route("/bbox", methods=["GET"])
def get_bbox():
    st = __import__("builtins")
    payload = {
        "bbox": st._bbox_state["bbox"]
    }
    body = json.dumps(payload, ensure_ascii=False)  # 关键：关闭 ASCII 转义
    # body = {"bbox": [605.253662109375, 268.35003662109375, 1023.1611328125, 575.1961059570312]}
    resp = make_response(body, 200)
    # resp = jsonify(payload)
    return resp


CROP_DIR = os.environ.get("CROP_DIR", os.path.join(PROJECT_ROOT, "cropped_images"))
FILES_BASE_URL = os.environ.get("FILES_BASE_URL", "http://localhost:5001")

os.makedirs(CROP_DIR, exist_ok=True)

@app.route("/files/<path:filename>", methods=["GET"])
def serve_cropped_file(filename):
    # 仅暴露 CROP_DIR 下的文件
    return send_from_directory(CROP_DIR, filename, as_attachment=False)


def run_http():
    app.run(host="0.0.0.0", port=5001, threaded=True, use_reloader=False)
if __name__ == "__main__":

    # 初始化跨调用状态
    if not hasattr(__import__("builtins"), "_fixation_state"):
        __import__("builtins")._fixation_state = {
            "current_key": None,     # 当前注视物体的 key
            "start_t": None,         # 开始注视该物体的时间
            "fired_for_key": None,   # 对该 key 是否已触发过
            "last_seen_t": None,     # 上次收到帧的时间
            "overlap_key": None,            # 当前重叠触发的 key（person+obj）
            "overlap_fired_for_key": None,  # 对该重叠 key 是否已触发
            "cooldown_until": None,   # 冷却截止的时间戳 (monotonic)
        }
    if not hasattr(__import__("builtins"), "_feedback_state"):
        __import__("builtins")._feedback_state = {
            "plan": {},          # 当前最新的反馈计划（会被增量合并）
            "version": 0,        # 自增版本，方便其他线程判断是否有更新
            "updated_at": None,  # 最后更新时间 time.time()
            
        }
        __import__("builtins")._feedback_lock = threading.Lock()
    
    if not hasattr(__import__("builtins"), "_bbox_state"):
        __import__("builtins")._bbox_state = {
            "bbox": None,          # 记录当前触发的 bbox
        }
    cool_down_time = 10  # 重叠触发冷却时间（秒）

    def example_listener(payload):
        # get_current_frame()
        # get_dialogue_context()
        state = __import__("builtins")._fixation_state
        now = time.monotonic()   # 没有时间戳就用本地单调时钟

        frame_b64 = payload.get('frame')
        detection = payload.get('detection')
        count = payload.get('count')
        view_point = payload.get('view_point', None)
        if frame_b64:
            frame_bytes = base64.b64decode(frame_b64)
            frame_np = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
            # print('收到frame id: ',count,'，shape:', frame_np.shape if frame_np is not None else None)
        else:
            frame_np = None
        if isinstance(detection, list):
            person_bboxes = [d.get('box') for d in detection if d.get('name') == 'person']
            nonperson_bboxes = [d.get('box') for d in detection if d.get('name') != 'person']

            overlap_hit_this_frame = False

            for pbox in person_bboxes:
                for nbox in nonperson_bboxes:
                    if pbox and nbox:
                        iou = bbox_iou(pbox, nbox)
                        if iou > 0.85:
                            overlap_hit_this_frame = True
                            # 全局bbox改为这个物体的bbox
                            
                            key = ("overlap", tuple(map(int, pbox)), tuple(map(int, nbox)))
                            if key != state.get("overlap_key"):
                                state["overlap_key"] = key
                                state["overlap_fired_for_key"] = False

                            if state.get("overlap_fired_for_key") is False:
                                # 冷却判断：10 秒内不触发
                                if (state.get("cooldown_until") is None) or (now >= state["cooldown_until"]):
                                    st = __import__("builtins")._bbox_state
                                    st["bbox"] = nbox
                                    state["overlap_fired_for_key"] = True
                                    state["cooldown_until"] = now + cool_down_time  # 触发后进入10秒冷却
                                    example_listener.bbox["person"] = pbox
                                    example_listener.bbox["obj"] = nbox
                                    print("手部坐标与物体坐标重叠，触发一次")
                                    return "手部坐标与物体坐标重叠"
                        
                            # example_listener.bbox["person"]=pbox
                            # example_listener.bbox["obj"]=nbox
                            # print("手部坐标与物体坐标重叠，触发一次")
                            # return "手部坐标与物体坐标重叠"
            if not overlap_hit_this_frame:
                state["overlap_key"] = None     
                state["overlap_fired_for_key"] = None
        if isinstance(detection, list):
            person_bboxes = [d.get('box') for d in detection if d.get('name') == 'person']
            nonperson = [d for d in detection if d.get('name') != 'person']
            # print(nonperson)
            # print(view_point)
            # 1) 找出当前 view_point 所在的物体（可按需要选择策略：第一个包含点的、面积最小的、score 最大的等）
            focus_det = None
            for det in nonperson:
                if point_in_box(view_point, det.get('box'), margin=4):  # margin 抗抖

                   

                    focus_det = det
                    break

            # 2) 根据是否在物体上，更新状态机
            if focus_det is not None:
                key = make_obj_key(focus_det)

                if key != state["current_key"]:
                    # 切换了注视目标（或从无到有）
                    state["current_key"] = key
                    state["start_t"] = now
                    state["fired_for_key"] = False
                else:
                    # 目标未变，检查累计时间
                    if state["start_t"] is None:
                        state["start_t"] = now  # 兜底
                    dwell = now - state["start_t"]
                    if (dwell >= 6.0) and (state["fired_for_key"] is False):
                        # 触发一次，并标记，直到离开该物体才可再次触发
                        if (state.get("cooldown_until") is None) or (now >= state["cooldown_until"]):
                            # 全局bbox改为这个物体的bbox
                            st = __import__("builtins")._bbox_state
                            st["bbox"] = focus_det.get('box')
                            state["fired_for_key"] = True
                            state["cooldown_until"] = now + cool_down_time  # 触发后进入10秒冷却
                            example_listener.bbox = getattr(example_listener, "bbox", {})
                            example_listener.bbox["obj"] = focus_det.get('box')
                            print("眼动焦点注视单一物体超过六秒钟，触发一次")
                            return "眼动焦点注视单一物体超过六秒钟"
            else:
                # 没在任何物体上，重置关键计时，但保留 last_seen 以防需要宽限
                state["current_key"] = None
                state["start_t"] = None
                state["fired_for_key"] = None

        state["last_seen_t"] = now

        return False
    example_listener.bbox = {}

    def example_action(payload):
        frame_b64 = payload.get('frame', None)
        obj_bbox = example_listener.bbox.get("obj", None)
        per_bbox = example_listener.bbox.get("person", None)
        print("检测到person，bbox:", example_listener.bbox)

        # 后台任务池和信号控制
        if not hasattr(example_action, "active_tasks"):
            example_action.active_tasks = []  # 存储线程对象
            example_action.lock = threading.Lock()

        def task_func(local_payload):
            try:
                # mllm_ret = chat_with_mllm("请帮助我详细描述一下我手中拿着的物体，仅仅描述这个物体要求详细具体，其他背景中的物体不用理会，具体描述这是一个什么东西", local_payload.get('frame', None))
                task_frame = local_payload.get("frame",None)
                task_context = local_payload.get("context","")
                task_bbox = BoundingBox(
                        xmin=obj_bbox[0], 
                        ymin=obj_bbox[1], 
                        xmax=obj_bbox[2], 
                        ymax=obj_bbox[3]
                    )
                task_frame = image_from_base64(task_frame)
                memory_database = load_memory_from_json(JSON_MEMORY_FILE)
                task_trigger_type = local_payload.get("trigger_type", "其他")

                summarize_prompt = get_summarize_prompt(trigger_type= task_trigger_type,transcript_text=task_context)
                ret_json = extract_and_parse_json(vlm_chat_mock(encode_image_to_base64(task_frame),summarize_prompt))

                processed_node, situation = find_or_create_obj(task_frame, task_bbox, task_context, memory_database, ret_json,0.85)
                # Update
                # if situation != None:
                #     processed_node = update_node(processed_node,situation,overall)

                crop_image = task_frame.crop((task_bbox.xmin, task_bbox.ymin, task_bbox.xmax, task_bbox.ymax))
                filename = f"{processed_node.node_id}.jpg"
                crop_path = os.path.join(CROP_DIR, filename)
                crop_image.save(crop_path)
                crop_url = f"{FILES_BASE_URL}/files/{filename}"

                ret_json = extract_and_parse_json(get_feedback_and_new_node(situation,processed_node.get_json()))
                
                if ret_json:
                    feedback_plan = ret_json.get("feedback_plan", {})
                    memory_update_plan = ret_json.get("memory_update_plan", {})
                    # print("反馈计划:", feedback_plan)
                    # print("记忆更新计划:", memory_update_plan)

                    # 处理反馈计划
                    if feedback_plan:
                        # category = feedback_plan.get("category")
                        # specific_categories = feedback_plan.get("specific_categories")
                        # content_to_generate = feedback_plan.get("content_to_generate", {})
                        # # 这里可以根据 category 和 specific_categories 进行不同的处理
                        # if category and specific_categories:
                        #     print(f"执行反馈计划：{category} - {specific_categories}")
                        #     # 根据 content_to_generate 生成对应的反馈内容
                        #     for modality, content in content_to_generate.items():
                        #         if content:
                        #             print(f"生成 {modality} 内容: {content}")
                        feedback_plan["node_id"] = getattr(processed_node, "node_id", None)
                        # feedback_plan["crop_image_path"] = crop_path
                        feedback_plan["crop_image_url"] = crop_url 
                        update_feedback_plan(feedback_plan)
                    print(get_feedback_plan_snapshot())
                    # 处理记忆更新计划
                    # if memory_update_plan:
                    #     activity_description = memory_update_plan.get("activity_description")
                    #     user_intent = memory_update_plan.get("user_intent")
                    #     new_AI_response = memory_update_plan.get("new_AI_response", {})
                    #     if activity_description and user_intent:
                    #         print(f"更新记忆：活动描述 - {activity_description}, 用户意图 - {user_intent}")
                    #         # 更新 AI 响应
                    #         if new_AI_response:
                    #             print(f"新 AI 响应: {new_AI_response}")

                # # Save
                if processed_node is not None:
                    processed_node.activity_description = memory_update_plan.get("activity_description", "")
                    processed_node.user_intent = memory_update_plan.get("user_intent", "")
                    new_AI_response = memory_update_plan.get("new_AI_response",{}) 
                    if new_AI_response != {}:
                        # 如果有新的 AI 响应，则添加到响应列表中
                        new_ai_res = AIResponse(
                                triggering_intent = new_AI_response.get("triggering_intent", ""),
                                response_generated = new_AI_response.get("response_generated", {}),
                                outcome = new_AI_response.get("outcome", ""),
                                user_feedback_details = new_AI_response.get("user_feedback_details", "")
                            )
                        if not hasattr(processed_node, "AI_response"):
                            processed_node.AI_response = []
                        else:
                            
                            processed_node.AI_response.append(new_ai_res)

                    memory_database[processed_node.node_id] = processed_node.model_dump()
                    save_memory_to_json(memory_database, JSON_MEMORY_FILE)


                # 图像保存测试【请注释】
                if frame_b64 is not None:
                    frame_bytes = base64.b64decode(frame_b64)
                    frame_np = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
                    for label,bbox in example_listener.bbox.items():
                        if bbox and frame_np is not None:
                            x1, y1, x2, y2 = map(int, bbox)
                            cv2.rectangle(frame_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    filename = os.path.join(PROJECT_ROOT, "detected_images", f"detected_person_{int(time.time())}.jpg")
                    cv2.imwrite(filename, frame_np)
                    print(f"已保存图片: {filename}")
                # 这里可以添加更多处理逻辑
                # rag_message = rag_memory(...)
                # ...
            finally:
                # 任务结束后移除自己
                with example_action.lock:
                    example_action.active_tasks = [t for t in example_action.active_tasks if t.is_alive()]

        # 控制最大并发数
        with example_action.lock:
            # 清理已结束的任务
            example_action.active_tasks = [t for t in example_action.active_tasks if t.is_alive()]
            if len(example_action.active_tasks) < 1:
                t = threading.Thread(target=task_func, args=(payload,), daemon=True)
                example_action.active_tasks.append(t)
                t.start()
            else:
                print(f"当前后台任务数已达上限（1），本次触发被忽略。")

    def start_trigger():
        # url = "http://127.0.0.1:5000/detect_feed"
        save_memory_to_json({}, JSON_MEMORY_FILE)
        print("[MEMORY CLEANED]!")
        stream_gen = unified_frame_stream(api_url="http://localhost:29003", interval=0.1)
        trigger = StreamTrigger(stream_gen, example_listener, example_action, check_interval=0.5)
        trigger.start()

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            trigger.stop()
    
    

    
    http_thread = threading.Thread(target=run_http, daemon=True)
    http_thread.start()
    start_trigger()
