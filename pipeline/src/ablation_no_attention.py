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

# TriggerType = Literal[
#     "眼动焦点注视单一物体超过六秒钟",
#     "手部坐标与物体坐标重叠",
#     "语音唤醒",
#     "按钮按下",
#     "其他"
# ]

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("请先设置环境变量 OPENAI_API_KEY（例如 export OPENAI_API_KEY=...）")


memory_database = {}
JSON_MEMORY_FILE = ""
client = OpenAI()
def image_from_base64(base64_str):
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return img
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
            # print(data)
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


def chat_with_mllm_messages(messages):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=2048
    )
    # print(response.choices[0].message.content)
    return response.choices[0].message.content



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
    你输出的“content_to_generate”的内容必须严格遵守对应策略中<modality_combination>的要求。如果反馈模态组合中包含<visual overlay>，则不要提供这个字段。<detailed_voice>和<short_voice>不能同时出现，只能提供一个，<detailed_voice>或<short_voice>必须返回一个。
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

    你的回复必须和上面的格式严格一致，不能有任何多余的内容或解释。
    '''
    messages = [
        {"role":"user", "content": fn_prompt},

    ]
    ret = chat_with_mllm_messages(messages)
    return ret



def encode_jpg_to_base64(image):
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_bytes = buffered.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    return img_base64

def get_bbox_from_json(file_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_files/test/"),image_name = "2025-08-19_03-18-32",json_name = "P1_procedural.json"):
    data = {}
    with open(file_dir+json_name, "r") as f:
        data = json.load(f)
    data = data.get(image_name,{})
    if data == {}:
        return [1,1,2,2]
    # print(data.values())
    data = list(data.values())[0]
    # print(data)
    obj_bbox = data.get("last_known_bbox",{})  # xmin, ymin, xmax, ymax
    if obj_bbox == {}:
        return [1,1,2,2]
    else:
        obj_bbox = [obj_bbox.get("xmin"),obj_bbox.get("ymin"),obj_bbox.get("xmax"),obj_bbox.get("ymax")]
    return obj_bbox

def process_(file_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_files/test/"),image_name = "2025-08-19_03-18-32"):
    # 从path读取一张jpg的image
    image_path = file_dir + image_name+".jpg"

    image = Image.open(image_path).convert("RGB")
    obj_bbox = get_bbox_from_json(file_dir=file_dir,image_name=image_name,json_name="P1_procedural.json")
    task_frame = image
    task_context = "无"
    task_bbox = BoundingBox(
            xmin=obj_bbox[0], 
            ymin=obj_bbox[1], 
            xmax=obj_bbox[2], 
            ymax=obj_bbox[3]
        )


    summarize_prompt = f'''你是一个观察敏锐的第一人称视角AI助手。请分析提供的图像。你的任务是分析快照中用户的行为，并输出一份结构化的摘要。请推断他们最可能的即时意图。你的输出必须是一个单一、简洁的JSON对象。

    <input>你将收到以下输入数据：
    1. <snapshot>: 第一人称的视频帧（快照），可能包含用户的凝视点（关注点）或者手部图像


    请根据这些输入，执行以下步骤，然后将你的最终输出格式化为单个JSON对象：
    1.  推断用户意图: 综合所有信息，对用户的即时目标或问题做一个简洁的推断。



    **最终输出必须严格遵循以下JSON格式：**
    {{
    "label": "用户关注的物体对象标签",
    "user_intent":"用户的意图描述，要求详细具体；当前用户的意图或问题，用户接下来可能希望获取什么样的指导和辅助"，
    }}


    现在请根据我的输入图像完成一次用户意图识别。
    '''
    ret_json = extract_and_parse_json(vlm_chat_mock(encode_jpg_to_base64(task_frame),summarize_prompt))
    user_intent = ret_json.get("user_intent") or "unknown"
    label = ret_json.get("label") or "unknown"



    print(task_bbox,task_frame,)
    processed_node, situation = find_or_create_obj(task_frame, task_bbox, task_context, memory_database, ret_json,0.85)

    ret_json = extract_and_parse_json(get_feedback_and_new_node(situation,processed_node.get_json()))

    if ret_json:
        feedback_plan = ret_json.get("feedback_plan", {})
        memory_update_plan = ret_json.get("memory_update_plan", {})
                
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
    feed_back = ""
    if feedback_plan:
        content_generated = feedback_plan.get("content_to_generate",{})
        feed_back = content_generated.get("detailed_voice","") or content_generated.get("short_voice","")
    return {"user_intent":user_intent,"label":label,"feedback_plan":feed_back}
# print(process_())





from pathlib import Path
import argparse
import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# === 方式一：从你自己的模块导入 func ===
# 确保 my_infer.py 能在 PYTHONPATH 中被找到，且里面定义了 func(image_path)
# from my_infer import func

# === 方式二：如果你想把 func 直接写在这个脚本里，就取消下面示例并改成你的实现 ===
def func(image_path: str):
    """
    示例占位：请替换为你的真实处理逻辑。
    必须返回可 JSON 序列化的对象（比如 dict / list / str / float / int / bool / None）
    """
    my_image_path = Path(image_path)
    file_dir = str(my_image_path.parent) + "/"   # "/.../test/"
    image_name = my_image_path.stem 

    res = process_(file_dir,image_name)
    # 这里随便返回一点信息示意：
    return {"path": image_path, "ok": True, "result": res}


def is_test_dir(p: Path) -> bool:
    """判断是否是 testX 目录（以 'test' 开头即可，也可按需改严格些）"""
    return p.is_dir() and p.name.startswith("test")


def load_existing_results(json_path: Path) -> dict:
    """读已有结果(JSON)，用于断点续跑；失败则返回空 dict。"""
    if json_path.exists():
        try:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            print(f"[WARN] 无法读取已存在的 {json_path}，将重新生成。")
    return {}


def save_results(json_path: Path, results: dict):
    """保存结果为 JSON（UTF-8、保持中文、缩进便于查看）。"""
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def process_one_image(img_path: Path):
    """包装调用 func，返回 (相对文件名, 结果 或 错误信息)。"""
    try:
        res = func(str(img_path))
        return img_path.name, {"success": True, "result": res}
    except Exception as e:
        # 捕获异常，记录 traceback，避免整个流程被中断
        return img_path.name, {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def process_test_dir(test_dir: Path, workers: int = 0):
    """
    处理单个 test 目录：
    - 找到所有 jpg
    - 跳过已处理的
    - 并行/串行运行 func
    - 写入 results_noatten.json
    """
    global JSON_MEMORY_FILE
    JSON_MEMORY_FILE = f"{test_dir}/object_nodes.json"
    if os.path.exists(JSON_MEMORY_FILE):
        print("Loading memory from:", JSON_MEMORY_FILE)
        global memory_database
        memory_database = load_memory_from_json(JSON_MEMORY_FILE)
    else:
        print("No existing memory file found. Starting with an empty memory database.")
        # 创建一个json文件
        with open(JSON_MEMORY_FILE, "w") as f:
            json.dump({}, f)
    json_path = test_dir / "results_noatten.json"
    existing = load_existing_results(json_path)

    images = sorted(
        [p for p in test_dir.glob("*.jpg") if p.is_file()],
        key=lambda p: p.name
    )

    # 过滤掉已经有结果的文件（断点续跑）
    todo = [p for p in images if p.name not in existing]

    if not images:
        print(f"[INFO] {test_dir} 下未发现 jpg，跳过。")
        return
    print(f"[INFO] 处理 {test_dir.name}: 共 {len(images)} 张，待处理 {len(todo)} 张。")

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut2img = {ex.submit(process_one_image, p): p for p in todo}
            for fut in as_completed(fut2img):
                name, out = fut.result()
                existing[name] = out
    else:
        # 串行
        for p in todo:
            name, out = process_one_image(p)
            existing[name] = out

    save_results(json_path, existing)
    print(f"[DONE] 已保存 {test_dir.name}/results_noatten.json")


def main():
    parser = argparse.ArgumentParser(
        description="批量对 test*/ 目录下的 *.jpg 调用 func，并各自写入 results_noatten.json"
    )
    parser.add_argument(
        "--root",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_files"),
        help="根目录（包含 test*/ 子目录）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="并行线程数（0 或 1 为串行；>1 开启并行）",
    )
    parser.add_argument(
        "--strict-test-prefix",
        action="store_true",
        help="若指定，则只处理目录名严格匹配 'test' 后跟数字（如 test0、test12）",
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"根目录不存在：{root}")

    # 枚举 test 目录
    test_dirs = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        if args.strict_test_prefix:
            # 严格形如 test + 数字
            if p.name.startswith("test") and p.name[4:].isdigit():
                test_dirs.append(p)
        else:
            # 宽松：只要以 test 开头
            if is_test_dir(p):
                test_dirs.append(p)

    if not test_dirs:
        print(f"[INFO] {root} 下未找到 test 开头的子目录。")
        return

    for td in sorted(test_dirs, key=lambda x: x.name):
        process_test_dir(td, workers=args.workers)


if __name__ == "__main__":
    main()


