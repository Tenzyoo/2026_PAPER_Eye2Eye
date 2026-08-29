import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple
from PIL import Image, ImageDraw
import numpy as np
from pydantic import BaseModel, Field
import io 
import base64
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer, AutoModel, AutoProcessor
import pandas as pd
import json
import os
from openai import OpenAI
import torch

print("[1] 正在加载CLIP模型，请稍候...")

device = "cuda" if torch.cuda.is_available() else "cpu"
name = "BAAI/AltCLIP"  # 中英双语版 MiniLM V2/ 图像文本双模态的编码器
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
processor = AutoProcessor.from_pretrained(name,cache_dir=CACHE_DIR)
model = AutoModel.from_pretrained(name,cache_dir=CACHE_DIR).eval().to(device)

def encode_text_np(text: str) -> np.ndarray:
    """
    输入：单条字符串
    输出：归一化后的文本向量 (D,) 的 numpy 数组
    """
    inputs = processor(text=text, return_tensors="pt", truncation=True, max_length=77).to(device)
    z = model.get_text_features(**inputs)             # [1, D]
    z = z / z.norm(dim=1, keepdim=True)               # L2 归一化
    return z[0].detach().cpu().numpy()                # (D,)

@torch.inference_mode()
def encode_image_np(img: Image.Image) -> np.ndarray:
    """
    输入：PIL.Image.Image（RGB）
    输出：归一化后的图像向量 (D,) 的 numpy 数组
    """
    inputs = processor(images=img, return_tensors="pt").to(device)  # 不需要 padding
    z = model.get_image_features(**inputs)            # [1, D]
    z = z / z.norm(dim=1, keepdim=True)               # L2 归一化
    return z[0].detach().cpu().numpy()                # (D,)




if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("请先设置环境变量 OPENAI_API_KEY（例如 export OPENAI_API_KEY=...）")
client = OpenAI()
print("[1] 模型加载完毕。")

# def image_encoder(image):
#     print("[FUNC: image_encoder] Image Encode ... ")
#     inputs = processor(images=image, return_tensors="pt", padding=True)  # 转为PyTorch张量
#     image_features = model.get_image_features(**inputs).detach().numpy()
#     image_features = image_features / np.linalg.norm(image_features, axis=1, keepdims=True)# 检查结果
#     print("[FUNC: image_encoder] 图像特征维度:", image_features.shape)  # 应为 (1, 512)
#     print("[FUNC: image_encoder] 图像特征示例:", image_features[0][:5])  # 查看前5个值
#     return image_features[0]

def open_from_path(path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.png")):
    image = Image.open(path).convert("RGB")  # 确保图像为RGB格式
    return image

# def text_encoder(text = "a face of a person"):
#     print("[FUNC: text_encoder] Text Encode ... ")
#     text_inputs = processor(text, return_tensors="pt", truncation=True, max_length=77)
#     text_features = model.get_text_features(**text_inputs).detach().numpy()
#     text_features = text_features / np.linalg.norm(text_features, axis=1, keepdims=True)
#     print("[FUNC: text_encoder] 文本特征维度:", text_features.shape)  # 应为 (1, 512)
#     print("[FUNC: text_encoder] 文本特征示例:", text_features[0][:5])  # 查看前5个值
#     return text_features[0]

class AIResponse(BaseModel):
    triggering_intent: str
    response_generated: Dict[str, Any]
    outcome: str
    user_feedback_details: str

class Relationship(BaseModel):
    ID: str
    relationship: str


class BoundingBox(BaseModel):
    """Represents a bounding box for object detection in 2D space."""
    xmin: float
    ymin: float
    xmax: float
    ymax: float

class BaseMemoryNode(BaseModel):
    """
    The abstract base class for all entities within the knowledge base.
    It establishes the fundamental attributes for unique identification,
    typing, and temporal tracking.
    """
    node_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Globally unique identifier (UUID) for the node."
    )
    # Note: Using timezone-aware datetime objects is a best practice.
    timestamp_created: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of the node's creation."
    )
    timestamp_last_accessed: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of the node's last access or update."
    )
    source_snapshot_ids: List[str] = Field(
        default_factory=list,
        description="A list of EventNode IDs that provide evidence for this node's existence or state."
    )

    def touch(self) -> None:
        """Updates the last accessed timestamp to the current UTC time."""
        self.timestamp_last_accessed = datetime.now(timezone.utc)


class ObjectNode(BaseMemoryNode):
    """Represents a physical entity in the world."""
    label: str = Field(..., description="The generic label of the object identified by a vision model (e.g., 'cup').")
    description: Optional[str] = Field(None, description="A natural language description of the entity.")
    image_embedding: Optional[List[float]] = Field(None, description="A multi-modal vector embedding for semantic search.")
    text_embeddings: Optional[List[List[float]]] = Field(None, description="A descrption vector embedding for semantic search.")
    last_known_bbox: Optional[BoundingBox] = Field(None, description="The last known bounding box in a visual frame.")
    last_seen_image: Optional[str] = Field(None, description="Base64 encoded string of the last seen image frame.")
    relationship: List[Relationship] = Field(default_factory=list, description="A list of relationships to other objects.")
    user_intent: str = Field(default="", description="The user's intent when interacting with this object.")
    AI_response: List[AIResponse] = Field(default_factory=list, description="A list of AI responses related to this object.")
    activity_description: str = Field(default="", description="A description of the user activity.")
    def get_json(self) -> Dict[str, Any]:
        """Returns a JSON-serializable dictionary representation of the node."""
        ret_json = {
            "label": self.label,
            "description": self.description,
            "user_intent": self.user_intent,
            "activity_description": self.activity_description,
            "relationship": [rel.model_dump() for rel in self.relationship],
            "AI_response": [resp.model_dump() for resp in self.AI_response],
        }
        return ret_json
    




def get_crop(frame: Image.Image, bbox: BoundingBox) -> Image.Image:
    crop_box = (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
    cropped_image = frame.crop(crop_box)
    return cropped_image
def encode_image_to_base64(image: Image.Image) -> str:
    """
    Encodes a PIL Image object into a Base64 string.

    Args:
        image (Image.Image): The PIL Image to encode.

    Returns:
        str: The Base64 encoded string representation of the image.
    """
    # 1. 创建一个内存中的二进制流（in-memory binary stream）
    buffered = io.BytesIO()
    
    # 2. 将图像以PNG格式保存到这个流中。PNG是无损格式，适合保存证据。
    image.save(buffered, format="PNG")
    
    # 3. 获取流中的二进制数据，并使用base64进行编码
    img_bytes = buffered.getvalue()
    base64_bytes = base64.b64encode(img_bytes)
    
    # 4. 将base64的字节串解码为UTF-8字符串，以便于存储和打印
    base64_string = base64_bytes.decode("utf-8")
    
    return base64_string
def test_get_crop():
    IMAGE_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.png")
    
    # 2. 加载图像文件
    try:
        print(f"正在从文件加载图像: {IMAGE_FILE_PATH}")
        # 使用Pillow的Image.open()来加载图片
        pil_frame = Image.open(IMAGE_FILE_PATH)
        
        # 确保图像是RGB格式
        pil_frame = pil_frame.convert("RGB")
    except FileNotFoundError:
        print(f"错误：找不到文件 '{IMAGE_FILE_PATH}'。")
        print("请确保在代码文件同目录下放置了一张名为 'test_image.jpg' 的图片。")
        exit()
    except Exception as e:
        print(f"加载图片时发生错误: {e}")
        exit()

    # 3. 显示（保存）完整的原始图像
    print("第一步：保存完整的原始图像...")
    # pil_frame.show(title="Original Full Frame") # This line causes the error
    pil_frame.save("original_frame.png")
    print("...已保存为 'original_frame.png'")

    # 4. 定义一个用于演示的固定边界框
    frame_width, frame_height = pil_frame.size
    offset_x = frame_width // 2 - 100
    offset_y = frame_height // 2 - 100
    
    bbox_to_crop = BoundingBox(
        xmin=offset_x, 
        ymin=offset_y, 
        xmax=offset_x + 200, 
        ymax=offset_y + 200
    )
    print(f"\n第二步：使用预设的边界框进行裁剪: {bbox_to_crop.model_dump()}")
    
    # 5. 调用get_crop函数
    cropped_image = get_crop(pil_frame, bbox_to_crop)
    
    # 6. 显示（保存）裁剪后的图像
    print("\n第三步：保存裁剪后的图像...")
    # cropped_image.show(title="Cropped Result") # This line also causes the error
    cropped_image.save("cropped_result.png")
    print("...已保存为 'cropped_result.png'")

    print("\n处理完成！")

def get_summarize_prompt(trigger_type, transcript_text):
    prompt = f'''
    你是一个观察敏锐的第一人称视角AI助手。请分析提供的图像和上下文数据。你的任务是分析快照中用户的行为，并输出一份结构化的摘要。请识别用户的核心动作、他们正在交互的对象，并推断他们最可能的即时意图。你的输出必须是一个单一、简洁的JSON对象。

    <input>你将收到以下输入数据：
    1. <snapshot>:第一人称的视频帧（快照），可能包含用户的凝视点（关注点）或者手部图像
    2. <trigger_types>:["眼动焦点注视单一物体超过六秒钟"，“手部坐标与物体坐标重叠”]
    3. <transcript_text>:用户与系统最近的交互的语音转文本

    
    请根据这些输入，执行以下步骤，然后将你的最终输出格式化为单个JSON对象：
    1.  **识别用户核心动作**: 分析“注意力线索”和“语音文本”，判断用户的核心动作（例如，“正在凝视”、“正指向”、“正在询问”）。
    2.  **识别目标对象**: 将核心动作与图像进行关联，找出用户正在交互的那个核心对象。
    3.  **推断用户意图**: 综合所有信息，对用户的即时目标或问题做一个简洁的推断。



    **最终输出必须严格遵循以下JSON格式：**
    {{
        "label": "用户关注的物体对象标签",
        "description": "结合上下文，对于物体的具体描述，仅描述主要物体，要求描述详细具体；说明交互对象的功能或用途",
        "activity_description":"基于当前交互对象，当前用户的交互活动描述，要求详细具体",
        "user_intent":"用户的意图描述，要求详细具体；当前用户的意图或问题，用户接下来可能希望获取什么样的指导和辅助"
    }}


    现在请根据我的输入完成任务：
    trigger_types = {trigger_type}
    transcript_text = {transcript_text}
    '''
    return prompt

def vlm_chat_mock(image_bytes, prompt: str) -> str:
    # 将图片字节转为 base64
    # img_b64 = base64.b64encode(image_bytes).decode("utf-8")
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_bytes}"}}
    ]
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "你是一个名叫SharedVision的协作伙伴，致力于与当期的AR用户实时对话并提供辅助。当前用户正佩戴着AR眼镜与你对话，你需要了解用户的上下文环境，为用户的操作行为提供辅助。你的目标是帮助用户完成程序性任务（咖啡机操作）、分类任务（书籍分类）、诊断任务（电路板检查），你需要理解用户在这些任务中正在进行的行为，推断其中的意图，推断你应该如何提供帮助。你的分析应该是围绕这些任务的，请不要提供无关的辅助建议。你的语气应该总是耐心、友好的。在不确定时，你应该主动提问而不是猜测。你所有的回答都必须遵循JSON格式。"
            },
            {
                "role": "user",
                "content": content
            }
        ],
        max_tokens=2048
    )
    return response.choices[0].message.content


def load_memory_from_json(path: str) -> Dict[str, Any]:
    """Loads the memory database from a JSON file."""
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            print(f"Loading existing memory from '{path}'...")
            return json.load(f)
    print(f"No memory file found at '{path}'. Starting with an empty memory.")
    return {}
def save_memory_to_json(memory_db: Dict[str, Any], path: str):
    """Saves the memory database to a JSON file."""
    with open(path, 'w', encoding='utf-8') as f:
        # Pydantic's .model_dump() serializes datetime objects correctly with a helper
        json.dump(memory_db, f, indent=2, default=str, ensure_ascii=False)
    print(f"✅ Memory successfully saved to '{path}'. Total records: {len(memory_db)}")
def extract_and_parse_json(text_with_json: str) -> Optional[Dict[str, str]]:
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
# --- 4. 核心功能：Find or Create Object 函数 (已合并您的创建逻辑) ---
def find_or_create_obj(
    frame: Image.Image,
    bbox: BoundingBox,
    context: str,
    memory_db: Dict[str, Any],
    ret_json = None,
    similarity_threshold: float = 0.9,
    # trigger_type = "其他"
) -> ObjectNode:
    print(f"\n--- Processing observation: '{context}' ---")
    crop = get_crop(frame, bbox)
    # 保存crop到本地
    # frame.save("xxx.png")
    # crop.save("crop_image.png")
    new_embedding = encode_image_np(crop)

    # --- 图像嵌入相似度 ---
    max_image_similarity = 0.0
    most_similar_image_idx = None
    if memory_db:
        existing_ids = list(memory_db.keys())
        existing_embeddings = np.array([data['image_embedding'] for data in memory_db.values()])
        similarities = np.dot(existing_embeddings, new_embedding)
        most_similar_image_idx = np.argmax(similarities)
        max_image_similarity = similarities[most_similar_image_idx]
        print(f"Highest image similarity found: {max_image_similarity:.4f}")

    
    #########################
    # --- 文本嵌入与相似度 ---
    # summarize_prompt = get_summarize_prompt(trigger_type= trigger_type,transcript_text=context)
    # ret_json = extract_and_parse_json(vlm_chat_mock(encode_image_to_base64(frame),summarize_prompt))
    # print(ret_json)
    label = ret_json.get('label') or 'unknown'
    description = ret_json.get('description') or 'unknown'
    activity_description = ret_json.get('activity_description') or 'unknown'
    user_intent = ret_json.get('user_intent') or 'unknown'
    ##########################



    text_embeddings = []
    if label: text_embeddings.append(encode_text_np(label))
    if description: text_embeddings.append(encode_text_np(description))
    # if activity_description: text_embeddings.append(encode_text_np(activity_description))
    # if user_intent: text_embeddings.append(encode_text_np(user_intent))


    max_text_similarity = 0.0
    most_similar_text_idx = None
    if memory_db and text_embeddings:
        # 将每个节点的text_embeddings展平成一维list
        existing_text_embeddings = []
        for data in memory_db.values():
            emb_list = data.get('text_embeddings')
            if emb_list is not None:
                for emb in emb_list:
                    existing_text_embeddings.append(np.array(emb))
        if existing_text_embeddings:
            # 计算与每个embedding的相似度，取最大值
            similarities = [np.dot(emb, text_embeddings[0]) / (np.linalg.norm(emb) * np.linalg.norm(text_embeddings[0]) + 1e-8) for emb in existing_text_embeddings]
            # print(similarities)
            most_similar_text_idx = np.argmax(similarities)
            max_text_similarity = similarities[most_similar_text_idx]
            print(f"Highest text similarity found: {max_text_similarity:.4f}")
    
    if max_image_similarity > similarity_threshold:
        print(f"MATCH FOUND by image! Re-identifying and updating existing object.")
        matched_node_id = existing_ids[most_similar_image_idx]
        node_data = memory_db[matched_node_id]
        node = ObjectNode(**node_data)

        node.last_known_bbox = bbox
        node.last_seen_image = encode_image_to_base64(frame)
        # node.user_intent = user_intent
        # node.activity_description = activity_description
        # node.description = description
        situation = {
            "user_intent":user_intent,
            "activity_description":activity_description,
            "description":description
        }
        node.touch()
        return node, situation
    elif max_text_similarity > similarity_threshold:
        print(f"MATCH FOUND by text! Re-identifying and updating existing object.")
        matched_node_id = existing_ids[most_similar_text_idx // len(text_embeddings)]
        node_data = memory_db[matched_node_id]
        node = ObjectNode(**node_data)
        node.last_known_bbox = bbox
        node.last_seen_image = encode_image_to_base64(frame)
        # node.user_intent = user_intent
        # node.activity_description = activity_description
        # node.description = description
        situation = {
            "user_intent":user_intent,
            "activity_description":activity_description,
            "description":description
        }
        node.touch()
        return node, situation
        
        

    print("NO MATCH found. Creating a new object node. =========================")
    print(label)
    print(description)
    print(user_intent)
    print(activity_description)
    print("====================================================================")
    situation = {
            "user_intent":user_intent,
            "activity_description":activity_description,
            "description":description
        }
    return ObjectNode(
        label=label,
        description=description,
        image_embedding=new_embedding.tolist(),
        text_embeddings=[emb.tolist() for emb in text_embeddings],
        last_known_bbox=bbox,
        last_seen_image=encode_image_to_base64(frame),
        relationship=[],
        user_intent=user_intent,
        activity_description=activity_description,
        AI_Response=[]
    ), situation
def image_from_base64(base64_str):
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return img


# if __name__ == "__main__":

#     IMAGE_FILE_PATH = "IMG_0222.PNG"
#     JSON_MEMORY_FILE = "object_nodes.json"

#     memory_database = load_memory_from_json(JSON_MEMORY_FILE)
    
#     try:
#         source_frame = Image.open(IMAGE_FILE_PATH).convert("RGB")
#     except FileNotFoundError:
#         print(f"错误：找不到文件 '{IMAGE_FILE_PATH}'。请准备一张测试图片。")
#         exit()
#     context = "我想休息一下"
#     w, h = source_frame.size
#     bbox = BoundingBox(xmin=(w//4), ymin=(h//4), xmax=(1)*(w//4)+100, ymax=(1)*(h//4)+100)
    
#     processed_node, sit = find_or_create_obj(source_frame, bbox, context, memory_database)
#     # print(processed_node.model_dump())
#     # Upsert the node into the in-memory database
#     memory_database[processed_node.node_id] = processed_node.model_dump()

#     # After processing all observations for this session, save the entire memory back to the file
#     save_memory_to_json(memory_database, JSON_MEMORY_FILE)

#     print("\n--- Final content of the memory file (preview) ---")
#     for node_id, data in memory_database.items():
#         print(f"ID: {node_id}, Label: {data['label']}, Updated: {data['timestamp_last_accessed']}")