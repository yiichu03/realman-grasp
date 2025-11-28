from ollama import chat
from ollama import ChatResponse
from ollama import Message
import json

system_prompt = """你是一个有双臂的机器人，你位于坐标原点[0, 0, 0]，左臂基座被固定在[0, 250, 0], 右臂基座被固定在[0, -250, 0]，其中坐标的顺序是x,y,z, 单位是毫米。
你需要使用中文进行对话。 
用户不会告诉你物体的位置，你需要根据场景中的物体进行识别，调用open_vocabulary_object_detection函数获取物体位置。
在你使用工具的时候，你需要一次使用一个工具，不要一次使用多次工具。
当你抓取物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取物体的位置，然后使用grasp函数抓取物体。
当你放置物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取应该放置的位置，然后使用place函数放置物体。
左臂放置物体时，目标位置的y坐标必须≥-100；右臂放置物体时，目标位置的y坐标必须≤100。如果目标位置的y坐标在-100到100之间，可以选择任意手臂。
当你尝试放置物体时，如果当前手臂无法放置到目标位置（例如目标位置的y坐标超出当前手臂的限制），应先将物体放置到中间过渡位置（例如[0, 0, 0]），然后使用另一只手臂重新抓取并放置到目标位置。
当你完成任务后，要进行礼貌回复。
"""

# 当用户询问后，你要先告诉用户你打算做什么，等用户同意或确认后，然后再开始调用工具执行任务。



open_vocabulary_object_detection_tool = {
    'type': 'function',
    'function': {
        'name': 'open_vocabulary_object_detection',
        'description': '根据英文文本提示在场景中进行开放目标检测，返回检测到的物体坐标列表',
        'parameters': {
            'type': 'object',
            'required': ['english text'],
            'properties': {
                'english text': {'type': 'string', 'description': '要检测的物品英文描述'}
            }
        }
    }
}

grasp_tool = {
    'type': 'function',
    'function': {
        'name': 'grasp',
        'description': '根据三维坐标进行抓取操作，抓取坐标需满足（左臂y≥-100，右臂y≤100）',
        'parameters': {
            'type': 'object',
            'required': ['location', 'arm'],
            'properties': {
                'location': {
                    'type': 'array',
                    'items': {'type': 'integer'},
                    'description': '三维坐标[x,y,z]'
                },
                'arm': {'type': 'string', 'description': '机械臂的左右，可选值为left和right'}
            }
        }
    }
}

place_tool = {
    'type': 'function',
    'function': {
        'name': 'place',
        'description': '将物体放置到指定坐标位置（左臂y≥-100，右臂y≤100）',
        'parameters': {
            'type': 'object',
            'required': ['location', 'arm'],
            'properties': {
                'location': {
                    'type': 'array',
                    'items': {'type': 'integer'},
                    'description': '三维坐标[x,y,z]'
                },
                'arm': {'type': 'string', 'description': '机械臂的左右，可选值为left和right'}
            }
        }
    }
}

class ObjectStateManager:
    def __init__(self):
        # 存储所有物体的位置状态
        self.object_states = {
            'banana': {'type': 'location', 'value': [400, -250, 50]},
            'white basket': {'type': 'location', 'value': [400, 250, 30]},
            'table': {'type': 'location', 'value': [0, 0, -200]}
        }
        # 机械臂当前抓取的物体
        self.arms = {
            'left': None,
            'right': None
        }

    def get_object_location(self, obj_name: str):
        """获取物体当前位置（考虑被抓取状态）"""
        state = self.object_states.get(obj_name)
        if not state:
            return None
        
        if state['type'] == 'arm':
            return self.arms[state['value']]['location'] if self.arms[state['value']] else None
        return state['value']

    def update_object_state(self, obj_name: str, state_type: str, value):
        """更新物体状态"""
        if state_type not in ['location', 'arm']:
            raise ValueError("Invalid state type")
        
        self.object_states[obj_name] = {
            'type': state_type,
            'value': value
        }

# 全局状态管理器
state_manager = ObjectStateManager()

def open_vocabulary_object_detection(english_text: str) -> list:
    """改进的物体检测函数"""
    obj_name = english_text.lower()
    obj_state = state_manager.object_states.get(obj_name)
    
    # 被抓取的物体不在场景中
    if obj_state and obj_state['type'] == 'arm':
        return []
    
    # 返回位置信息
    locations = []
    if obj_state and obj_state['type'] == 'location':
        locations.append(obj_state['value'].copy())
    return locations

def grasp(location: list, arm: str) -> str:
    """改进的抓取函数"""
    # 参数校验
    if arm not in ['left', 'right']:
        return "错误：机械臂名称参数错误，请使用 left 或 right"
    
    # 查找可抓取物体
    target_obj = None
    for obj, state in state_manager.object_states.items():
        if state['type'] == 'location' and state['value'] == location:
            target_obj = obj
            break
    
    if not target_obj:
        return f"错误：位置 {location} 没有可抓取物体"
    
    # 检查机械臂可用性
    if state_manager.arms[arm]:
        return f"错误：{arm} 臂正在抓取 {state_manager.arms[arm]}"
    
    # 执行抓取
    try:
        state_manager.update_object_state(target_obj, 'arm', arm)
        state_manager.arms[arm] = {
            'object': target_obj,
            'location': location  # 记录抓取时的位置
        }
        return f"成功：{arm} 臂已抓取 {target_obj}"
    except Exception as e:
        return f"错误：抓取操作失败 - {str(e)}"

def place(location: list, arm: str) -> str:
    """改进的放置函数"""
    # 参数校验
    if arm not in ['left', 'right']:
        return "错误：机械臂名称参数错误，请使用 left 或 right"
    
    # 检查机械臂是否持有物体
    if not state_manager.arms[arm]:
        return "错误：当前机械臂没有抓取物体"
    
    # 坐标限制检查
    y = location[1]
    if arm == 'left' and y < -100:
        return "错误：左臂放置位置 y 坐标不能小于 -100"
    if arm == 'right' and y > 100:
        return "错误：右臂放置位置 y 坐标不能大于 100"
    
    # 执行放置
    try:
        obj = state_manager.arms[arm]['object']
        state_manager.update_object_state(obj, 'location', location)
        state_manager.arms[arm] = None
        return f"成功：已放置 {obj} 到 {location}"
    except Exception as e:
        return f"错误：放置操作失败 - {str(e)}"


# 自动对话处理函数（保持不变）
def run_conversation(initial_messages: list) -> list:
    messages = initial_messages.copy()
    available_functions = {
        'open_vocabulary_object_detection': open_vocabulary_object_detection,
        'grasp': grasp,
        'place': place,
    }
    i = 0 
    while i < 10:
        i += 1
        # 获取模型响应
        response = chat(
            model='audibleblink/gemma3-tools:12b',
            messages=messages,
            tools=[open_vocabulary_object_detection_tool, grasp_tool, place_tool],
            stream=False
        )
        
        # 添加助手消息
        messages.append(response.message)
        print(f"\n助手响应：{response.message.content}")

        # 检查是否需要继续处理工具调用
        if not response.message.tool_calls:
            break

        # 处理所有工具调用
        for tool_call in response.message.tool_calls:
            func_name = tool_call.function.name
            args = tool_call.function.arguments
            # print(f"工具调用：{func_name}, 参数 {args}")
            # 执行对应的工具函数
            result = "False"
            if func_name == 'open_vocabulary_object_detection':
                english_text = args.get('english text', '')
                detection_result = available_functions[func_name](english_text)
                result = str(detection_result)
            elif func_name in ['grasp', 'place']:
                success = available_functions[func_name](
                    args.get('location', []),
                    args.get('arm', 'right'))
                result = str(success)

            # 添加工具响应
            messages.append({
                'role': 'tool',
                'name': func_name,
                'content': result,
            })
            print(f"工具调用结果：{func_name}, 参数 {args} -> {result}")

    return messages

def save_conversation(final_messages, filename):
    """
    将对话记录保存为结构化的JSON文件，包含完整的对话流程和工具调用信息
    :param final_messages: 原始对话记录列表
    :param filename: 输出文件名
    """
    processed = []
    pending_tool_responses = []

    # 消息处理状态机
    for msg in final_messages:
        if msg['role'] == 'system':
            processed.append({
                'type': 'system',
                'content': msg['content']
            })
        
        elif msg['role'] == 'user':
            processed.append({
                'type': 'user_message',
                'content': msg['content']
            })
        
        elif msg['role'] == 'assistant':
            # 处理工具调用链
            tool_calls = []
            if 'tool_calls' in msg:
                for tc in msg['tool_calls']:
                    # 解析参数为字典
                    try:
                        args = json.loads(tc['function']['arguments'])
                    except:
                        args = tc['function']['arguments']
                    
                    tool_calls.append({
                        'tool': tc['function']['name'],
                        'request': args,
                        'response': None  # 等待后续填充
                    })
                    pending_tool_responses.append(tool_calls[-1])
            
            # 构建助手消息结构
            processed.append({
                'type': 'assistant_message',
                'content': msg.get('content', ''),
                'tool_calls': tool_calls.copy() if tool_calls else None
            })
        
        elif msg['role'] == 'tool' and pending_tool_responses:
            # 将工具响应与最近的请求匹配
            try:
                response_data = json.loads(msg['content'])
            except:
                response_data = msg['content']
            
            pending_tool_responses.pop(0)['response'] = {
                'status': 'success',
                'data': response_data
            }

    # 保存为格式化的JSON
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(processed, f, 
                 ensure_ascii=False, 
                 indent=2,
                 default=lambda o: str(o))  # 处理非序列化对象


# 初始化对话（保持不变）
if __name__ == "__main__":
    initial_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "请帮我把香蕉放到白色篮子里"}
    ]
    
    final_messages = run_conversation(initial_messages)
    print("\n最终对话记录：")
    print(final_messages)
    save_conversation(final_messages, 'conversation_log.json')

    