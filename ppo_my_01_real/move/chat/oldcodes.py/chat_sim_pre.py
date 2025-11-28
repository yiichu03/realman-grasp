from ollama import chat
from ollama import ChatResponse
from ollama import Message
import json

system_prompt = """你是一个有双臂的机器人，你位于坐标原点[0, 0, 0]，左臂基座被固定在[0, 250, 0], 右臂基座被固定在[0, -250, 0]，其中坐标的顺序是x,y,z, 单位是毫米。
你需要使用中文进行对话。 
用户不会告诉你物体的位置，你需要根据场景中的物体进行识别，调用open_vocabulary_object_detection函数获取物体位置。
在你使用工具的时候，你需要一次使用一个工具，不要一次使用多次工具。
当你抓取物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取物体的位置，然后使用grasp函数抓取物体。
当你放置物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取应该放置的位置，然后使用place函数放置物体。"""

# 工具定义（修正参数类型）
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
        'description': '根据三维坐标进行抓取操作',
        'parameters': {
            'type': 'object',
            'required': ['location', 'arm'],
            'properties': {
                'location': {
                    'type': 'array',
                    'items': {'type': 'integer'},
                    'description': '三维坐标[x,y,z]'
                },
                'arm': {'type': 'string', 'enum': ['left_arm', 'right_arm']}
            }
        }
    }
}

place_tool = {
    'type': 'function',
    'function': {
        'name': 'place',
        'description': '将物体放置到指定坐标位置',
        'parameters': {
            'type': 'object',
            'required': ['location', 'arm'],
            'properties': {
                'location': {
                    'type': 'array',
                    'items': {'type': 'integer'},
                    'description': '三维坐标[x,y,z]'
                },
                'arm': {'type': 'string', 'enum': ['left_arm', 'right_arm']}
            }
        }
    }
}

# 工具实现函数
def open_vocabulary_object_detection(english_text: str) -> list:
    """模拟物体检测返回测试数据"""
    return {
        'banana': [[400, -250, 50]],
        'white basket': [[400, 250, 30]],
        'table': [[0, 0, -200]],
    }.get(english_text.lower(), [])

def grasp(location: list, arm: str) -> bool:
    """模拟抓取操作"""
    print(f"使用{arm}抓取物体，坐标：{location}")
    return True

def place(location: list, arm: str) -> bool:
    """模拟放置操作"""
    print(f"使用{arm}放置物体到：{location}")
    return True

# 自动对话处理函数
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

            # 执行对应的工具函数
            result = "False"
            if func_name == 'open_vocabulary_object_detection':
                english_text = args.get('english text', '')
                detection_result = available_functions[func_name](english_text)
                result = str(detection_result)
            elif func_name in ['grasp', 'place']:
                success = available_functions[func_name](
                    args.get('location', []),
                    args.get('arm', 'right_arm'))
                result = str(success)

            # 添加工具响应
            messages.append({
                'role': 'tool',
                'name': func_name,
                'content': result,
                # 'tool_call_id': tool_call.id
            })
            print(f"工具调用结果：{func_name}, 参数 {args} -> {result}")

    return messages

# 初始化对话
if __name__ == "__main__":
    initial_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "请帮我把香蕉放到白色篮子里"}
    ]
    
    final_messages = run_conversation(initial_messages)
    print("\n最终对话记录：")
    print(final_messages)
    # for msg in final_messages:
    #     print(f"{msg['role'].upper()}: {msg.get('content', '')}")