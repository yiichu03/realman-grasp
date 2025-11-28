import json
from ollama import chat

class RobotStateManager:
    def __init__(self):
        self.object_states = {
            'banana': {'type': 'location', 'value': [400, -250, 50]},
            'white basket': {'type': 'location', 'value': [400, 250, 30]},
            'table': {'type': 'location', 'value': [0, 0, -200]}
        }
        self.arms = {'left': None, 'right': None}

    def get_object_location(self, obj_name: str):
        state = self.object_states.get(obj_name)
        if not state:
            return None
        if state['type'] == 'arm':
            return self.arms[state['value']]['location'] if self.arms[state['value']] else None
        return state['value']

    def update_object_state(self, obj_name: str, state_type: str, value):
        if state_type not in ['location', 'arm']:
            raise ValueError("Invalid state type")
        self.object_states[obj_name] = {'type': state_type, 'value': value}

class RobotOperator:
    SYSTEM_PROMPT = """你是一个有双臂的机器人，你位于坐标原点[0, 0, 0]，左臂基座被固定在[0, 250, 0], 右臂基座被固定在[0, -250, 0]，其中坐标的顺序是x,y,z, 单位是毫米。
你需要使用中文进行对话。 
用户不会告诉你物体的位置，你需要根据场景中的物体进行识别，调用open_vocabulary_object_detection函数获取物体位置。
在你使用工具的时候，你需要一次使用一个工具，不要一次使用多次工具。
当你抓取物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取物体的位置，然后使用grasp函数抓取物体。
当你放置物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取应该放置的位置，然后使用place函数放置物体。
左臂放置物体时，目标位置的y坐标必须≥-100；右臂放置物体时，目标位置的y坐标必须≤100。如果目标位置的y坐标在-100到100之间，可以选择任意手臂。
当你尝试放置物体时，如果当前手臂无法放置到目标位置（例如目标位置的y坐标超出当前手臂的限制），应先将物体放置到中间过渡位置（例如[0, 0, 0]），然后使用另一只手臂重新抓取并放置到目标位置。
当你完成任务后，要进行礼貌回复。
"""
    
    TOOLS = {
        'open_vocabulary_object_detection':  {
            'type': 'function',
            'function': {
                'name': 'open_vocabulary_object_detection',
                'description': '根据英文文本提示在场景中进行开放目标检测，返回检测到的物体坐标列表',
                'parameters': {
                    'type': 'object',
                    'required': ['english_text'],
                    'properties': {
                        'english_text': {'type': 'string', 'description': '要检测的物品英文描述'}
                    }
                }
            }
        },
        'grasp': {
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
        }, 
        'place': {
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
    }

    def __init__(self):
        self.state_manager = RobotStateManager()
        self.available_functions = {
            'open_vocabulary_object_detection': self.open_vocabulary_object_detection,
            'grasp': self.grasp,
            'place': self.place
        }

    def open_vocabulary_object_detection(self, english_text: str) -> list:
        """改进的物体检测函数"""
        obj_name = english_text.lower()
        obj_state = self.state_manager.object_states.get(obj_name)
        
        # 被抓取的物体不在场景中
        if obj_state and obj_state['type'] == 'arm':
            return []
        
        # 返回位置信息
        locations = []
        if obj_state and obj_state['type'] == 'location':
            locations.append(obj_state['value'].copy())
        return locations

    def grasp(self, location: list, arm: str) -> str:
        # 参数校验
        if arm not in ['left', 'right']:
            return "错误：机械臂名称参数错误，请使用 left 或 right"
        
        # 查找可抓取物体
        target_obj = None
        for obj, state in self.state_manager.object_states.items():
            if state['type'] == 'location' and state['value'] == location:
                target_obj = obj
                break
        
        if not target_obj:
            return f"错误：位置 {location} 没有可抓取物体"
        
        # 检查机械臂可用性
        if self.state_manager.arms[arm]:
            return f"错误：{arm} 臂正在抓取 {state_manager.arms[arm]}"
        
        # 执行抓取
        try:
            self.state_manager.update_object_state(target_obj, 'arm', arm)
            self.state_manager.arms[arm] = {
                'object': target_obj,
                'location': location  # 记录抓取时的位置
            }
            return f"成功：{arm} 臂已抓取 {target_obj}"
        except Exception as e:
            return f"错误：抓取操作失败 - {str(e)}"

    def place(self, location: list, arm: str) -> str:
        # 参数校验
        if arm not in ['left', 'right']:
            return "错误：机械臂名称参数错误，请使用 left 或 right"
        
        # 检查机械臂是否持有物体
        if not self.state_manager.arms[arm]:
            return "错误：当前机械臂没有抓取物体"
        
        # 坐标限制检查
        y = location[1]
        if arm == 'left' and y < -100:
            return "错误：左臂放置位置 y 坐标不能小于 -100"
        if arm == 'right' and y > 100:
            return "错误：右臂放置位置 y 坐标不能大于 100"
        
        # 执行放置
        try:
            obj = self.state_manager.arms[arm]['object']
            self.state_manager.update_object_state(obj, 'location', location)
            self.state_manager.arms[arm] = None
            return f"成功：已放置 {obj} 到 {location}"
        except Exception as e:
            return f"错误：放置操作失败 - {str(e)}"

class ConversationManager:
    def __init__(self, robot_operator):
        self.robot_operator = robot_operator
        self.max_steps = 10

    def process_conversation(self, messages):
        """带流式处理的对话流程"""
        messages = messages.copy()
        step = 0
        
        while step < self.max_steps:
            step += 1
            
            # 流式获取LLM响应
            response_stream = chat(
                model='audibleblink/gemma3-tools:12b',
                messages=messages,
                tools=list(self.robot_operator.TOOLS.values()),
                stream=True 
            )
            
            # 处理流式响应
            full_content = ""
            tool_calls = []
            for chunk in response_stream:
                # 收集内容
                if chunk.message.content:
                    full_content += chunk.message.content
                    yield {
                        'type': 'assistant_chunk',
                        'content': chunk.message.content
                    }
                
                # 收集工具调用
                if hasattr(chunk.message, 'tool_calls') and chunk.message.tool_calls:
                    tool_calls += chunk.message.tool_calls

            
            # 添加助手消息到历史
            assistant_msg = {
                'role': 'assistant', 
                'content': full_content,
                'tool_calls': tool_calls
            }
            messages.append(assistant_msg)
            
            # 处理工具调用
            if not tool_calls:
                break
                
            for tool_call in tool_calls:
                func_name = tool_call.function.name
                args = tool_call.function.arguments
                print(f"工具调用：{func_name}, 参数 {args}")
                
                # 发送工具调用事件
                yield {
                    'type': 'tool_call',
                    'name': func_name,
                    'args': args
                }
                try:
                    handler = self.robot_operator.TOOLS.get(func_name)
                    if not handler:
                        result = f"未知工具: {func_name}"
                    else:
                        # 动态获取方法并提取参数
                        method = getattr(self.robot_operator, func_name)
                        result = method(**args)
                except KeyError as e:
                    result = f"缺少必要参数: {e}"
                except AttributeError:
                    result = f"未实现的方法: {func_name}"
                except Exception as e:
                    result = f"执行错误: {str(e)}"
                
                # 发送工具结果
                yield {
                    'type': 'tool_result',
                    'result': str(result)
                }
                
                # 添加工具响应到历史
                messages.append({
                    'role': 'tool',
                    'name': func_name,
                    'content': str(result)
                })

if __name__ == "__main__":
    # 初始化测试组件
    operator = RobotOperator()
    conversation = ConversationManager(operator)
    
    # 测试对话流程
    test_messages = [
        {"role": "system", "content": operator.SYSTEM_PROMPT},
        {"role": "user", "content": "请帮我把香蕉放到白色篮子里"}
    ]
    
    print("=== 开始测试对话 ===")
    for event in conversation.process_conversation(test_messages):
        if event['type'] == 'assistant_chunk':
            print(f"Assistant: {event['content']}", end="", flush=True)
        elif event['type'] == 'tool_call':
            print(f"\n[工具调用] {event['name']} 参数: {event['args']}")
        elif event['type'] == 'tool_result':
            print(f"[工具结果] {event['result']}\n")
    
    # 验证最终状态
    print("\n=== 最终状态验证 ===")
    print("左臂状态:", operator.state_manager.arms['left'])
    print("右臂状态:", operator.state_manager.arms['right'])
    print("香蕉位置:", operator.state_manager.get_object_location('banana'))
    print("篮子位置:", operator.state_manager.get_object_location('white basket'))
    
    # 保存对话记录
    # from datetime import datetime
    # filename = f"test_log_{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    # with open(filename, 'w') as f:
    #     json.dump(test_messages, f, indent=2, ensure_ascii=False)
    # print(f"对话记录已保存到: {filename}")