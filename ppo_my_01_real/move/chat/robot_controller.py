import json
import copy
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
在开始执行任务的时候，你需要给任务起一个简要名字，然后调用start函数，表示你要开始执行任务，请记住start函数在一项任务中只能执行一次。
在你使用工具的时候，你需要一次使用一个工具，不要一次使用多次工具。
用户不会告诉你物体的位置，你需要根据场景中的物体进行识别，调用detect函数获取物体位置。
当你拿起物体的时候，如果你不知道位置，你就需使用detect函数获取物体的位置，然后使用pickup函数拿起物体。
当你放置物体的时候，如果你不知道位置，你就需使用detect函数获取应该放置的位置，然后使用place函数放置物体。
左臂放置物体时，目标位置的y坐标必须≥-100；右臂放置物体时，目标位置的y坐标必须≤100。如果目标位置的y坐标在-100到100之间，可以选择任意手臂。
当你尝试放置物体时，如果当前手臂无法放置到目标位置，你可以使用handover函数将物体从一个机械臂移交给另一个机械臂，然后使用另一只手臂使用place函数放置物体到目标位置。
当你完成任务后，要回复执行完成。
"""
    
    TOOLS = {
        'start':  {
            'type': 'function',
            'function': {
                'name': 'start',
                'description': '开始一个任务，你需要先给任务起一个简要名字。',
                'parameters': {
                    'type': 'object',
                    'required': ['task'],
                    'properties': {
                        'task': {'type': 'string', 'description': '当前任务的名称'}
                    }
                }
            }
        },
        'detect':  {
            'type': 'function',
            'function': {
                'name': 'detect',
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
        'pickup': {
            'type': 'function',
            'function': {
                'name': 'pickup',
                'description': '根据三维坐标进行抓取操作，物体坐标需满足（左臂y≥-100，右臂y≤100）',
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
        },
        'handover':  {
            'type': 'function',
            'function': {
                'name': 'handover',
                'description': '将物体从一个机械臂交给另一个机械臂，arm参数需要当前物体所在的机械臂，如果你想要从左臂递给右臂，则arm参数为left，如果你想要从左臂递给右臂，则arm参数为left，如果你想要从右臂递给左臂，则arm参数为right。',
                'parameters': {
                    'type': 'object',
                    'required': ['arm'],
                    'properties': {
                        'arm': {'type': 'string', 'description': '机械臂的左右，可选值为left和right'}
                    }
                }
            }
        },
    }

    def __init__(self):
        self.state_manager = RobotStateManager()
        self.available_functions = {
            'start': self.start,
            'detect': self.detect,
            'pickup': self.pickup,
            'place': self.place,
            'handover': self.handover
        }

    def start(self, task: str) -> str:
        return f"开始执行任务： {task} "

    def detect(self, english_text: str) -> list:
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

    def pickup(self, location: list, arm: str) -> str:
        # 参数校验
        if arm not in ['left', 'right']:
            return "错误：机械臂名称参数错误，请使用 left 或 right"
        # 检查location是否在抓取范围内
        if arm == 'left' and location[1] < -100:
            return "错误：左臂不能抓取物体，因为位置 y<-100，请尝试使用其他手臂抓取"
        elif arm == 'right' and location[1] > 100:
            return "错误：右臂不能抓取物体，因为位置 y>100，请尝试使用其他手臂抓取"
        
        arm_name = "左臂" if arm == 'left' else "右臂"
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
            return f"错误：{arm_name} 正在抓取 {state_manager.arms[arm]}"
        
        # 执行抓取
        try:
            self.state_manager.update_object_state(target_obj, 'arm', arm)
            self.state_manager.arms[arm] = {
                'object': target_obj,
                'location': location  # 记录抓取时的位置
            }
            return f"成功：{arm_name}已拿起物体"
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
            return "错误：左臂放置位置 y 坐标不能小于 -100，请尝试移交其他手臂再放置"
        if arm == 'right' and y > 100:
            return "错误：右臂放置位置 y 坐标不能大于 100，请尝试移交其他手臂再放置"
        
        # 执行放置
        try:
            obj = self.state_manager.arms[arm]['object']
            self.state_manager.update_object_state(obj, 'location', location)
            self.state_manager.arms[arm] = None
            return f"成功：已放置物体到 {location}"
        except Exception as e:
            return f"错误：放置操作失败 - {str(e)}"

    def handover(self, arm: str) -> str:
        # 参数校验
        if arm not in ['left', 'right']:
            return "错误：机械臂名称参数错误，请使用 left 或 right"
        another_arm = 'left' if arm == 'right' else 'right'
        arm_name = "左臂" if arm == 'left' else "右臂"
        another_arm_name = "右臂" if arm == 'left' else "左臂"

        # 检查机械臂是否持有物体
        if not self.state_manager.arms[arm]:
            return f"错误：{arm_name}没有可移交物体"
        if self.state_manager.arms[another_arm]:
            return f"错误：需要接收物体的{another_arm_name}的夹爪已被占用"

        # 执行
        try:
            obj = self.state_manager.arms[arm]['object']

            self.state_manager.update_object_state(obj, 'arm', another_arm)
            self.state_manager.arms[arm], self.state_manager.arms[another_arm] = self.state_manager.arms[another_arm], self.state_manager.arms[arm]
            return f"成功：已移交{arm_name}的物体移交给{another_arm_name}"
        except Exception as e:
            return f"错误：放置操作失败 - {str(e)}"
        


class ConversationManager:
    def __init__(self, robot_operator):
        self.robot_operator = robot_operator
        self.max_steps = 10
        self.messages = [
            {"role": "system", "content": self.robot_operator.SYSTEM_PROMPT},
        ]


    def process_conversation(self, message):
        self.messages.append(copy.deepcopy(message))
        step = 0
        while step < self.max_steps:
            step += 1
            
            response = chat(
                # model='audibleblink/gemma3-tools:12b',
                model = 'mix_77/gemma3-qat-tools:12b',
                messages=self.messages,
                tools=list(self.robot_operator.TOOLS.values()),
                stream=False,
            )

            # 处理完整响应
            content = response.message.content
            tool_calls = getattr(response.message, 'tool_calls', [])
            
            # 生成助手响应事件
            if content:
                yield {
                    'type': 'assistant',
                    'content': content
                }
            
            if not tool_calls:
                break

            assistant_msg = {
                'role': 'assistant', 
                'content': content,
                'tool_calls': tool_calls
            }
            self.messages.append(assistant_msg)
            
            # 处理工具调用
            for tool_call in tool_calls:
                func_name = tool_call.function.name
                args = tool_call.function.arguments
                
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
                    'name': func_name,
                    'result': str(result)
                }
                
                # 添加工具响应到历史
                self.messages.append({
                    'role': 'tool',
                    'name': func_name,
                    'content': str(result)
                })

if __name__ == "__main__":
    # 初始化测试组件
    operator = RobotOperator()
    conversation = ConversationManager(operator)
    
    # 测试对话流程
    test_messages = {"role": "user", "content": "请帮我把香蕉放到白色篮子里"}
    
    
    print("=== 开始测试对话 ===")
    for event in conversation.process_conversation(test_messages):
        if event['type'] == 'assistant':
            print(f"[助手]{event['content']}")
        elif event['type'] == 'tool_call':
            print(f"\n[工具调用] {event['name']} 参数: {event['args']}")
        elif event['type'] == 'tool_result':
            print(f"[工具结果] {event['result']} 工具：{event['name']} \n")

    # print(test_messages)
    
    # 验证最终状态
    print("\n=== 最终状态验证 ===")
    print("左臂状态:", operator.state_manager.arms['left'])
    print("右臂状态:", operator.state_manager.arms['right'])
    print("香蕉位置:", operator.state_manager.get_object_location('banana'))
    print("篮子位置:", operator.state_manager.get_object_location('white basket'))
    