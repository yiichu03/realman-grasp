from ollama import chat
from ollama import ChatResponse
from ollama import Message


system_prompt = \
    """你是一个有双臂的机器人，你位于坐标原点[0, 0, 0]，左臂基座被固定在[0, 250, 0], 右臂基座被固定在[0, -250, 0]，其中坐标的顺序是x,y,z, 单位是毫米。
    你需要使用中文进行对话。 
    用户不会告诉你物体的位置，你需要根据场景中的物体进行识别，调用open_vocabulary_object_detection函数获取物体位置。
    在你使用工具的时候，你需要一次使用一个工具，不要一次使用多次工具。
    当你抓取物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取物体的位置，然后使用grasp函数抓取物体。
    当你放置物体的时候，如果你不知道位置，你就需使用open_vocabulary_object_detection函数获取应该放置的位置，然后使用place函数放置物体。
    """

open_vocabulary_object_detection_tool = {
    'type': 'function',
    'function': {
    'name': 'open_vocabulary_object_detection',
    'description': '根据英文文本提示在场景中进行开放目标检测，返回一个列表，里面的元素是检测到的物体的3维坐标，坐标的顺序是x,y,z, 单位是毫米。',
    'parameters': {
        'type': 'object',
        'required': ['english text'],
        'properties': {
        'english text': {'type': 'string', 'description': '你在场景中寻找的物品的英文描述'},
        },
    },
    },
}

grasp_tool = {
    'type': 'function',
    'function': {
    'name': 'grasp',
    'description': '根据一个三维坐标进行抓取，对应的机械臂会尝试抓取物体，会返回一个布尔值，表示是否抓取成功。',
    'parameters': {
        'type': 'object',
        'required': ['location', 'arm'],
        'properties': {
            'location': {'type': 'list of interger', 'description': '三维坐标，形如[x,y,z]'},
            'arm': {'type': 'string', 'description': '机械臂的左右，可选值为left_arm和right_arm'}
        }
    }
    }
}

place_tool = {
    'type': 'function',
    'function': {
    'name': 'place',
    'description': '将指定机械臂移动到一个三维坐标，然后打开夹爪，会返回一个布尔值，表示是否操作是否成功。',
    'parameters': {
        'type': 'object',
        'required': ['location', 'arm'],
        'properties': {
            'location': {'type': 'list of interger', 'description': '三维坐标，形如[x,y,z]'},
            'arm': {'type': 'string', 'description': '机械臂的左右，可选值为left_arm和right_arm'}
        }
    }
    }
}


available_functions = {
  'open_vocabulary_object_detection': open_vocabulary_object_detection_tool,
  'grasp': grasp_tool,
  'place': place_tool,
}

def show_chat(messages):
    response = chat(
        model='audibleblink/gemma3-tools:12b',
        messages=messages,
        tools=list(available_functions.values()),
        stream=False
    )

    messages.append(response.message)
    print(messages)
    print('\n')


def rq_msg(name, arguments, content=''):
    rq = Message.ToolCall(
        function=Message.ToolCall.Function(
            name=name, 
            arguments=arguments))
    msg = Message(role='assistant', 
                content=content, 
                images=None, 
                tool_calls=[rq])
    return msg


rq1 = rq_msg('open_vocabulary_object_detection', {'english text': 'banana'})
aw1 = {'role': 'tool', 'content': '[[400, -250, 50]]', 'name': 'open_vocabulary_object_detection'}
rq2 = rq_msg('grasp', {'arm': 'right_arm', 'location': [400, -250, 50]})
aw2 = {'role': 'tool', 'content': 'True', 'name': 'grasp'}
rq3 = rq_msg('open_vocabulary_object_detection', {'english text': 'white basket'})
aw3 = {'role': 'tool', 'content': '[[400, 250, 30]]', 'name': 'open_vocabulary_object_detection'}
rq4 = rq_msg('place', {'arm': 'right_arm', 'location': [400, 250, 30]})
aw4 = {'role': 'tool', 'content': 'True', 'name': 'place'}


messages1 = [
        {"role": "system", "content": system_prompt},
        {'role': 'user', 'content': "请帮我把香蕉放到白色篮子里"},
    ]


messages2 = [
        {"role": "system", "content": system_prompt},
        {'role': 'user', 'content': "请帮我把香蕉放到白色篮子里"},
        rq1,
        aw1,
    ]

messages3 = [
        {"role": "system", "content": system_prompt},
        {'role': 'user', 'content': "请帮我把香蕉放到白色篮子里"},
        rq1,
        aw1,
        rq2,
        aw2,
    ]

messages4 = [
        {"role": "system", "content": system_prompt},
        {'role': 'user', 'content': "请帮我把香蕉放到白色篮子里"},
        rq1,
        aw1,
        rq2,
        aw2,
        rq3,
        aw3,
    ]


messages5 = [
        {"role": "system", "content": system_prompt},
        {'role': 'user', 'content': "请帮我把香蕉放到白色篮子里"},
        rq1,
        aw1,
        rq2,
        aw2,
        rq3,
        aw3,
        rq4,
        aw4,
    ]


show_chat(messages1)
show_chat(messages2)
show_chat(messages3)
show_chat(messages4)
show_chat(messages5)