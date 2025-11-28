import threading
import time
import socket
import json
import queue


def send_request(data, host='127.0.0.1', port=65444):
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect((host, port))
    try:
        serialized_data = json.dumps(data).encode('utf-8')
        data_length = len(serialized_data).to_bytes(4, byteorder='big')
        client_socket.sendall(data_length + serialized_data)
        
        # 接收响应长度头
        data_length_bytes = b''
        while len(data_length_bytes) < 4:
            chunk = client_socket.recv(4 - len(data_length_bytes))
            if not chunk:
                raise ConnectionError("Connection closed before receiving response length")
            data_length_bytes += chunk
        data_length = int.from_bytes(data_length_bytes, byteorder='big')
        
        # 接收完整响应数据
        received_data = b''
        while len(received_data) < data_length:
            chunk = client_socket.recv(min(data_length - len(received_data), 4096))
            if not chunk:
                raise ConnectionError("Incomplete response data received")
            received_data += chunk
        
        return json.loads(received_data.decode('utf-8'))
    finally:
        client_socket.close()


class RequestManager:
    def __init__(self):
        self.det_host = '127.0.0.1'
        self.det_port = 65444
        self.grasp_host = '127.0.0.1'
        self.grasp_port = 65432

    def send(self, request):
        if request["task"] == "grasp":
            return send_request(request, self.grasp_host, self.grasp_port)
        elif request["task"] == "seg" or request["task"] == "seg_open":
            return send_request(request, self.det_host, self.det_port)
        else:
            print("Invalid task:", request["task"])


class RequestProcessor(threading.Thread):
    def __init__(self, request_queue, result_queue, host='127.0.0.1', port=65444):
        super().__init__()
        self.request_queue = request_queue
        self.result_queue = result_queue
        self.host = host
        self.port = port
        self.running = True
        self.pending_tasks = 0  # 跟踪正在处理的任务数量
        self.task_lock = threading.Lock()  # 用于保护 pending_tasks 的锁

    def run(self):
        while self.running:
            try:
                # 从队列中获取请求数据
                task = self.request_queue.get(timeout=1)  # 超时1秒检查是否需要退出
                if task is None:  # 如果收到 None，表示停止信号
                    break

                with self.task_lock:
                    self.pending_tasks += 1  # 增加任务计数

                request_id, request_data = task
                response = send_request(request_data, self.host, self.port)


                # 将结果放入结果队列
                self.result_queue.put((request_id, response))

                with self.task_lock:
                    self.pending_tasks -= 1  # 减少任务计数

            except queue.Empty:
                continue

    def stop(self):
        self.running = False

    def wait_for_completion(self):
        """等待所有任务完成"""
        while True:
            with self.task_lock:
                if self.pending_tasks == 0:
                    break
            time.sleep(0.1)  # 等待一段时间再检查