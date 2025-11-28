from flask import Flask, request, jsonify, Response, send_from_directory
import uuid
import os
import json
import time
import threading
from threading import Lock
from robot_controller import RobotOperator, ConversationManager

app = Flask(__name__, static_folder='static')
app.secret_key = os.urandom(24)  # 生产环境使用安全随机密钥

# 增强会话管理
class SessionManager:
    _cleanup_interval = 60 * 10  # 10分钟清理一次
    _session_ttl = 3600  # 1小时会话有效期

    @staticmethod
    def create_session():
        session_id = str(uuid.uuid4())
        with session_lock:
            sessions[session_id] = {
                'operator': RobotOperator(),
                'conversation': ConversationManager(RobotOperator()),
                'last_activity': time.time(),
                'created_at': time.time()
            }
        return session_id

    @staticmethod
    def get_conversation(session_id):
        with session_lock:
            session = sessions.get(session_id)
            if session:
                if time.time() - session['last_activity'] > SessionManager._session_ttl:
                    del sessions[session_id]
                    return None
                session['last_activity'] = time.time()
                return session['conversation']
            return None

    @staticmethod
    def cleanup_sessions():
        while True:
            time.sleep(SessionManager._cleanup_interval)
            with session_lock:
                now = time.time()
                expired = [
                    k for k, v in sessions.items()
                    if now - v['last_activity'] > SessionManager._session_ttl
                ]
                for k in expired:
                    del sessions[k]

# 初始化会话存储
sessions = {}
session_lock = Lock()
threading.Thread(target=SessionManager.cleanup_sessions, daemon=True).start()

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/new_session', methods=['POST'])
def new_session():
    try:
        session_id = SessionManager.create_session()
        return jsonify({
            "status": "success",
            "session_id": session_id,
            "created_at": time.time()
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/api/message', methods=['POST'])
def handle_message():
    # 验证请求格式
    if not request.is_json:
        return jsonify({"error": "Unsupported media type"}), 415
    
    data = request.get_json()
    if not data or 'session_id' not in data or 'message' not in data:
        return jsonify({"error": "Missing required parameters"}), 400

    # 获取会话
    conversation = SessionManager.get_conversation(data['session_id'])
    if not conversation:
        return jsonify({"error": "Invalid or expired session"}), 401

    # 流式响应生成器
    def event_stream():
        try:
            for event in conversation.process_conversation({
                'role': 'user',
                'content': data['message']
            }):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield 'event: end\n\n'

    return Response(
        event_stream(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive'
        }
    )

if __name__ == '__main__':

    # if not os.path.exists('static'):
    #     os.makedirs('static')
        
    
    app.run(
        port=12044,
        debug=True
    )