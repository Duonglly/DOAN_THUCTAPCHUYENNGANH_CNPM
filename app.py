# Ứng dụng phân loại thú cưng sử dụng AI và Flask
# Bao gồm nhận diện hình ảnh, chatbot tư vấn, quản lý người dùng và thống kê

import os
import uuid
import json
import base64
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from PIL import Image
from contextlib import contextmanager
from functools import wraps

import torch
import torch.nn as nn
from torchvision import transforms, models

import mysql.connector
from mysql.connector import pooling
import google.generativeai as genai
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash

# ── Config ────────────────────────────────────────────────────
# Cấu hình cho ứng dụng: tên lớp, kích thước ảnh, đường dẫn model, thiết bị, và cấu hình database

CLASS_NAMES = ['british_shorthair', 'golden_retriever', 'husky',
               'other', 'persian_cat', 'poodle']
IMG_SIZE   = 224
CHECKPOINT = 'model/best_model.pth'
IMG_MEAN   = [0.485, 0.456, 0.406]
IMG_STD    = [0.229, 0.224, 0.225]
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DB_CONFIG = {
    'host'    : '127.0.0.1',
    'port'    : 3306,
    'user'    : 'root',
    'password': '12345678',
    'database': 'pet_classifier',
    'charset' : 'utf8mb4',
}


# ── Database ──────────────────────────────────────────────────
# Quản lý kết nối database với connection pooling

db_pool = pooling.MySQLConnectionPool(pool_name='pet_pool', pool_size=5, **DB_CONFIG)

@contextmanager
def get_db():
    # Context manager để lấy kết nối database an toàn
    conn   = db_pool.get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        yield cursor
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def db_save_detection(session_id, img_path, species, confidence, top3):
    # Lưu kết quả nhận diện vào database
    now      = datetime.now()
    img_name = Path(img_path).name
    with get_db() as cur:
        cur.execute('''
            INSERT INTO detections (session_id, img_path, img_name, species, confidence, top3, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        ''', (session_id, img_path, img_name, species, confidence, json.dumps(top3), now))
        detection_id = cur.lastrowid
        cur.execute('''
            UPDATE species_stats SET
                total_count     = total_count + 1,
                avg_confidence  = (avg_confidence * total_count + %s) / (total_count + 1),
                max_confidence  = GREATEST(max_confidence, %s),
                min_confidence  = LEAST(min_confidence, %s),
                last_seen       = %s
            WHERE species = %s
        ''', (confidence, confidence, confidence, now, species))
    return detection_id


def db_save_chat(session_id, detection_id, species, role, message):
    with get_db() as cur:
        cur.execute('''
            INSERT INTO chats (session_id, detection_id, species, role, message, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
        ''', (session_id, detection_id, species, role, message, datetime.now()))


def db_save_feedback(detection_id, session_id, predicted, is_correct,
                     correct_label=None, note=None, rating=None, issues=None):
    with get_db() as cur:
        cur.execute('''
            INSERT INTO feedbacks
                (detection_id, session_id, predicted, is_correct, correct_label, note, rating, issues, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ''', (detection_id, session_id, predicted, is_correct, correct_label,
              note, rating, json.dumps(issues or []), datetime.now()))


def db_get_history(limit=50):
    with get_db() as cur:
        cur.execute('SELECT * FROM v_recent_detections LIMIT %s', (limit,))
        rows = cur.fetchall()
    for r in rows:
        r['created_at'] = str(r.get('created_at', ''))
    return rows


def db_get_stats():
    with get_db() as cur:
        cur.execute('SELECT * FROM v_detection_summary ORDER BY total_count DESC')
        rows = cur.fetchall()
    for r in rows:
        r['last_seen'] = str(r.get('last_seen', '') or '')
    return rows


def db_get_chats(session_id):
    with get_db() as cur:
        cur.execute(
            'SELECT role, message, created_at FROM chats WHERE session_id=%s ORDER BY created_at',
            (session_id,)
        )
        rows = cur.fetchall()
    for r in rows:
        r['created_at'] = str(r.get('created_at', ''))
    return rows


def db_create_user(username, password, fullname, email):
    hashed = generate_password_hash(password)
    try:
        with get_db() as cur:
            cur.execute('''
                INSERT INTO users (username, password_hash, fullname, email, created_at)
                VALUES (%s, %s, %s, %s, %s)
            ''', (username, hashed, fullname, email, datetime.now()))
        return True, None
    except mysql.connector.IntegrityError as e:
        if 'username' in str(e):
            return False, 'Tên đăng nhập đã tồn tại'
        if 'email' in str(e):
            return False, 'Email đã được sử dụng'
        return False, 'Lỗi đăng ký'


def db_get_user(username):
    with get_db() as cur:
        cur.execute('SELECT * FROM users WHERE username=%s', (username,))
        return cur.fetchone()


def db_update_last_login(username):
    with get_db() as cur:
        cur.execute('UPDATE users SET last_login=%s WHERE username=%s',
                    (datetime.now(), username))


# ── Model ─────────────────────────────────────────────────────
# Xây dựng và tải model AI cho phân loại thú cưng

def build_model(backbone, num_classes):
    # Xây dựng model dựa trên backbone được chọn
    if backbone == 'efficientnet_v2_s':
        m = models.efficientnet_v2_s(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(m.classifier[1].in_features, num_classes))
    elif backbone == 'convnext_small':
        m = models.convnext_small(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif backbone == 'efficientnet_b4':
        m = models.efficientnet_b4(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(m.classifier[1].in_features, num_classes))
    else:
        raise ValueError(f'Backbone không hỗ trợ: {backbone}')
    return m


def get_tta_transforms():
    # Tạo các biến đổi Test-Time Augmentation để cải thiện độ chính xác
    norm = [transforms.ToTensor(), transforms.Normalize(IMG_MEAN, IMG_STD)]
    return [
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.RandomHorizontalFlip(p=1.0)] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE+16, IMG_SIZE+16)),
                            transforms.CenterCrop(IMG_SIZE)] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.RandomRotation(degrees=(10, 10))] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.RandomRotation(degrees=(-10, -10))] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.GaussianBlur(kernel_size=5, sigma=1.5)] + norm),
        transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.ColorJitter(brightness=(0.5, 0.5))] + norm),
    ]


def load_model(path):
    # Tải model từ checkpoint
    ckpt     = torch.load(path, map_location=DEVICE, weights_only=False)
    backbone = ckpt.get('backbone', 'efficientnet_v2_s')
    classes  = ckpt.get('classes', CLASS_NAMES)
    m = build_model(backbone, len(classes))
    m.load_state_dict(ckpt['model_state'])
    print(f'✅ [{backbone}] val_acc={ckpt.get("val_acc",0)*100:.2f}%')
    return m.to(DEVICE).eval(), classes


try:
    MODEL, CLASSES = load_model(CHECKPOINT)
    TTA_TRANSFORMS = get_tta_transforms()
    print('✅ Model loaded OK')
except FileNotFoundError:
    MODEL, CLASSES, TTA_TRANSFORMS = None, CLASS_NAMES, []
    print(f'⚠️  Chưa có checkpoint tại "{CHECKPOINT}" — chức năng nhận diện sẽ bị tắt')


# ── Inference ─────────────────────────────────────────────────
# Thực hiện dự đoán trên hình ảnh

@torch.no_grad()
def predict(image_path):
    # Dự đoán loài thú cưng từ hình ảnh sử dụng TTA
    if MODEL is None:
        raise RuntimeError('Model chưa được load')
    img = Image.open(image_path).convert('RGB')
    logits_sum = torch.zeros(len(CLASSES)).to(DEVICE)
    for tf in TTA_TRANSFORMS:
        logits_sum += MODEL(tf(img).unsqueeze(0).to(DEVICE)).squeeze(0).softmax(dim=0)
    probs    = (logits_sum / len(TTA_TRANSFORMS)).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    species  = CLASSES[pred_idx]
    conf     = float(probs[pred_idx]) * 100
    top3     = sorted(
        [{'name': CLASSES[i], 'prob': round(float(probs[i])*100, 2)} for i in range(len(CLASSES))],
        key=lambda x: x['prob'], reverse=True
    )[:3]
    return species, conf, top3


# ── Flask app ─────────────────────────────────────────────────
# Khởi tạo ứng dụng Flask

app = Flask(__name__)
app.config.update(
    UPLOAD_FOLDER             = 'static/uploads',
    SECRET_KEY                = 'supersecretkey',
    PERMANENT_SESSION_LIFETIME= timedelta(days=7),
)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# ── Decorators ────────────────────────────────────────────────
# Các decorator để kiểm tra đăng nhập và quyền admin

def login_required(f):
    # Yêu cầu người dùng phải đăng nhập
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('username'):
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    # Yêu cầu người dùng phải là admin
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('username'):
            return redirect(url_for('login_page'))
        if not session.get('is_admin'):
            return redirect(url_for('index'))  # user thường → về trang chủ
        return f(*args, **kwargs)
    return decorated


# ── Chatbot ───────────────────────────────────────────────────
# Khởi tạo chatbot sử dụng Google Generative AI

genai.configure(api_key="AIzaSyDpexrkIlHM5wYoHIAFeJh2a0Fr89_Kaj4")
chatbot_model = genai.GenerativeModel(
    'gemini-2.5-flash',
    system_instruction=(
        'Bạn là chuyên gia thú y tài năng. '
        'Bạn có thể nhìn thấy ảnh con vật mà người dùng đã tải lên. '
        'Trả lời NGẮN GỌN, chính xác dựa trên ảnh thật và kiến thức chuyên sâu. '
        'Nếu câu hỏi liên quan đến ngoại hình (màu lông, kích thước, đặc điểm...) '
        'hãy mô tả dựa trên ảnh. Nếu không liên quan đến ảnh thì tư vấn chung.'
    ),
    generation_config={'temperature': 0.7, 'max_output_tokens': 1024},
)
with open('knowledge_base.json', 'r', encoding='utf-8') as f:
    knowledge_base = json.load(f)

conversation_cache = {}


def _encode_image(img_path):
    mime_map = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.png': 'image/png',  '.webp': 'image/webp', '.bmp': 'image/bmp'}
    mime = mime_map.get(Path(img_path).suffix.lower(), 'image/jpeg')
    with open(img_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    return b64, mime


def get_chat_session(session_id, species, img_path=None):
    # Lấy hoặc tạo phiên chat cho session
    if session_id not in conversation_cache:
        chat       = chatbot_model.start_chat(history=[])
        init_parts = []
        if img_path and os.path.exists(img_path):
            b64, mime = _encode_image(img_path)
            init_parts.append({'inline_data': {'mime_type': mime, 'data': b64}})
        init_parts.append({'text': (
            f'Đây là ảnh con vật vừa được tải lên. '
            f'Model AI nhận diện đây là giống: {species}.\n'
            f'Thông tin về giống {species}: {knowledge_base.get(species, {})}\n'
            f'Hãy ghi nhớ ảnh để trả lời câu hỏi về ngoại hình, màu sắc, đặc điểm.'
        )})
        chat.send_message(init_parts)
        conversation_cache[session_id] = {'chat': chat, 'img_path': img_path, 'species': species}
    return conversation_cache[session_id]['chat']


# ── Routes: Auth ──────────────────────────────────────────────
# Các route liên quan đến xác thực người dùng

@app.route('/login', methods=['GET', 'POST'])
def login_page():
    # Trang đăng nhập và xử lý đăng nhập
    # Nếu session cũ không có is_admin thì xóa đi, bắt đăng nhập lại
    if session.get('username') and 'is_admin' not in session:
        session.clear()
    if session.get('username'):
        return redirect(url_for('admin') if session.get('is_admin') else url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember')
        user = db_get_user(username)
        if user and check_password_hash(user['password_hash'], password):
            session.permanent   = bool(remember)
            session['username'] = username
            session['fullname'] = user.get('fullname', username)
            # Ép về int để xử lý mọi kiểu MySQL trả về (int, bytearray, None...)
            raw_admin = user.get('is_admin', 0)
            is_admin  = int(raw_admin) if raw_admin is not None else 0
            session['is_admin'] = bool(is_admin)
            print(f'[DEBUG LOGIN] username={username} | raw_is_admin={raw_admin!r} | is_admin={session["is_admin"]}')
            db_update_last_login(username)
            return redirect(url_for('admin') if session['is_admin'] else url_for('index'))
        flash('Tên đăng nhập hoặc mật khẩu không đúng', 'error')
    return render_template('login.html')


@app.route('/register', methods=['POST'])
def register():
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '')
    fullname = request.form.get('fullname', '').strip()
    email    = request.form.get('email', '').strip()
    if len(password) < 6:
        flash('Mật khẩu phải có ít nhất 6 ký tự', 'error')
        return redirect(url_for('login_page') + '?tab=register')
    ok, err = db_create_user(username, password, fullname, email)
    if ok:
        flash('Đăng ký thành công! Hãy đăng nhập.', 'success')
        return redirect(url_for('login_page'))
    flash(err, 'error')
    return redirect(url_for('login_page') + '?tab=register')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login_page'))


# ── Routes: Main app ──────────────────────────────────────────
# Các route chính của ứng dụng

@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    # Trang chủ: tải ảnh và nhận diện thú cưng
    if 'sessions' not in session:
        session['sessions'] = []
    curr_data = None

    if request.method == 'POST' and 'image' in request.files:
        file = request.files['image']
        if file.filename:
            path = os.path.join(app.config['UPLOAD_FOLDER'],
                                f"{uuid.uuid4()}{Path(file.filename).suffix}")
            file.save(path)
            species, conf, top3 = predict(path)
            session_id   = str(uuid.uuid4())
            detection_id = db_save_detection(session_id, path, species, conf, top3)
            curr_data = {
                'session_id'   : session_id,
                'detection_id' : detection_id,
                'species'      : species,
                'confidence'   : f'{conf:.2f}%',
                'top3'         : top3,
                'img_path'     : path,
                'timestamp'    : datetime.now().strftime('%H:%M:%S'),
                'chat_messages': [],
            }
            session['sessions'].insert(0, curr_data)
            session['current_session_id'] = session_id
            session.modified = True
            get_chat_session(session_id, species, img_path=path)

    if not curr_data and session.get('current_session_id'):
        curr_data = next(
            (s for s in session['sessions'] if s['session_id'] == session['current_session_id']),
            None,
        )

    return render_template('index.html', result=curr_data, sessions=session['sessions'][:15])


@app.route('/chat', methods=['POST'])
@login_required
def chat():
    # Xử lý tin nhắn chat với AI
    msg          = request.json.get('message')
    species      = request.json.get('species')
    detection_id = request.json.get('detection_id')
    img_path     = request.json.get('img_path')
    sid          = session.get('current_session_id')

    if not sid or not msg:
        return jsonify({'reply': 'Lỗi session'}), 400
    try:
        response = get_chat_session(sid, species, img_path=img_path).send_message(msg).text
        db_save_chat(sid, detection_id, species, 'user', msg)
        db_save_chat(sid, detection_id, species, 'bot',  response)
        for s in session['sessions']:
            if s['session_id'] == sid:
                s['chat_messages'] += [{'role': 'user', 'text': msg},
                                       {'role': 'bot',  'text': response}]
                session.modified = True
                break
        return jsonify({'reply': response})
    except Exception as e:
        print(f'Chat error: {e}')
        return jsonify({'reply': 'AI đang bận, thử lại sau.'}), 500


@app.route('/feedback_page')
@login_required
def feedback_page():
    curr_data = None
    sid = session.get('current_session_id')
    if sid:
        curr_data = next(
            (s for s in session.get('sessions', []) if s['session_id'] == sid), None
        )
    return render_template('feedback.html', result=curr_data)


@app.route('/feedback', methods=['POST'])
@login_required
def feedback():
    data = request.json
    try:
        db_save_feedback(
            detection_id  = data.get('detection_id'),
            session_id    = session.get('current_session_id'),
            predicted     = data.get('predicted'),
            is_correct    = data.get('is_correct', 0),
            correct_label = data.get('correct_label'),
            note          = data.get('note'),
            rating        = data.get('rating'),
            issues        = data.get('issues', []),
        )
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/restore_session/<session_id>')
@login_required
def restore_session(session_id):
    session['current_session_id'] = session_id
    session.modified = True
    target = next((s for s in session['sessions'] if s['session_id'] == session_id), None)
    if not target:
        with get_db() as cur:
            cur.execute(
                'SELECT * FROM detections WHERE session_id=%s ORDER BY created_at DESC LIMIT 1',
                (session_id,)
            )
            row = cur.fetchone()
        if row:
            target = dict(row)
            if isinstance(target.get('top3'), str):
                target['top3'] = json.loads(target['top3'])
            target['confidence']    = f"{target['confidence']:.2f}%"
            target['timestamp']     = str(target['created_at'])
            target['chat_messages'] = db_get_chats(session_id)
    return jsonify({'success': bool(target), 'session': target})


@app.route('/api/stats')
@login_required
def api_stats():
    return jsonify({'species_stats': db_get_stats(), 'recent': db_get_history(20)})


@app.route('/api/history')
@login_required
def api_history():
    limit = request.args.get('limit', 50, type=int)
    return jsonify(db_get_history(limit))


# ── Routes: Admin ─────────────────────────────────────────────
# Các route dành cho admin

@app.route('/admin')
@admin_required
def admin():
    # Trang quản trị chính
    return render_template('admin.html')


@app.route('/api/admin/kpi')
@admin_required
def api_admin_kpi():
    with get_db() as cur:
        cur.execute('SELECT COUNT(*) AS n FROM detections')
        total_detections = cur.fetchone()['n']

        cur.execute('SELECT COUNT(*) AS n FROM users')
        total_users = cur.fetchone()['n']

        cur.execute('SELECT COUNT(*) AS n FROM feedbacks')
        total_feedbacks = cur.fetchone()['n']

        cur.execute('SELECT COUNT(*) AS n FROM chats')
        total_chats = cur.fetchone()['n']

        cur.execute('SELECT SUM(is_correct) AS correct, COUNT(*) AS total FROM feedbacks')
        fb       = cur.fetchone()
        correct  = int(fb['correct'] or 0)
        fb_total = int(fb['total'] or 0)
        wrong    = fb_total - correct
        accuracy = round(correct / fb_total * 100, 1) if fb_total else 0

        cur.execute('SELECT AVG(rating) AS avg_r FROM feedbacks WHERE rating IS NOT NULL')
        avg_rating = cur.fetchone()['avg_r']

    return jsonify({
        'total_detections' : total_detections,
        'total_users'      : total_users,
        'total_feedbacks'  : total_feedbacks,
        'total_chats'      : total_chats,
        'correct_feedbacks': correct,
        'wrong_feedbacks'  : wrong,
        'accuracy_pct'     : accuracy,
        'avg_rating'       : round(float(avg_rating), 2) if avg_rating else 0,
    })


@app.route('/api/admin/detections')
@admin_required
def api_admin_detections():
    limit = request.args.get('limit', 500, type=int)
    with get_db() as cur:
        cur.execute('''
            SELECT id, session_id, img_name, species, confidence, created_at
            FROM detections
            ORDER BY created_at DESC
            LIMIT %s
        ''', (limit,))
        rows = cur.fetchall()
    for r in rows:
        r['created_at'] = str(r.get('created_at', ''))
    return jsonify(rows)


@app.route('/api/admin/feedbacks')
@admin_required
def api_admin_feedbacks():
    with get_db() as cur:
        cur.execute('''
            SELECT id, detection_id, session_id, predicted, is_correct,
                   correct_label, note, rating, issues, created_at
            FROM feedbacks
            ORDER BY created_at DESC
        ''')
        rows = cur.fetchall()
    for r in rows:
        r['created_at'] = str(r.get('created_at', ''))
        if isinstance(r.get('issues'), str):
            try:    r['issues'] = json.loads(r['issues'])
            except: r['issues'] = []
    return jsonify(rows)


@app.route('/api/admin/chats')
@admin_required
def api_admin_chats():
    limit = request.args.get('limit', 1000, type=int)
    with get_db() as cur:
        cur.execute('''
            SELECT id, session_id, species, role, message, created_at
            FROM chats
            ORDER BY created_at DESC
            LIMIT %s
        ''', (limit,))
        rows = cur.fetchall()
    for r in rows:
        r['created_at'] = str(r.get('created_at', ''))
    return jsonify(rows)


@app.route('/api/admin/users')
@admin_required
def api_admin_users():
    with get_db() as cur:
        cur.execute('''
            SELECT id, username, fullname, email, is_admin, created_at, last_login
            FROM users
            ORDER BY created_at DESC
        ''')
        rows = cur.fetchall()
    for r in rows:
        r['created_at'] = str(r.get('created_at', ''))
        r['last_login']  = str(r.get('last_login', '') or '')
    return jsonify(rows)