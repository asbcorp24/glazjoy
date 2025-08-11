import cv2
import numpy as np
import mediapipe as mp
import time
from collections import deque

# --- Эмулятор геймпада ---
try:
    import vgamepad as vg
    GAMEPAD = vg.VX360Gamepad()
    HAS_GAMEPAD = True
except Exception as e:
    print("Не удалось инициализировать py-vgamepad. Проверьте ViGEmBus и установку py-vgamepad.")
    print(e)
    HAS_GAMEPAD = False

# --- MediaPipe ---
mp_face_mesh = mp.solutions.face_mesh

# Индексы глаз и радужки (iris) в FaceMesh при refine_landmarks=True
LEFT_EYE_LANDMARKS  = [33, 133, 159, 145, 160, 144, 161, 246]  # грубая рамка левого глаза
RIGHT_EYE_LANDMARKS = [362, 263, 386, 374, 385, 380, 373, 466]  # грубая рамка правого глаза
LEFT_IRIS_IDX  = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]

# Параметры осей геймпада
AXIS_MIN, AXIS_MAX = -32768, 32767

# Настройки фильтрации/управления
EMA_ALPHA = 0.25            # сглаживание (0..1), больше = быстрее
DEADZONE = 0.08             # мёртвая зона по нормализованным dx/dy
GAIN_X, GAIN_Y = 1.6, 1.8   # чувствительность по X/Y
LIMIT = 0.95                # ограничение амплитуды
BLINK_EAR_THR = 0.19        # порог моргания (Eye Aspect Ratio)
BLINK_MIN_TIME = 0.12       # минимальная длительность моргания, сек (чтобы не было ложных)

# Калибровка (сместить ноль, если камера слегка не по центру)
OFFSET_X, OFFSET_Y = 0.0, 0.0

# Хелперы
def norm(v, lo, hi):
    v = max(lo, min(hi, v))
    return v

def eye_bbox(landmarks, idxs):
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in idxs])
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    center = (min_xy + max_xy) / 2.0
    size = (max_xy - min_xy)
    return center, size

def iris_center(landmarks, idxs):
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in idxs])
    return pts.mean(axis=0)

def eye_aspect_ratio(landmarks, eye_idx):
    # EAR по 6 точкам можно делать точнее, здесь приблизительно по верх/низ + уголки
    # для левого глаза: используем (159-145) вертикаль, (33-133) горизонталь
    # для правого глаза: (386-374) вертикаль, (362-263) горизонталь
    if eye_idx == 'L':
        v1 = np.array([landmarks[159].x, landmarks[159].y])
        v2 = np.array([landmarks[145].x, landmarks[145].y])
        h1 = np.array([landmarks[33].x, landmarks[33].y])
        h2 = np.array([landmarks[133].x, landmarks[133].y])
    else:
        v1 = np.array([landmarks[386].x, landmarks[386].y])
        v2 = np.array([landmarks[374].x, landmarks[374].y])
        h1 = np.array([landmarks[362].x, landmarks[362].y])
        h2 = np.array([landmarks[263].x, landmarks[263].y])
    vert = np.linalg.norm(v1 - v2)
    horiz = np.linalg.norm(h1 - h2)
    if horiz < 1e-6:
        return 0.0
    return vert / horiz

def to_gamepad_axis(x):
    # [-1..1] -> [AXIS_MIN..AXIS_MAX]
    val = int(AXIS_MIN + (x + 1.0) * (AXIS_MAX - AXIS_MIN) / 2.0)
    return norm(val, AXIS_MIN, AXIS_MAX)

def smooth(prev, cur, alpha=EMA_ALPHA):
    return prev * (1 - alpha) + cur * alpha

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Камера не найдена")
        return

    # Сглаженные значения
    sx, sy = 0.0, 0.0

    # Детектор морганий
    blink_active = False
    blink_start = None
    last_button_time = 0.0

    # Очереди для показа в UI
    hist = deque(maxlen=12)

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,  # важно для точек радужки
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        print("Горячие клавиши: 'c' — калибровка нуля, 'q' — выход")
        global OFFSET_X, OFFSET_Y

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            h, w = frame.shape[:2]
            lx = ly = rx = ry = None
            dx_norm = dy_norm = 0.0
            earL = earR = 0.0

            if res.multi_face_landmarks:
                face = res.multi_face_landmarks[0].landmark

                # Центры глаз и зрачков
                l_center, l_size = eye_bbox(face, LEFT_EYE_LANDMARKS)
                r_center, r_size = eye_bbox(face, RIGHT_EYE_LANDMARKS)
                l_iris = iris_center(face, LEFT_IRIS_IDX)
                r_iris = iris_center(face, RIGHT_IRIS_IDX)

                # Норм. смещение зрачка относительно центра глазной рамки
                # делим на размер глаза, чтобы масштабировалось одинаково
                l_dx = (l_iris[0] - l_center[0]) / max(l_size[0], 1e-6)
                l_dy = (l_iris[1] - l_center[1]) / max(l_size[1], 1e-6)
                r_dx = (r_iris[0] - r_center[0]) / max(r_size[0], 1e-6)
                r_dy = (r_iris[1] - r_center[1]) / max(r_size[1], 1e-6)

                # Среднее по двум глазам
                dx = (l_dx + r_dx) / 2.0
                dy = (l_dy + r_dy) / 2.0

                # Инвертируем ось Y (вверх -> отрицательная)
                dx_norm = float(dx) * GAIN_X - OFFSET_X
                dy_norm = float(dy) * GAIN_Y - OFFSET_Y
                dx_norm = np.clip(dx_norm, -LIMIT, LIMIT)
                dy_norm = np.clip(dy_norm, -LIMIT, LIMIT)

                # Мёртвая зона
                if abs(dx_norm) < DEADZONE: dx_norm = 0.0
                if abs(dy_norm) < DEADZONE: dy_norm = 0.0

                # Сглаживание
                nonlocal_sx = smooth.__defaults__
                sx = smooth(sx, dx_norm, EMA_ALPHA)
                sy = smooth(sy, dy_norm, EMA_ALPHA)

                # EAR для моргания
                earL = eye_aspect_ratio(face, 'L')
                earR = eye_aspect_ratio(face, 'R')
                ear = (earL + earR) / 2.0

                now = time.time()
                if ear < BLINK_EAR_THR:
                    if not blink_active:
                        blink_active = True
                        blink_start = now
                else:
                    if blink_active:
                        duration = now - (blink_start or now)
                        blink_active = False
                        if duration >= BLINK_MIN_TIME and HAS_GAMEPAD and (now - last_button_time) > 0.25:
                            # Нажать A
                            GAMEPAD.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                            GAMEPAD.update()
                            time.sleep(0.05)
                            GAMEPAD.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                            GAMEPAD.update()
                            last_button_time = now

                # В геймпад
                if HAS_GAMEPAD:
                    lx_val = to_gamepad_axis(np.clip(sx, -1.0, 1.0))
                    ly_val = to_gamepad_axis(np.clip(-sy, -1.0, 1.0))  # инвертируем для gamepad Y
                    GAMEPAD.left_joystick(x_value=lx_val, y_value=ly_val)
                    GAMEPAD.update()

                # Визуализация
                # рамка + точки
                for i in LEFT_IRIS_IDX + RIGHT_IRIS_IDX:
                    px, py = int(face[i].x * w), int(face[i].y * h)
                    cv2.circle(frame, (px, py), 2, (0, 255, 0), -1)

                # Отрисовать вектор взгляда
                cx, cy = int(w * (l_center[0] + r_center[0]) / 2.0), int(h * (l_center[1] + r_center[1]) / 2.0)
                cv2.arrowedLine(
                    frame,
                    (cx, cy),
                    (int(cx + 200 * sx), int(cy + 200 * sy)),
                    (255, 255, 0), 2, tipLength=0.25
                )

                hist.append((sx, sy, ear))

            # HUD
            text = f"sx={sx:+.2f} sy={sy:+.2f}  EAR={((earL+earR)/2):.2f}  GP={'OK' if HAS_GAMEPAD else 'OFF'}"
            cv2.putText(frame, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(frame, "c: calibrate center, q: quit", (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

            cv2.imshow("Gaze -> Virtual Gamepad (LX/LY)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Калибровка: считаем текущие sx/sy нулём
                OFFSET_X += sx
                OFFSET_Y += sy
                print(f"Калибровка: OFFSET_X={OFFSET_X:.2f}, OFFSET_Y={OFFSET_Y:.2f}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
