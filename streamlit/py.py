import requests
import cv2
import numpy as np
import base64
import threading
import sys

def non_max_suppression2(boxes, overlap_threshold):
    if len(boxes) == 0:
        return []
    boxes = boxes.astype("float")
    selected_boxes = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    indexes = np.argsort(y2)
    while len(indexes) > 0:
        last = len(indexes) - 1
        i = indexes[last]
        selected_boxes.append(i)
        xx1 = np.maximum(x1[i], x1[indexes[:last]])
        yy1 = np.maximum(y1[i], y1[indexes[:last]])
        xx2 = np.minimum(x2[i], x2[indexes[:last]])
        yy2 = np.minimum(y2[i], y2[indexes[:last]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / areas[indexes[:last]]
        indexes = np.delete(indexes, np.concatenate(([last], np.where(overlap > overlap_threshold)[0])))
    return boxes[selected_boxes].astype("int")

def to_image(image_base64):
    if image_base64.startswith('data:image'):
        image_data = base64.b64decode(image_base64.split(',')[1])
    else:
        image_data = base64.b64decode(image_base64)
    image_array = np.frombuffer(image_data, dtype=np.uint8)
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)

def to_base64(image):
    _, buffer = cv2.imencode('.png', image)
    image_base64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{image_base64}"

hosts = [
    # 'http://3868-103-3-220-132.ngrok-free.app',
    # 'https://ominous-engine-jj59jgq5rjwcqqx6-5001.app.github.dev/',
    # 'https://upgraded-space-goldfish-979w7xj967vh9755-5001.app.github.dev/'
    'https://solid-potato-v9qjp766j642vq6-5001.app.github.dev/',
    'https://potential-space-umbrella-6q4xv7997xpfr9r-5001.app.github.dev/',
    
]

def send(url, img, pos, winSizes, stepSize, downscale, threshold, lock, responses, index):
    img_base64 = to_base64(img)
    try:
        r = requests.post(url, json={
            'image': img_base64,
            'pos': pos,
            'winSizes': winSizes,
            'stepSize': stepSize,
            'downscale': downscale,
            'threshold': threshold,
        }, headers={
             "ngrok-skip-browser-warning": "69420",
        })
        with lock:
            print(f"from {url}")
            print(f"response {r.json()} {pos}")
            responses += r.json()['boxes']
    except requests.exceptions.RequestException as e:
        print(None, str(e))
        next_index = (index + 1) % len(hosts)
        if next_index != index:
            print(f"retrying {hosts[next_index]}")
            send(hosts[next_index], img, pos, winSizes, stepSize, downscale, threshold, lock, responses, next_index)
def gas(img):
    winSizes = [(44, 44)]
    stepSize = 20
    downscale = 1.1
    threshold = 0.4
    resize = (1500, 1125)
    split = 8
    pad = 30

    # img = cv2.imread(sys.argv[1])
    responses = []

    if img is not None:
        img = cv2.resize(img, resize)
        height, width = img.shape[:2]
        sub_image_width = width // split

        threads = []
        lock = threading.Lock()

        for i in range(split):
            start_x = max(i * sub_image_width - pad, 0)
            end_x = min((i + 1) * sub_image_width + pad, width)
            sub_img = img[:, start_x:end_x]

            pos = (start_x, 0)
            print(f"sending {start_x} {end_x}")
            thread = threading.Thread(target=send, args=(hosts[i % len(hosts)], sub_img, pos, winSizes, stepSize, downscale, threshold, lock, responses, i))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        print(responses)

        nms_detections = non_max_suppression2(np.array(responses), overlap_threshold=0.2)
        for (start_x, start_y, end_x, end_y) in nms_detections:
            cv2.rectangle(img, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
        return img, len(nms_detections)
        # cv2.imshow('image', img)
        # cv2.waitKey(0)
    else:
        print("Error: Image not found or failed to load.")
        return None
