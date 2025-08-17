from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO
from types import SimpleNamespace
import json
import mediapipe as mp
import cv2
import numpy as np
from collections import deque
import torch
from mediapipe.python.solutions.pose import PoseLandmark


class PersonTracking:
    def __init__(self, yolo_model_path:str = "models/yolo_detector.pt"):
        self.trajectories = {}
        self.detector = YOLO(yolo_model_path)
        self.tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.detector.to(device)

    def render(self, frame, detect=True):
        if detect:
            results = self.detector.predict(
                frame,
                imgsz=384,
                conf=0.5,
                iou=0.5,
                verbose=False
            )[0]
        
            detected = self._convert_output(results)
        else:
            detected = []
        tracks = self.tracker.update_tracks(detected, frame=frame)
        output = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            cls_name = track.det_class

            if track_id not in self.trajectories:
                self.trajectories[track_id] = []
            self.trajectories[track_id].append(((x1 + x2)//2, (y1 + y2)//2))

            track = SimpleNamespace(
                track_id=track_id,
                cls_name=cls_name,
                box=SimpleNamespace(
                    x1=x1,
                    x2=x2,
                    y1=y1,
                    y2=y2
                )
            )
            output.append(track)

        return output


    def save_trajectories(self, filename="trajectories.json"):
        with open(filename, "w") as f:
            json.dump(self.trajectories, f)

    def _convert_output(self, results):
        "Convert YOLO Output to DeepSort"
        detected = []
        for box in results.boxes:
            cls = int(box.cls.item()) # getting classes that detected
            if self.detector.names[cls] != "person": # skip, if there's no person detected
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            w, h = x2 - x1, y2 - y1
            conf = float(box.conf[0].item())

            detected.append(([x1, y1, w, h], conf, "person"))

        return detected
class ConcentrationRois:
    def __init__(self, tracks, rois, n_init:int=15):
        """
        a example of rois:
        rois = {
            "place1": (100, 50, 300, 200),  # x1, y1, x2, y2
            "place2": (400, 300, 600, 450),
        }
        """
        self.tracked_people = tracks
        self.rois = rois
        self.n_init = n_init

        self.counts = {region: 0 for region in rois}
        self.stay_confirm = {region: {} for region in rois}

    def calculate(self):
        for person in self.tracked_people:
            track_id = person.track_id
            x_center = (person.box.x1 + person.box.x2) // 2
            y_center = (person.box.y1 + person.box.y2) // 2

            for region, (x1, y1, x2, y2) in self.rois.items():
                if x1 <= x_center <= x2 and y1 <= y_center <= y2:
                    if self._confirm_stay(region, track_id):
                        self.counts[region] += 1

        return self.counts

    def _confirm_stay(self, region, track_id) -> bool:
        if track_id not in self.stay_confirm[region]: 
            self.stay_confirm[region][track_id] = 0

        self.stay_confirm[region][track_id] += 1

        if self.stay_confirm[region][track_id] == self.n_init:
            return True
        else:
            return False
        
class analyze_trajectories:
    def __init__(self, trajectories, shape=(720, 1280)):
        self.trajectories = trajectories
        self.shape = shape

    def analyze(self, plan_image=None):
        output = self.generate_heatmap()
        if plan_image is not None:
            output = self.overlay_on_plan(output, plan_image)
        return output

    def generate_heatmap(self):
        heatmap = np.zeros(self.shape, dtype=np.uint16)

        for points in self.trajectories.values():
            for x, y in points:
                if 0 <= x < self.shape[1] and 0 <= y < self.shape[0]:
                    heatmap[y, x] += 1

        # normalize to 0-255
        heatmap = np.clip(heatmap, 0, 255).astype(np.uint8)
        heatmap = cv2.GaussianBlur(heatmap, (0,0), 3)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        return heatmap_colored

    def overlay_on_plan(self, heatmap, plan):
        return cv2.addWeighted(plan, 0.6, heatmap, 0.4, 0)

    def save(self, result, output_path):
        cv2.imwrite(output_path, result)

class DetectPose:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
        )

    def render(
        self,
        frame,
        tracks,
        padding=0.1,
        draw=True,
        draw_box=True,
        pose=None,
    ):
        all_landmarks_in_frame = {} 

        if not tracks:
            return frame, all_landmarks_in_frame

        for track in tracks:
            track_id = track.track_id
            
            # Crop کردن فریم برای فقط آن شخص
            pad_x = int(padding * (track.box.x2 - track.box.x1))
            pad_y = int(padding * (track.box.y2 - track.box.y1))
            x1p = max(0, track.box.x1 - pad_x)
            y1p = max(0, track.box.y1 - pad_y)
            x2p = min(frame.shape[1], track.box.x2 + pad_x)
            y2p = min(frame.shape[0], track.box.y2 + pad_y)

            if x2p <= x1p or y2p <= y1p:
                continue
            
            person_frame = frame[y1p:y2p, x1p:x2p]
            
            pose_landmarks = self.detect_person(person_frame)
            
            if pose_landmarks:
                all_landmarks_in_frame[track_id] = pose_landmarks

                if draw:
                    self.draw(person_frame, pose_landmarks, track if draw_box else None, pose)
                
                frame[y1p:y2p, x1p:x2p] = person_frame

        return frame, all_landmarks_in_frame


    def detect_person(self, person_frame):
        person_frame = cv2.cvtColor(person_frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(person_frame)

        if result.pose_landmarks:
            return result.pose_landmarks
        return None

    def draw(self, person_frame, pose_landmarks, track=None, pose=None):
        if not pose:
            pose = self.mp_pose.POSE_CONNECTIONS

        self.mp_drawing.draw_landmarks(
            person_frame, pose_landmarks, pose
        )

        if track:
            track_id = track.track_id
            cv2.putText(person_frame, f"ID {track_id}", (track.box.x1, track.box.y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.rectangle(person_frame, (track.box.x1, track.box.y1), (track.box.x2, track.box.y2), (0, 255, 0), 2)

        return person_frame
    

class PoseBehaviorAnalyzer:
    def __init__(self, history_size=30):
        # Initialize the pose history with a fixed maximum size
        self.pose_history = deque(maxlen=history_size)

    def update(self, mp_landmarks):
        if mp_landmarks is None:
            return
        pose_dict = {}
        # visibility-safe extract
        for landmark in PoseLandmark:
            try:
                lm = mp_landmarks.landmark[landmark.value]
                pose_dict[landmark.name] = [lm.x, lm.y, lm.visibility]
            except IndexError:
                continue

        # بساز MID_HIP از چپ/راست
        if 'LEFT_HIP' in pose_dict and 'RIGHT_HIP' in pose_dict:
            lx, ly, lv = pose_dict['LEFT_HIP']
            rx, ry, rv = pose_dict['RIGHT_HIP']
            pose_dict['MID_HIP'] = [(lx+rx)/2, (ly+ry)/2, min(lv, rv)]

        self.pose_history.append(pose_dict)

    def _pt(self, pose, name, min_vis=0.5):
        p = pose.get(name)
        if not p: return None
        x, y, v = p if len(p)==3 else (*p, 1.0)
        return [x, y] if v >= min_vis else None

    def get_current_behavior_name(self):
        if self.is_static():
            return "Static"
        if self.is_bending():
            return "Bending"
        if self.is_sitting():
            return "Sitting"
        if self.is_reaching_left():
            return "Reaching Left"
        if self.is_reaching_right():
            return "Reaching Right"
        return "Moving"

    def angle_between(self, a, b, c):
        # Compute the angle (in degrees) between three points: a-b-c
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba = a - b
        bc = c - b
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba == 0 or norm_bc == 0:
            return 0.0
        cos_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

    def is_static(self, threshold=0.01, min_vis=0.5):
        if len(self.pose_history) < 3:
            return False
        hips = []
        for pose in self.pose_history:
            p = self._pt(pose, 'MID_HIP', min_vis)
            if p is not None:
                hips.append(p)
        if len(hips) < 3:
            return False
        dists = [np.linalg.norm(np.array(hips[i]) - np.array(hips[i-1])) for i in range(1, len(hips))]
        return np.median(dists) < threshold

    def is_bending(self, threshold_angle=150, min_shoulder_above_hip=0.02, min_vis=0.5, win=5):
        if not self.pose_history:
            return False
        # majority vote روی چند فریم آخر
        recent = list(self.pose_history)[-win:]
        votes = 0
        for pose in recent:
            sh = self._pt(pose, 'LEFT_SHOULDER', min_vis)
            hp = self._pt(pose, 'LEFT_HIP', min_vis)
            kn = self._pt(pose, 'LEFT_KNEE', min_vis)
            if not (sh and hp and kn): 
                continue
            angle = self.angle_between(sh, hp, kn)  # ~180 ایستاده، کمتر → خم
            # شانه باید بالاتر از لگن باشد (y کوچک‌تر)
            shoulder_above = sh[1] + min_shoulder_above_hip < hp[1]
            if angle < threshold_angle and shoulder_above:
                votes += 1
        return votes >= max(2, win//2)

    def is_sitting(self, threshold_angle=90, hip_below_knee=True):
        # Detect sitting if both legs are bent and hips are lower than knees
        if not self.pose_history:
            return False
        pose = self.pose_history[-1]
        try:
            lh = pose['LEFT_HIP']
            lk = pose['LEFT_KNEE']
            la = pose['LEFT_ANKLE']
            rh = pose['RIGHT_HIP']
            rk = pose['RIGHT_KNEE']
            ra = pose['RIGHT_ANKLE']

            angle_l = self.angle_between(lh, lk, la)
            angle_r = self.angle_between(rh, rk, ra)

            hip_knee_check = (lh[1] > lk[1]) and (rh[1] > rk[1]) if hip_below_knee else True
            return angle_l < threshold_angle and angle_r < threshold_angle and hip_knee_check
        except KeyError:
            return False

    def is_reaching_hand(self, side='left', min_relative_distance=0.15):
        # Detect reaching based on horizontal distance of wrist to shoulder relative to shoulder-hip distance
        if not self.pose_history:
            return False
        pose = self.pose_history[-1]
        try:
            wrist = pose[f'{side.upper()}_WRIST']
            shoulder = pose[f'{side.upper()}_SHOULDER']
            hip = pose[f'{side.upper()}_HIP']

            shoulder_hip_dist = abs(shoulder[0] - hip[0])
            wrist_shoulder_dist = abs(wrist[0] - shoulder[0])

            return wrist_shoulder_dist > (shoulder_hip_dist + min_relative_distance)
        except KeyError:
            return False

    def is_reaching_left(self):
        return self.is_reaching_hand(side='left')

    def is_reaching_right(self):
        return self.is_reaching_hand(side='right')


