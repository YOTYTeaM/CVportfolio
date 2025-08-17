import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import json
from collections import deque
import matplotlib.pyplot as plt
from AnalyzeClient import PersonTracking, ConcentrationRois, analyze_trajectories, DetectPose, PoseBehaviorAnalyzer

st.set_page_config(
    page_title="AI-Powered Video Analysis",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


SEG_TARGET_HEIGHT = 256
SEG_TARGET_WIDTH = 256
SEG_NUM_CLASSES = 4

SEG_COLORS_LIST = [
    (0.0, 0.0, 0.0, 1.0),    # Class 0: Black (Background)
    (1.0, 0.0, 0.0, 1.0),    # Class 1: Red
    (0.0, 1.0, 0.0, 1.0),    # Class 2: Green
    (0.0, 0.0, 1.0, 1.0)     # Class 3: Blue
]

@st.cache_resource
def load_person_tracking():
    yolo_model_path = "models/yolo_detector.pt"

    person_tracking = PersonTracking(yolo_model_path)

    return person_tracking

@st.cache_resource
def load_detect_pose():
    detect_pose = DetectPose()

    return detect_pose

def generate_grid_rois(image_width, image_height, rows, cols):
    """Generates a dictionary of ROIs based on a grid."""
    rois = {}
    cell_width = image_width // cols
    cell_height = image_height // rows
    
    for r in range(rows):
        for c in range(cols):
            x1 = c * cell_width
            y1 = r * cell_height
            x2 = x1 + cell_width
            y2 = y1 + cell_height
            rois[f"Grid_R{r+1}C{c+1}"] = [x1, y1, x2, y2]
    return rois

# load modules
person_tracking = load_person_tracking()
detect_pose = load_detect_pose()

st.title("Analyze Client AI - Computer Vision")
st.write("This application provides real-time person tracking, pose behavior analysis, heatmap visualization of trajectories, and concentration analysis within automatically generated grid-based Regions of Interest (ROIs).")

st.sidebar.header("Setting")

st.sidebar.subheader("Rios")
st.sidebar.write("generate RIOS")
grid_rows = st.sidebar.number_input("Row: ", min_value=1, value=3, key="grid_rows")
grid_cols = st.sidebar.number_input("Column: ", min_value=1, value=3, key="grid_cols")

if 'video_width' not in st.session_state or 'video_height' not in st.session_state:
    st.session_state.video_width = 1280
    st.session_state.video_height = 720

ROIS = generate_grid_rois(st.session_state.video_width, st.session_state.video_height, grid_rows, grid_cols)
st.sidebar.info(f"Grid {grid_rows}x{grid_cols} ROIs will be generated based on video dimensions.")

st.sidebar.number_input("Frames to confirm stay in ROI (n_init):", min_value=1, value=15, key="roi_n_init")

st.header("Upload Video")
video_file = st.file_uploader("video", type=["mp4", "mov", "avi"], key="video_uploader")

if "processed_data" not in st.session_state:
    st.session_state.processed_data = None
if "video_path" not in st.session_state:
    st.session_state.video_path = None
if "video_path_real" not in st.session_state:
    st.session_state.video_path_real = None
if "total_frames" not in st.session_state:
    st.session_state.total_frames = 0
if "frame_width" not in st.session_state:
    st.session_state.frame_width = 0
if "frame_height" not in st.session_state:
    st.session_state.frame_height = 0
if "ROIS" not in st.session_state:
    st.session_state.ROIS = ROIS


if video_file is not None and st.session_state.video_path != video_file.name:
    st.session_state.processed_data = None
    st.session_state.video_path = video_file.name
    temp_video_path = f"temp_uploaded_video.{video_file.name.split('.')[-1]}"
    with open(temp_video_path, "wb") as f:
        f.write(video_file.read())
    st.session_state.video_path_real = temp_video_path
    st.success(f"the {video_file.name} uploaded successfully.")

if st.session_state.video_path_real:
    if st.button("Start Analyze", key="start_analyze_button", disabled=st.session_state.processed_data is not None):
        pose_behavior_analyzers = {}
        
        cap = cv2.VideoCapture(st.session_state.video_path_real)
        if not cap.isOpened():
            st.error("Error: Could not open video file.")
            st.stop()

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        st.session_state.frame_width = frame_width
        st.session_state.frame_height = frame_height
        st.session_state.total_frames = total_frames

        ROIS = generate_grid_rois(st.session_state.frame_width, st.session_state.frame_height, grid_rows, grid_cols)
        st.session_state.ROIS = ROIS
        st.sidebar.info(f"Grid ROIs updated to video dimensions: {frame_width}x{frame_height}.")

        st.info(f"Video Dimensions: {frame_width}x{frame_height}, FPS: {fps:.2f}, Total Frames: {total_frames}")

        processed_frames_data = [] 
        total_trajectories_for_heatmap = {}
        
        # NOTE: ConcentrationRois instance is created inside the loop for each frame to get correct counts
        # It's better to calculate the concentration once per frame and store it.
        # The ConcentrationRois class itself might need to be adjusted to track people properly.
        # We'll just display the counts per frame for now to fix the original issue.

        progress_bar = st.progress(0)
        progress_text = st.empty()

        with st.spinner("Processing video... (This might take a while)"):
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                progress = min(1.0, frame_count / total_frames)
                progress_bar.progress(progress)
                progress_text.text(f"Processing frame {frame_count}/{total_frames}...")

                frame = cv2.resize(frame, (360, 360))
                current_tracks = person_tracking.render(frame)
                
                # --- پردازش و ذخیره سازی داده‌ها برای هر فریم ---
                # Calculating ROI counts for the current frame
                current_roi_counts = {region: 0 for region in ROIS}
                for track in current_tracks:
                    x_center = (track.box.x1 + track.box.x2) // 2
                    y_center = (track.box.y1 + track.box.y2) // 2
                    for region, coords in ROIS.items():
                        x1, y1, x2, y2 = coords
                        if x1 <= x_center <= x2 and y1 <= y_center <= y2:
                            current_roi_counts[region] += 1
                
                all_landmarks_in_frame = {}
                for track in current_tracks:
                    if track.track_id not in pose_behavior_analyzers:
                        pose_behavior_analyzers[track.track_id] = PoseBehaviorAnalyzer()

                    frame_with_pose, all_landmarks_in_frame_temp = detect_pose.render(frame, [track], draw=False, draw_box=False)
                    all_landmarks_in_frame.update(all_landmarks_in_frame_temp)

                    landmarks_for_this_track = all_landmarks_in_frame.get(track.track_id)
                    pose_behavior_analyzers[track.track_id].update(landmarks_for_this_track)

                    x_center = (track.box.x1 + track.box.x2) // 2
                    y_center = (track.box.y1 + track.box.y2) // 2
                    if track.track_id not in total_trajectories_for_heatmap:
                        total_trajectories_for_heatmap[track.track_id] = deque(maxlen=100)
                    total_trajectories_for_heatmap[track.track_id].append((x_center, y_center))
                
                frame_data = {
                    'frame': frame,
                    'tracks': current_tracks,
                    'roi_counts': current_roi_counts,
                    'behaviors': {
                        track_id: pose_behavior_analyzers[track_id].get_current_behavior_name()
                        for track_id in {t.track_id for t in current_tracks}
                    }
                }
                processed_frames_data.append(frame_data)
                
            cap.release()
            st.success("Video processing completed successfully!")
            progress_bar.empty()
            progress_text.empty()
            
            st.session_state.processed_data = processed_frames_data
            st.session_state.total_trajectories = total_trajectories_for_heatmap
            
if st.session_state.processed_data is not None:
    st.subheader("Processed Video Playback")
    
    frame_slider_value = st.slider("Select a frame", 1, st.session_state.total_frames, 1, key="frame_slider")
    
    selected_frame_data = st.session_state.processed_data[frame_slider_value - 1]

    display_frame = selected_frame_data['frame'].copy()
    current_tracks = selected_frame_data['tracks']
    current_roi_counts = selected_frame_data['roi_counts']
    current_behaviors = selected_frame_data['behaviors']

    for region, coords in st.session_state.ROIS.items():
        x1, y1, x2, y2 = coords
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(display_frame, region, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    for track in current_tracks:
        x1, y1, x2, y2 = track.box.x1, track.box.y1, track.box.x2, track.box.y2
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2) 

        behavior_string = current_behaviors.get(track.track_id, "Moving")
        text = f"ID: {track.track_id} ({behavior_string})"
        cv2.putText(display_frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
    display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
    st.image(display_frame_rgb, caption=f"Frame {frame_slider_value}/{st.session_state.total_frames}", use_container_width=True)

    col_behaviors_post, col_rois_post = st.columns(2)
    with col_behaviors_post:
        st.markdown("#### Current Person Behaviors")
        if current_behaviors:
            behavior_list = [f"ID {track_id}: {behavior}" for track_id, behavior in current_behaviors.items()]
            st.markdown("\n".join(behavior_list))
        else:
            st.markdown("No persons detected or behaviors identified.")
    
    with col_rois_post:
        st.markdown("#### Person Count in ROIs (Current Frame)")
        if current_roi_counts:
            roi_display_text = [f"Region '{region}': **{count}** persons" for region, count in current_roi_counts.items()]
            st.markdown("\n".join(roi_display_text))
        else:
            st.markdown("No persons in ROIs or ROIs not defined.")
    
    st.markdown("---")
    st.header("Final Analysis Summary")

    st.subheader("Heatmap of Trajectories with ROIs")
    white_background_for_heatmap = np.full((st.session_state.frame_height, st.session_state.frame_width, 3), 255, dtype=np.uint8)
    heatmap_analyzer = analyze_trajectories(st.session_state.total_trajectories, shape=(st.session_state.frame_height, st.session_state.frame_width))
    final_heatmap_image = heatmap_analyzer.analyze(plan_image=white_background_for_heatmap)
    
    if st.session_state.ROIS:
        for region, coords in st.session_state.ROIS.items():
            x1, y1, x2, y2 = coords
            cv2.rectangle(final_heatmap_image, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(final_heatmap_image, region, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    final_heatmap_image_rgb = cv2.cvtColor(final_heatmap_image, cv2.COLOR_BGR2RGB)
    st.image(final_heatmap_image_rgb, caption="Heatmap of Person Trajectories", use_container_width=True)
    
    st.success("Video processing completed successfully!")
    
    if os.path.exists(st.session_state.video_path_real):
        os.remove(st.session_state.video_path_real)
        
    st.write("---")
    st.info("Upload a new video to start another analysis.")
