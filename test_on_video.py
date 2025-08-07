"""
Smart Parking Detection System
Author: Your Name
Description: Real-time parking space detection using YOLOv8 segmentation
"""

import cv2
from ultralytics import YOLO
import numpy as np

# Configuration Parameters
CONFIG = {
    'model_path': "runs/segment/yolov8_parking_seg/weights/best.pt",
    'video_path': "1060193384-preview.mp4",  # Update this path
    'output_path': "output.mp4",
    
    # Detection thresholds
    'car_confidence': 0.5,
    'slot_confidence': 0.4,
    'min_car_area': 800,
    'min_slot_area': 1500,
    
    # NMS thresholds
    'car_nms_threshold': 0.4,
    'slot_nms_threshold': 0.3,
    'occupancy_threshold': 0.2,
    
    # Stabilization
    'max_history_slots': 3,
    'max_history_cars': 2,
}

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interWidth = max(0, xB - xA)
    interHeight = max(0, yB - yA)
    interArea = interWidth * interHeight

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    unionArea = areaA + areaB - interArea

    return interArea / unionArea if unionArea != 0 else 0

def remove_overlapping_boxes(boxes, iou_threshold=0.5):
    """Remove overlapping boxes using simple NMS"""
    if len(boxes) == 0:
        return boxes
    
    # Calculate areas for all boxes
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes]
    
    # Sort boxes by area (keep larger boxes)
    sorted_indices = sorted(range(len(boxes)), key=lambda i: areas[i], reverse=True)
    
    keep = []
    while sorted_indices:
        current = sorted_indices.pop(0)
        keep.append(boxes[current])
        
        # Remove boxes that overlap significantly with current box
        sorted_indices = [i for i in sorted_indices 
                         if iou(boxes[current], boxes[i]) < iou_threshold]
    
    return keep
    
def stabilize_boxes(current_boxes, previous_boxes_history, max_history=3):
    """Stabilize box positions using temporal averaging"""
    if len(previous_boxes_history) == 0:
        previous_boxes_history.append(current_boxes)
        return current_boxes, previous_boxes_history
    
    # Add current boxes to history
    previous_boxes_history.append(current_boxes)
    
    # Keep only recent history
    if len(previous_boxes_history) > max_history:
        previous_boxes_history.pop(0)
    
    # If we don't have enough history, return current boxes
    if len(previous_boxes_history) < 2:
        return current_boxes, previous_boxes_history
    
    stabilized_boxes = []
    
    for current_box in current_boxes:
        # Find the best matching box from previous frames
        best_matches = []
        
        for prev_frame_boxes in previous_boxes_history[:-1]:  # Exclude current frame
            best_match = None
            best_iou = 0
            
            for prev_box in prev_frame_boxes:
                overlap = iou(current_box, prev_box)
                if overlap > best_iou and overlap > 0.5:  # Threshold for matching
                    best_iou = overlap
                    best_match = prev_box
            
            if best_match:
                best_matches.append(best_match)
        
        # Average the positions if we have matches
        if best_matches:
            all_boxes = best_matches + [current_box]
            avg_x1 = int(np.mean([box[0] for box in all_boxes]))
            avg_y1 = int(np.mean([box[1] for box in all_boxes]))
            avg_x2 = int(np.mean([box[2] for box in all_boxes]))
            avg_y2 = int(np.mean([box[3] for box in all_boxes]))
            stabilized_boxes.append((avg_x1, avg_y1, avg_x2, avg_y2))
        else:
            stabilized_boxes.append(current_box)
    
    return stabilized_boxes, previous_boxes_history

def main():
    """Main function to run the parking detection system"""
    # Global variables for box stabilization
    global previous_slots_history, previous_cars_history
    previous_slots_history = []
    previous_cars_history = []

    # Load model
    model = YOLO(CONFIG['model_path'])

    # Load input video
    cap = cv2.VideoCapture(CONFIG['video_path'])

    # Get original video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video loaded: {CONFIG['video_path']}")
    print(f"Resolution: {width}x{height}, FPS: {fps}")

    # Define video writer to save output
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(CONFIG['output_path'], fourcc, fps, (width, height))

    print("Starting detection... Press ESC to quit")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)[0]

        car_boxes, slot_boxes = [], []

        for box in results.boxes:
            cls_id = int(box.cls)
            confidence = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Filter by confidence and area
            box_area = (x2 - x1) * (y2 - y1)
            
            if results.names[cls_id] == 'car':
                if confidence > CONFIG['car_confidence'] and box_area > CONFIG['min_car_area']:
                    car_boxes.append((x1, y1, x2, y2))
            elif results.names[cls_id] == 'slot':
                if confidence > CONFIG['slot_confidence'] and box_area > CONFIG['min_slot_area']:
                    slot_boxes.append((x1, y1, x2, y2))

        # Apply Non-Maximum Suppression to remove overlapping boxes
        car_boxes = remove_overlapping_boxes(car_boxes, iou_threshold=CONFIG['car_nms_threshold'])
        slot_boxes = remove_overlapping_boxes(slot_boxes, iou_threshold=CONFIG['slot_nms_threshold'])
        
        # Apply temporal stabilization to reduce flickering
        slot_boxes, previous_slots_history = stabilize_boxes(slot_boxes, previous_slots_history, max_history=CONFIG['max_history_slots'])
        car_boxes, previous_cars_history = stabilize_boxes(car_boxes, previous_cars_history, max_history=CONFIG['max_history_cars'])

        occupied = 0
        free = 0
        for slot in slot_boxes:
            is_occupied = any(iou(slot, car) > CONFIG['occupancy_threshold'] for car in car_boxes)
            if is_occupied:
                occupied += 1
                color = (0, 0, 255)  # Red = occupied
            else:
                free += 1
                color = (0, 255, 0)  # Green = free
            cv2.rectangle(frame, (slot[0], slot[1]), (slot[2], slot[3]), color, 2)

        total_slots = len(slot_boxes)
        cv2.putText(frame, f"Occupied: {occupied}/{total_slots}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(frame, f"Free: {free}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        cv2.imshow("Smart Parking Detection", frame)
        out.write(frame)

        if cv2.waitKey(1) == 27:  # ESC to quit
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Detection complete! Output saved as: {CONFIG['output_path']}")

if __name__ == "__main__":
    main()
