# Smart Parking Detection System

A real-time parking space detection system using YOLOv8 segmentation to identify and monitor parking spaces in video feeds.

## Features

- Real-time parking space detection
- Car detection and tracking
- Occupancy status monitoring (free/occupied)
- Video processing with output generation
- Temporal stabilization to reduce detection flickering
- Non-Maximum Suppression for better accuracy

## Requirements

- Python 3.8+
- OpenCV
- Ultralytics YOLOv8
- NumPy

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/smart-parking-detection.git
cd smart-parking-detection
```

2. Create a virtual environment:
```bash
python -m venv parking-env
```

3. Activate the virtual environment:
- Windows: `parking-env\Scripts\activate`
- macOS/Linux: `source parking-env/bin/activate`

4. Install required packages:
```bash
pip install ultralytics opencv-python numpy
```

## Usage

### Training the Model

1. Prepare your dataset with parking slot and car annotations
2. Update the `data.yaml` file with your dataset paths
3. Run the training script:
```bash
python train_yolo.py
```

### Testing on Video

1. Place your trained model in `runs/segment/yolov8_parking_seg/weights/best.pt`
2. Update the video path in `test_on_video.py`
3. Run the detection:
```bash
python test_on_video.py
```

## Configuration

The system can be configured through the `CONFIG` dictionary in `test_on_video.py`:

- `car_confidence`: Confidence threshold for car detection (default: 0.5)
- `slot_confidence`: Confidence threshold for parking slot detection (default: 0.4)
- `min_car_area`: Minimum area for car detection (default: 800)
- `min_slot_area`: Minimum area for parking slot detection (default: 1500)
- `occupancy_threshold`: IoU threshold for determining slot occupancy (default: 0.2)

## Project Structure

```
├── test_on_video.py          # Main detection script
├── train_yolo.py             # Training script
├── data.yaml                 # Dataset configuration
├── yolov8m-seg.pt           # Pre-trained model
├── train/                    # Training images and labels
├── test/                     # Test images and labels
├── valid/                    # Validation images and labels
└── runs/                     # Training outputs and model weights
```

## Output

The system displays:
- Green rectangles for free parking spaces
- Red rectangles for occupied parking spaces
- Real-time count of occupied and free spaces
- Processed video saved as `output.mp4`

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Acknowledgments

- YOLOv8 by Ultralytics
- OpenCV community
