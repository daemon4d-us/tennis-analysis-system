# Tennis Computer Vision Analysis System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.1+-EE4C2C.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg)](https://ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.6.0+-5C3EE8.svg)](https://opencv.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.5.0+-150458.svg)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive computer vision system for tennis match analysis that uses YOLO object detection, court line detection, and player tracking to provide detailed statistics and visualization of tennis gameplay.

## 🎾 Features

- **Player Detection & Tracking**: Automatic detection and tracking of tennis players using YOLOv8
- **Ball Detection & Tracking**: Real-time tennis ball detection with trajectory interpolation
- **Court Line Detection**: Automatic tennis court keypoint detection using deep learning
- **Mini Court Visualization**: Bird's-eye view representation of player and ball positions
- **Player Statistics**: 
  - Shot speed analysis
  - Player movement speed
  - Shot count tracking
  - Average performance metrics
- **Video Processing**: Complete video analysis with annotated output

## Technology Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **PyTorch**: Deep learning framework for neural network development
- **OpenCV**: Computer vision library for image/video processing
- **YOLOv8 (Ultralytics)**: State-of-the-art object detection framework
- **NumPy**: Numerical computing and array operations

### Machine Learning & AI
- **ResNet50**: Backbone architecture for court keypoint detection
- **Custom CNN**: Tennis court keypoint detection model
- **Object Tracking**: Advanced algorithms for multi-object tracking
- **Ball Trajectory**: Interpolation and prediction algorithms

### Data Processing & Analysis
- **Pandas**: Data manipulation and statistical analysis
- **Matplotlib**: Data visualization and plotting
- **Jupyter Notebooks**: Interactive development and experimentation
- **Pickle**: Model and data serialization


## Project Structure

```
TennisComp-Vision-Analysis-System/
├── main.py                      # Main application entry point
├── requirements.txt             # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore rules
│
├── models/                     # Pre-trained models
│   ├── best.pt                # YOLO ball detection model
│   ├── keypoints_model.pth    # Court keypoints detection model
│   └── yolov8x.pt            # YOLO player detection model
│
├── inputs/                     # Input video files
├── output_videos/             # Processed output videos
├── tracker_stubs/             # Cached detection results
│
├── trackers/                  # Object tracking modules
│   ├── player_tracker.py     # Player detection and tracking
│   └── ball_tracker.py       # Ball detection and tracking
│
├── court_line_detector/       # Court detection module
│   └── court_line_detector.py
│
├── mini_court/                # Mini court visualization
│   └── mini_court.py
│
├── utils/                     # Utility functions
│   ├── video_utils.py        # Video I/O operations
│   ├── bbox_utils.py         # Bounding box utilities
│   ├── conversions.py        # Coordinate conversions
│   └── player_stats_drawer_utils.py  # Statistics visualization
│
├── constants/                 # Project constants
│
├── ball_analysis/             # Ball trajectory analysis notebooks
├── tennis_ball_training/      # Ball detection model training
├── key_points_training/       # Court keypoints model training
└── runs/                      # Training run outputs
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for faster processing)
- Webcam or tennis video files

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/TennisComp-Vision-Analysis-System.git
   cd TennisComp-Vision-Analysis-System
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv tennis_env
   source tennis_env/bin/activate  # On Windows: tennis_env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained models**
   - Place your trained models in the `models/` directory:
     - `best.pt` - Tennis ball detection model
     - `keypoints_model.pth` - Court line detection model
     - `yolov8x.pt` - Player detection model (automatically downloaded)
   
   > **Note**: I couldn't upload the model files that contain my models because they're large, so you can find them in my drive: [Download Models](https://drive.google.com/drive/folders/1JZTGKvdDRNcIEfYP0PF1j-uk_5uKesg6?usp=sharing)

### Usage

1. **Prepare your input video**
   - Place your tennis video in the `inputs/` folder
   - Update the `input_video_path` in `main.py` if needed

2. **Run the analysis**
   ```bash
   python main.py
   ```

3. **View results**
   - Processed video will be saved in `output_videos/`
   - Check `tracker_stubs/` for cached detection data

## Output Video & Analysis

The system generates comprehensive video analysis with multiple visualization layers:

### Features

### Output Format
```
Input: Raw tennis match footage
Output: Annotated video with all tracking and statistical overlays
Format: .avi file saved in output_videos/ directory
```

**Demo Video**:  
[![Output Demo](output_videos/output_video.gif)](output_videos/output_video.gif)

## Configuration

### Key Parameters

Edit `constants/__init__.py` for court dimensions and other parameters:

```python
# Court dimensions (modify as needed)
DOUBLE_LINE_WIDTH = 8.23  # meters
SINGLE_LINE_WIDTH = 5.18  # meters
COURT_LENGTH = 23.77      # meters
```

### Model Paths

Update model paths in `main.py`:

```python
player_tracker = PlayerTracker(model_path='models/yolov8x.pt')
ball_tracker = BallTracker(model_path='models/best.pt')
court_model_path = "models/keypoints_model.pth"
```

## 🧠 Model Training

### Ball Detection Training
Use the Jupyter notebook in `tennis_ball_training/` to train a custom ball detection model:

```bash
jupyter notebook tennis_ball_training/tennis_ball_training.ipynb
```

### Court Keypoints Training
Train court line detection using:

```bash
jupyter notebook key_points_trainng/tennis_court_Keypoints_training.ipynb
```


## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **YOLO**: For object detection capabilities
- **PyTorch**: For deep learning framework
- **OpenCV**: For computer vision operations
- **Ultralytics**: For YOLO implementation

## 📬 Contact
- **GitHub:** [SaadAbdElGhaffar](https://github.com/SaadAbdElGhaffar)  
- **LinkedIn:** [Saad Abd El-Ghaffar](https://www.linkedin.com/in/saadabdelghaffar/)  
- **Email:** [saad.abdelghaffar.ai@gmail.com](mailto:saad.abdelghaffar.ai@gmail.com)  
- **Kaggle:** [@abdocan](https://www.kaggle.com/abdocan)

⭐ **Star this repository if you found it helpful!**
