# Setup
## Hardware
- Make sure camera module is connected to the Pi
- Open the terminal and run `cam --list` to see if the camera is recognized
- Run the command `rpicam-hello` to get a preview window of the camera feed

## Software
- Project assumes you are working from Raspberry Pi OS
- Install the following packages:
    - `sudo apt install python3-picamera2`
    - `sudo apt install python3-opencv`
- Add the ultralytics module in the following way:
    - Enter the project directory
    - Run `python3 -m venv .venv --system-site-packages`
    - Then enter the virtual environment with `source .venv/bin/activate`
    - Next run `pip install ultralytics`
    - Also install: `pip install onnxruntime numpy pillow`

# Running the Program
- After setting up camera and getting all dependencies, run the following command after entering the virtual environment: `python3 main.py`
- A window will pop up showing a video feed from the camera
    - When a face is detected, an image of a cat head is placed in front of the face
- To close the program, simply press any key on the keyboard

# Model Optimization
- To convert the model to ONNX format: `python3 convert_to_onnx.py`
- To quantize the model to INT8: `python3 quantize_to_int8.py`
- To apply deep optimizations: `python3 optimize_onnx_model.py`
