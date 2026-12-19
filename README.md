# SmartFace

A local Flask/OpenCV face detection and recognition demo. It applies CLAHE lighting correction and bilateral denoising before face detection, then compares spatial Local Binary Pattern (LBP) histograms.

## Setup

From the `SmartFace` directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Add labeled photos to `dataset\lfw`. Use one folder per identity, such as `dataset\lfw\Person_Name\photo.jpg`. LFW directory layouts are supported. You can also enroll people in **Users**; uploaded images are saved under `dataset\lfw\user_<id>`.

Train the model:

```powershell
python train_model.py
```

Start the application:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`, enroll a person or open **Dashboard**, and allow access to the computer's camera. The default camera index is `0`; override it with `CAMERA_INDEX`. Set `FACE_MATCH_THRESHOLD` to tune the match distance (lower is stricter).

## Important limitations

This educational prototype is not a secure authentication or access-control product. A face match can be spoofed, and recognition accuracy depends on lighting, camera quality, sample images, and the distance threshold. Do not connect this demo to a physical lock or use it as the sole authorization factor. Store biometric images securely, obtain consent, and establish an appropriate retention policy before using real people's data.
