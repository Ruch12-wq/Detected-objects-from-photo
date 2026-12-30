# YOLOv4-tiny model files

The config and COCO class names are from [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet).
The weights file is downloaded from the project's YOLOv4 pre-release and is ignored by Git because it is about 24 MB.

To restore the weights file after cloning, run this from the project directory in PowerShell:

```powershell
Invoke-WebRequest `
  -Uri 'https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights' `
  -OutFile 'models/yolov4-tiny.weights'
```
