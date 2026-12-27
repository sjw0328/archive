<img src="https://raw.githubusercontent.com/sjw0328/archive/main/docs/hinge-demo.svg" width="100%" alt="hinge-demo. Laptop lid angle from the webcam.">

[Korean](https://github.com/sjw0328/archive/blob/main/hinge-demo/README.ko.md)

Estimates a laptop's lid angle from the webcam (optical flow) and plays a frosted-glass transition overlay on the screen as the lid closes and opens. Windows, Python.

```
pip install opencv-python numpy PySide6
python hinge_demo.py          # webcam
python hinge_demo.py --sim    # slider only, no webcam
```

- Uses the webcam and captures the screen image locally to draw the overlay. Nothing is sent over the network.
- Angle estimates depend on lighting and camera; they may drift.
