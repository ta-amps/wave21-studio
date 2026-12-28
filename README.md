# Wave 21 Studio

Check the rhythm of a short explainer while the script is still cheap to change. One JSON timeline drives a contact sheet and a silent 1920 × 1080 movie. The same shot boundaries drive both outputs.

![Three storyboard panels from the included example](examples/board.png)

## Read the cut before rendering

On macOS with Python 3.9+ and FFmpeg on the executable path:

```sh
python3 -m pip install -r requirements.txt
python3 storyboard.py sample.json shots.png
python3 storyboard.py sample.json cut.mp4 --fps 12
python3 -m unittest
```

The sample puts a hook on screen for 1.25 seconds, an isometric scene for 1.5 seconds and kinetic type for the last 1.25 seconds. At 12 fps the shots occupy 15, 18 and 15 frames. At 24 fps the same four seconds take 96 frames.

## Writing a shot

Select a filename stem from [styles](styles) and a `kind` from the [scene registry](engine/wave21.py). `t` is the start in seconds and `d` is duration. The first shot starts at zero. Each later start must match the previous end. The planner rounds **absolute end times** to frames and subtracts the preceding boundary, which avoids accumulating a separate rounding error on every shot.

A PNG preview samples the middle of each shot in up to 36 panels. A movie can run up to ten minutes. This edition includes ten styles and the drawing engine. It uses the fonts installed on macOS, so fallback type on another system can change line widths. Supply any soundtrack or narration separately during editing.
