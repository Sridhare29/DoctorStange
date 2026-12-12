"""Doctor Strange-style webcam magic-circle effect.

Run:
Install (Windows):
          python -m venv .venv
          .venv\\Scripts\\python -m pip install opencv-contrib-python==4.11.0.86 mediapipe==0.10.21 numpy==1.26.4
          .venv\\Scripts\\python mystic_arts.py

Controls:
    q / ESC: quit
    o: toggle palm-open filtering
"""

from mystic_arts_app.app import main


if __name__ == "__main__":
    main()