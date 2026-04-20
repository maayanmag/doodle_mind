#!/usr/bin/env python3
"""Camera test - quickly find a working camera."""

import cv2 as cv
import numpy as np
import time

def main():
    print("Testing cameras 0-4...")

    working = []
    for i in range(5):
        cap = cv.VideoCapture(i)
        if cap.isOpened():
            time.sleep(0.3)
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"  Camera {i}: WORKS ({w}x{h})")
                working.append((i, w, h))
            else:
                print(f"  Camera {i}: opens but no frames")
            cap.release()
        else:
            print(f"  Camera {i}: not found")

    if not working:
        print("\nNo working cameras found!")
        return

    # Use first working camera
    dev_id, w, h = working[0]
    print(f"\nUsing camera {dev_id}")

    cap = cv.VideoCapture(dev_id)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    time.sleep(0.5)

    cv.namedWindow("Camera", cv.WINDOW_NORMAL)
    print("Window open. Q=quit, S=snapshot")

    while True:
        ret, frame = cap.read()
        if ret and frame is not None:
            cv.imshow("Camera", frame)

        key = cv.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            fn = f"snapshot_{int(time.time())}.png"
            cv.imwrite(fn, frame)
            print(f"Saved: {fn}")

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
