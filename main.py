import cv2
import os
import sys
import numpy as np

def main():
    # locate image next to this script
    img_path = os.path.join(os.path.dirname(__file__), "gg-goat.png")
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}", file=sys.stderr)
        return

    # preprocess for edge detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # show Canny result first
    cv2.imshow("Canny Edges", edges)
    print("Showing Canny edges. Press any key to continue to contour detection.")
    cv2.waitKey(0)
    cv2.destroyWindow("Canny Edges")

    # contour detection (compat with different OpenCV versions)
    contours_data = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours_data[0] if len(contours_data) == 2 else contours_data[1]

    # draw each contour with a random color on a blank image, then overlay on original
    contour_img = np.zeros_like(img)
    for cnt in contours:
        color = tuple(int(c) for c in np.random.randint(0, 256, size=3))
        cv2.drawContours(contour_img, [cnt], -1, color, thickness=1)

    # overlay = cv2.addWeighted(img, 0.5, contour_img, 0.5, 0)

    cv2.imshow("Colored Contours", contour_img)
    print(f"Detected {len(contours)} contours. Showing colored contours. Press any key to exit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()