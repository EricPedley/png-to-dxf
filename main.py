import cv2
import os
import sys
import numpy as np

def nothing(x):
    pass

def main():
    # locate image next to this script
    img_path = os.path.join(os.path.dirname(__file__), "gg-goat.png")
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}", file=sys.stderr)
        return

    # create control window with sliders
    win = "Pipeline"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    # Trackbars: values are mapped to usable parameters in code
    cv2.createTrackbar("Blur (n)", win, 2, 15, nothing)            # kernel = n*2+1 -> 5 default
    cv2.createTrackbar("Canny Low", win, 50, 500, nothing)
    cv2.createTrackbar("Canny High", win, 150, 500, nothing)
    cv2.createTrackbar("ApertureSize", win, 3, 7, nothing)         # must be odd; we'll map to {3,5,7}
    cv2.createTrackbar("Morph Kernel (n)", win, 1, 15, nothing)    # kernel = n*2+1
    cv2.createTrackbar("Morph Iter", win, 1, 10, nothing)
    cv2.createTrackbar("Retrieval", win, 0, 3, nothing)            # 0:RETR_LIST,1:RETR_EXTERNAL,2:RETR_TREE,3:RETR_CCOMP
    cv2.createTrackbar("Approx (0=NONE)", win, 1, 1, nothing)     # 0 -> CHAIN_APPROX_NONE, 1 -> SIMPLE
    cv2.createTrackbar("Fill (0/1)", win, 0, 1, nothing)
    cv2.createTrackbar("Min Area", win, 5, 1000, nothing)
    cv2.createTrackbar("Thickness", win, 1, 10, nothing)

    # helper mapping for retrieval modes
    retrieval_modes = [cv2.RETR_LIST, cv2.RETR_EXTERNAL, cv2.RETR_TREE, cv2.RETR_CCOMP]

    while True:
        # read trackbar values
        blur_n = cv2.getTrackbarPos("Blur (n)", win)
        blur_k = max(1, blur_n * 2 + 1)  # odd kernel
        low = max(0, cv2.getTrackbarPos("Canny Low", win))
        high = max(low + 1, cv2.getTrackbarPos("Canny High", win))
        aperture_val = cv2.getTrackbarPos("ApertureSize", win)
        # map aperture to allowed values (3,5,7)
        if aperture_val < 3:
            aperture = 3
        elif aperture_val % 2 == 0:
            aperture = aperture_val + 1
        else:
            aperture = aperture_val
        if aperture not in (3,5,7):
            aperture = 3

        morph_n = cv2.getTrackbarPos("Morph Kernel (n)", win)
        morph_k = max(1, morph_n * 2 + 1)
        morph_iter = cv2.getTrackbarPos("Morph Iter", win)
        retrieval_idx = cv2.getTrackbarPos("Retrieval", win)
        retrieval = retrieval_modes[retrieval_idx if 0 <= retrieval_idx < len(retrieval_modes) else 0]
        approx_flag = cv2.getTrackbarPos("Approx (0=NONE)", win)
        approx = cv2.CHAIN_APPROX_NONE if approx_flag == 0 else cv2.CHAIN_APPROX_SIMPLE
        fill = cv2.getTrackbarPos("Fill (0/1)", win)
        min_area = max(0, cv2.getTrackbarPos("Min Area", win))
        thickness = max(1, cv2.getTrackbarPos("Thickness", win))

        # stages
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
        # Canny
        try:
            edges = cv2.Canny(blurred, low, high, apertureSize=aperture)
        except Exception:
            # fallback if aperture invalid
            edges = cv2.Canny(blurred, low, high)

        # Morphology to join segments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        processed = cv2.dilate(edges, kernel, iterations=morph_iter)
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel, iterations=1)

        # optionally threshold / fill
        if fill:
            # find contours on processed mask and draw filled
            proc_copy = processed.copy()
            contours_data = cv2.findContours(proc_copy, retrieval, approx)
            contours = contours_data[0] if len(contours_data) == 2 else contours_data[1]
            filled = np.zeros_like(processed)
            for cnt in contours:
                if cv2.contourArea(cnt) >= min_area:
                    cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
            proc_display = filled
        else:
            proc_display = processed

        # find contours for visualization (on proc_display)
        contours_data = cv2.findContours(proc_display.copy(), retrieval, approx)
        contours = contours_data[0] if len(contours_data) == 2 else contours_data[1]

        # draw contours with different random colors
        contour_img = np.zeros_like(img)
        np.random.seed(1234)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            color = tuple(int(c) for c in np.random.randint(0, 256, size=3))
            cv2.drawContours(contour_img, [cnt], -1, color, thickness=thickness)

        # prepare images for concatenation
        def to_bgr(x):
            if len(x.shape) == 2:
                return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
            return x

        orig_disp = img.copy()
        blur_disp = to_bgr(blurred)
        edges_disp = to_bgr(edges)
        proc_disp_bgr = to_bgr(proc_display)
        contour_disp = contour_img

        # label small captions on each pane
        def label(img, text):
            out = img.copy()
            cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
            return out

        orig_disp = label(orig_disp, "Original")
        blur_disp = label(blur_disp, f"Blur k={blur_k}")
        edges_disp = label(edges_disp, f"Canny L={low} H={high}")
        proc_disp_bgr = label(proc_disp_bgr, f"Morph k={morph_k} it={morph_iter}")
        contour_disp = label(contour_disp, f"Contours={len(contours)}")

        # ensure same height
        h = img.shape[0]
        def resize_to_h(image):
            if image.shape[0] == h:
                return image
            scale = h / image.shape[0]
            w = int(image.shape[1] * scale)
            return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)

        panes = [orig_disp, blur_disp, edges_disp, proc_disp_bgr, contour_disp]
        panes = [resize_to_h(p) for p in panes]

        # horizontally concatenate (if too wide, OpenCV window will provide scrolling/resize)
        try:
            concat = cv2.hconcat(panes)
        except Exception:
            # fallback: stack first three then last two vertically
            concat = cv2.vconcat([cv2.hconcat(panes[:3]), cv2.hconcat(panes[3:])])

        cv2.imshow(win, concat)

        key = cv2.waitKey(50) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()