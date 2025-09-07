import cv2
import os
import numpy as np
import time

def main():
    # prompt user for image path (empty = default next to script)
    default_path = os.path.join(os.path.dirname(__file__), "gg-goat.png")
    user_input = input(f"Enter path to image [{default_path}]: ").strip()
    img_path = user_input if user_input else default_path
    # if a relative path was provided, prefer resolving it relative to the script directory
    if not os.path.isabs(img_path):
        candidate = os.path.join(os.path.dirname(__file__), img_path)
        if os.path.exists(candidate):
            img_path = candidate

    img = cv2.imread(img_path)

    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    # 1) Upscale image 3x and smooth
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    # apply Gaussian blur to smooth artifacts after upscaling
    img = cv2.GaussianBlur(img, (5, 5), 0)

    # 2) Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # optional: small blur to reduce noise before thresholding
    # gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2) Thresholding
    # We use THRESH_BINARY_INV so that dark/black areas become foreground (white) in the binary image
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)

    # 3) Connected components (blobs) on the binary image
    # connectedComponentsWithStats returns: (num_labels, labels, stats, centroids)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)

    # Filter out background (label 0) and optionally tiny components
    min_area = 20
    components = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        components.append({
            'label': int(label),
            'area': area,
            'bbox': (x, y, w, h),
            'centroid': (float(centroids[label][0]), float(centroids[label][1]))
        })

    print(f"Found {len(components)} components (excluded background and area<{min_area})")

    # 4) For each component, extract contours (one exterior + zero or more interior holes)
    component_contours = []
    # create a white canvas (no overlay) for contour-only visualization
    contours_annotated = np.full_like(img, 255)

    base_seed = 12345

    for comp in components:
        label_id = comp['label']
        # mask for this component only
        mask = (labels == label_id).astype('uint8') * 255

        # find contours with full hierarchy (we'll pick the largest contour as exterior)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            component_contours.append({'label': label_id, 'exteriors': [], 'interiors': []})
            continue

        # compute absolute area for each contour and pick the largest as exterior
        areas = [abs(cv2.contourArea(c)) for c in contours]
        max_idx = int(np.argmax(areas))
        exterior_cnt = contours[max_idx]

        # ensure exterior has sufficient points
        if exterior_cnt.ndim == 2 and exterior_cnt.shape[0] < 3:
            # degenerate - skip
            component_contours.append({'label': label_id, 'exteriors': [], 'interiors': []})
            continue

        # collect exterior as closed list of (x,y)
        ext_pts = exterior_cnt.squeeze()
        if ext_pts.ndim == 1:
            ext_pts = np.array([ext_pts])
        ext_list = [(int(p[0]), int(p[1])) for p in ext_pts]
        if ext_list[0] != ext_list[-1]:
            ext_list.append(ext_list[0])

        # gather other contours and classify them; store with metadata for stable sorting
        interior_info = []
        for idx, cnt in enumerate(contours):
            if idx == max_idx:
                continue
            # compute centroid of this contour
            M = cv2.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                # fallback to bounding rect center
                x, y, w, h = cv2.boundingRect(cnt)
                cx = x + w // 2
                cy = y + h // 2

            # test if this centroid is inside the exterior contour
            inside = cv2.pointPolygonTest(exterior_cnt, (cx, cy), False)
            cnt_pts = cnt.squeeze()
            if cnt_pts.ndim == 1:
                cnt_pts = np.array([cnt_pts])
            cnt_list = [(int(p[0]), int(p[1])) for p in cnt_pts]
            if cnt_list and cnt_list[0] != cnt_list[-1]:
                cnt_list.append(cnt_list[0])

            # compute area for stable ordering
            area_cnt = abs(cv2.contourArea(cnt))

            # keep contours that are holes or not; we'll treat all non-primary as interiors but sort them
            interior_info.append({'contour': cnt, 'pts': cnt_list, 'area': area_cnt, 'centroid': (cx, cy), 'inside': inside > 0})

        # sort interiors deterministically: by area descending, then by centroid y then x
        interior_info.sort(key=lambda x: (-x['area'], x['centroid'][1], x['centroid'][0]))
        interior_lists = [info['pts'] for info in interior_info]

        component_contours.append({
            'label': label_id,
            'exteriors': [ext_list],
            'interiors': interior_lists
        })

        # draw contours on white canvas: exterior in green, interiors in deterministic random colors
        cv2.drawContours(contours_annotated, [exterior_cnt], -1, (0, 255, 0), 1)

        # deterministic RNG per component so colors and order are stable across runs
        rng = np.random.default_rng(base_seed + int(label_id))
        # pick colors in a mid-range (avoid near-white or near-black) so they show on white canvas
        interior_colors = [tuple(int(c) for c in rng.integers(30, 226, size=3)) for _ in range(len(interior_lists))]
        for hole, col in zip(interior_lists, interior_colors):
            # draw excluding duplicate closing point
            cv2.drawContours(contours_annotated, [np.array(hole[:-1], dtype=np.int32)], -1, col, 1)

    # 5) Create a colored visualization of labels (kept for reference)
    h, w = labels.shape
    colors = np.zeros((num_labels, 3), dtype=np.uint8)
    rng = np.random.default_rng(12345)
    if num_labels > 1:
        colors[1:] = rng.integers(0, 255, size=(num_labels - 1, 3), dtype=np.uint8)
    label_vis = colors[labels]

    # 6) Annotate original image with bounding boxes for saved components
    annotated = img.copy()
    for comp in components:
        x, y, cw, ch = comp['bbox']
        cv2.rectangle(annotated, (x, y), (x + cw, y + ch), (0, 255, 0), 1)
        cx, cy = int(comp['centroid'][0]), int(comp['centroid'][1])
        cv2.circle(annotated, (cx, cy), 2, (0, 0, 255), -1)

    # Ensure debug folder exists and write outputs
    debug_dir = os.path.join(os.path.dirname(__file__), "debug")
    os.makedirs(debug_dir, exist_ok=True)
    cv2.imwrite(os.path.join(debug_dir, "0_gray.png"), gray)
    cv2.imwrite(os.path.join(debug_dir, "1_thresh.png"), thresh)
    cv2.imwrite(os.path.join(debug_dir, "2_labels.png"), label_vis)
    cv2.imwrite(os.path.join(debug_dir, "3_annotated.png"), annotated)
    cv2.imwrite(os.path.join(debug_dir, "4_contours.png"), contours_annotated)

    try:
        import ezdxf
    except Exception:
        print("ezdxf is not installed. Install with: pip install ezdxf")
    else:
        ts = int(time.time())
        dxf_path = os.path.join(debug_dir, f"contours_{ts}.dxf")
        doc = ezdxf.new(dxfversion="R2010")
        msp = doc.modelspace()
        # create simple layers for clarity
        if 'EXTERIOR' not in doc.layers:
            doc.layers.new(name='EXTERIOR', dxfattribs={'color': 3})
        if 'INTERIOR' not in doc.layers:
            doc.layers.new(name='INTERIOR', dxfattribs={'color': 1})

        for comp in component_contours:
            # exteriors
            for ext in comp.get('exteriors', []):
                pts = ext[:-1] if len(ext) > 1 and ext[0] == ext[-1] else ext
                if len(pts) >= 2:
                    # convert to floats
                    ptsf = [(float(x), float(y)) for x, y in pts]
                    msp.add_lwpolyline(ptsf, close=True, dxfattribs={'layer': 'EXTERIOR'})

            # interiors (holes)
            for hole in comp.get('interiors', []):
                pts = hole[:-1] if len(hole) > 1 and hole[0] == hole[-1] else hole
                if len(pts) >= 2:
                    ptsf = [(float(x), float(y)) for x, y in pts]
                    msp.add_lwpolyline(ptsf, close=True, dxfattribs={'layer': 'INTERIOR'})

        doc.saveas(dxf_path)
        print(f"Saved DXF to {dxf_path}")

    # return components and their contours for possible further processing
    return components, component_contours


if __name__ == "__main__":
    main()