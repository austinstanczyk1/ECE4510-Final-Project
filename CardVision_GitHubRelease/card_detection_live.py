import cv2
import numpy as np
import os
import glob #used to find files easily
import time

#CARD TRACKER
#This program finds playing cards in a webcam feed, reads their rank (A, 2, 3... K), tracks them even when they move or are flipped face-down, and can highlight them from lowest to highest.

#load templates
TEMPLATES_RANKS = "templates/ranks"
os.makedirs(TEMPLATES_RANKS, exist_ok=True)

def load_templates(folder):
    templates = {}
    blank = None
    for path in glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")):
        name = os.path.splitext(os.path.basename(path))[0].upper() #finding template paths
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue #workaround to avoid crashing
        if name in ["BLANK", "BACK", "FACEDOWN", "CARD_BACK"]:
            blank = img
            continue
        base = name.split("_")[0] #multiple templates exist. this makes it so it can detect any additional template so long as it is named like this: "cardvalue_mumber"
        if base not in templates:
            templates[base] = []
        templates[base].append(img)
    return templates, blank

rank_templates, blank_template = load_templates(TEMPLATES_RANKS)

#Ace is the lowest card value
RANK_ORDER = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5,
    "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "J": 11, "Q": 12, "K": 13
}

#confirms where the top left, top right, bottom left, and bottom right corners of the cards are. Needed before following steps to "unwrap" the card
def order_points(pts):
    pts = pts.reshape(4, 2).astype("float32")
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

#identify boudaries of the card
def warp_card(image, pts):
    rect = order_points(pts)
    tl, tr, br, bl = rect
    width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))

#Makes sure that the cards are read correctly if they are rotated at an awkward angle or sideways. if the card is not sideways, it will read the card as intended in the else section.
    if width > height:
        dst = np.array([[0, 0], [299, 0], [299, 199], [0, 199]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (300, 200))
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    else:
        dst = np.array([[0, 0], [199, 0], [199, 299], [0, 299]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (200, 300))

    return warped

#looks for the corner with the most black pixels/darkness, then it knows that the value exists there and to read there
def get_best_corner(warped):
    h, w = warped.shape[:2]
    corners = {
        "top_left": warped[5:65, 5:45],
        "top_right": warped[5:65, w-45:w-5],
        "bottom_right": warped[h-65:h-5, w-45:w-5],
        "bottom_left": warped[h-65:h-5, 5:45]
    }
    best = max(corners.items(),
               key=lambda x: cv2.countNonZero(cv2.inRange(cv2.cvtColor(x[1], cv2.COLOR_BGR2GRAY), 0, 110)))
    return best[0]

#orients the cards reading internally so it "sees" all cards with the value in the top left. Chatgpt suggested this function after troubleshooting cards not being read at any other angle than straight vertical.
def normalize_card_orientation(warped, corner):
    if corner == "top_right":
        return cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if corner == "bottom_right":
        return cv2.rotate(warped, cv2.ROTATE_180)
    if corner == "bottom_left":
        return cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped

#removes cards in cards- card graphics in the middle of the card were 
def remove_duplicate_cards(cards):
    cards = sorted(cards, key=cv2.contourArea, reverse=True)
    unique = []
    for card in cards:
        area1 = cv2.contourArea(card)
        is_dup = False
        for existing in unique:
            inter, _ = cv2.intersectConvexConvex(card.astype(np.float32), existing.astype(np.float32))
            if inter / min(area1, cv2.contourArea(existing)) > 0.80:
                is_dup = True
                break
        if not is_dup:
            unique.append(card)
    return unique

#looks at all values on screen and compares to the template bank, by placing every template over the corner and measuring how simmilar the overlap is. This is where the score comes from. Different scales are also tried to help in case a card is close or far to the camera compared to the regualr template
def match_template(region, templates_dict, threshold=0.50):
    if region is None or not templates_dict:
        return "?", 0.0
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if len(region.shape) == 3 else region.copy()
    gray = cv2.equalizeHist(gray)
    best_score, best_label = -1.0, "?"
    for label, tmpls in templates_dict.items():
        for tmpl in tmpls:
            for scale in [0.85, 1.0, 1.15]:
                nh = max(8, int(tmpl.shape[0] * scale))
                nw = max(8, int(tmpl.shape[1] * scale))
                if nh >= gray.shape[0] or nw >= gray.shape[1]:
                    continue
                t = cv2.equalizeHist(cv2.resize(tmpl, (nw, nh)))
                try:
                    res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
                    _, maxv, _, _ = cv2.minMaxLoc(res)
                    if maxv > best_score:
                        best_score, best_label = maxv, label
                except:
                    pass
    return (best_label, best_score) if best_score >= threshold else ("?", best_score)

#only counts spades, as I decided to only use one suit partway through
def count_spade_pips(warped):
    h, w = warped.shape[:2]
    center = warped[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(1 for c in cnts if 80 < cv2.contourArea(c) < 2400)

#identify is a card is face down. Face down is always red, which helps as the face up side is all black.
def is_face_down(warped):
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 50, 50), (12, 255, 255))
    red2 = cv2.inRange(hsv, (160, 50, 50), (180, 255, 255))
    red_ratio = cv2.countNonZero(red1 | red2) / (warped.shape[0] * warped.shape[1] + 1e-6)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    dark_ratio = cv2.countNonZero(cv2.inRange(gray, 0, 80)) / (warped.shape[0] * warped.shape[1] + 1e-6)
    return red_ratio > 0.25 and dark_ratio < 0.12

#match card to templates
def recognize_card(warped):
    h, w = warped.shape[:2]
    rank_region = warped[5:110, 3:60]
    bottom_region = warped[h-110:h-5, w-60:w-3]

#cards were somehow being identified as 1s? Maybe becuase I have Aces labeled as rank "1" above. Either way, I set the code to lock in 1s as 10s.
    rank, score = match_template(rank_region, rank_templates, 0.48)
    if rank == "1":
        rank = "10"
#fix for mixing up 6 and 9 cards
    if rank in ["6", "9"] or score < 0.68:
        bottom_rank, _ = match_template(bottom_region, rank_templates, 0.42)
        pips = count_spade_pips(warped)
        if pips == 5: rank = "5"
        elif pips == 6: rank = "6"
        elif pips >= 8: rank = "9"
        elif bottom_rank == "6": rank = "9"
        elif bottom_rank == "9": rank = "6"
    return rank, score

#main function- converts to greyscale, then canny, checks if the shape has 4 corners and is the same proportions as a card, then remove cards-in-cards
def detect_cards(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 130)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    cnts, hier = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    candidates = []
    for i, c in enumerate(cnts):
        area = cv2.contourArea(c)
        if area < 8000: continue
        approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx): continue
        w, h = cv2.minAreaRect(c)[1]
        if w == 0 or h == 0: continue
        if 1.25 <= max(w, h)/min(w, h) <= 1.85:
            candidates.append((i, approx, area))
    detected = []
    for i, approx, area in candidates:
        parent = hier[i][3]
        inside = False
        while parent != -1:
            for ci, _, ca in candidates:
                if ci == parent and ca > area * 1.3:
                    inside = True
                    break
            if inside: break
            parent = hier[parent][3]
        if not inside:
            detected.append(approx)
    return remove_duplicate_cards(detected)

#lucas kanade optical flow for card movement and goodFeaturesToTrack
lk_params = dict(winSize=(21, 21), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))
feature_params = dict(maxCorners=25, qualityLevel=0.04, minDistance=10, blockSize=7)

#finds the key identifying points in the card
def get_features(gray, contour):
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    return cv2.goodFeaturesToTrack(gray, mask=mask, **feature_params)

#track flow every frame- check values every 3 frames to reduce stress on framerate
def main():
    print("Controls: q = Quit | h = Start counting from Low to High!")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracked = []
    rank_cache = []
    next_id = 0
    frame_count = 0

    MAX_LOST = 20
    CACHE_TIMEOUT = 4.0
    MATCH_DIST = 150
    DETECT_EVERY = 3

    highlight_mode = False
    highlight_list = []
    highlight_index = 0
    highlight_start_time = 0

    prev_gray = None
    prev_time = time.time()
    fps = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        now = time.time()
        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        output = frame.copy()

        #Optical flow (every frame). Lucas Kanade is used to track the positions of key features on the card, which is less intensive on the frame rate than checking for the card value for multiple cards every single frame
        if prev_gray is not None:
            for tr in tracked:
                if tr["points"] is None or len(tr["points"]) < 3:
                    tr["lost"] += 1
                    continue
                new_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, tr["points"], None, **lk_params)
                good_new = new_pts[status.flatten() == 1]
                if len(good_new) < 3:
                    tr["lost"] += 1
                    tr["points"] = None
                    continue
                move = np.median(good_new - tr["points"][status.flatten() == 1], axis=0)
                tr["center"] = (tr["center"][0] + move[0,0], tr["center"][1] + move[0,1])
                tr["points"] = good_new.reshape(-1, 1, 2)
                tr["lost"] = 0
                if tr.get("contour") is not None:
                    tr["contour"] = tr["contour"] + move.reshape(1, 1, 2)

        # Full detection every 3 frames
        do_full_detect = (frame_count % DETECT_EVERY == 0)

        if do_full_detect:
            raw_cards = detect_cards(frame)
            assigned = set()

            for card in raw_cards:
                pts = card.reshape(4, 2).astype(np.float32)
                center = np.mean(pts, axis=0)
                cx, cy = float(center[0]), float(center[1])

                matched_tr = None
                for tr in tracked:
                    dist = np.hypot(tr["center"][0] - cx, tr["center"][1] - cy)
                    if dist < MATCH_DIST and id(tr) not in assigned:
                        matched_tr = tr
                        break

                try:
                    warped = warp_card(frame, card)
                    corner = get_best_corner(warped)
                    warped = normalize_card_orientation(warped, corner)
                    down = is_face_down(warped)
                except:
                    continue

                if matched_tr:
                    assigned.add(id(matched_tr))
                    matched_tr["center"] = (cx, cy)
                    matched_tr["contour"] = card
                    matched_tr["lost"] = 0
                    if matched_tr["points"] is None or len(matched_tr["points"]) < 5:
                        matched_tr["points"] = get_features(gray, card)

                    if down:
                        matched_tr["is_down"] = True
                    else:
                        matched_tr["is_down"] = False
                        rank, score = recognize_card(warped)
                        if rank and rank != "?" and score > 0.58:
                            matched_tr["rank"] = rank
                            matched_tr["locked"] = True
                else:
                    rank = None
                    locked = False
                    if not down:
                        rank, score = recognize_card(warped)
                        if rank == "?" or score < 0.55:
                            rank = None
                        else:
                            locked = True

                    if down and rank is None:
                        for cache in rank_cache:
                            dist = np.hypot(cache["center"][0] - cx, cache["center"][1] - cy)
                            if dist < 170 and (now - cache["time"]) < CACHE_TIMEOUT:
                                rank = cache["rank"]
                                locked = True
                                break

                    points = get_features(gray, card)
                    tracked.append({
                        "id": next_id,
                        "center": (cx, cy),
                        "contour": card,
                        "points": points,
                        "rank": rank,
                        "is_down": down,
                        "locked": locked,
                        "lost": 0
                    })
                    next_id += 1

            #Rank cache; it remembers the value and location of a card whjile face up, and THEN, if the card is flipped or removed, the system will temporarily remember that the card of that value existed there, and is waiting for the card to be flipped face down before allocating that value to the face down card.
            rank_cache = [c for c in rank_cache if now - c["time"] < CACHE_TIMEOUT]
            for tr in tracked:
                if not tr["is_down"] and tr.get("rank") and tr.get("locked"):
                    found = False
                    for c in rank_cache:
                        if np.hypot(c["center"][0]-tr["center"][0], c["center"][1]-tr["center"][1]) < 110:
                            c.update({"center": tr["center"], "rank": tr["rank"], "time": now})
                            found = True
                            break
                    if not found:
                        rank_cache.append({"center": tr["center"], "rank": tr["rank"], "time": now})

        tracked = [t for t in tracked if t["lost"] <= MAX_LOST]

        #Counting function
        if highlight_mode:
            if highlight_index < len(highlight_list):
                current = highlight_list[highlight_index]
                if current.get("contour") is not None:
                    cv2.drawContours(output, [current["contour"].astype(np.int32)], -1, (0, 255, 255), 8)

                cx, cy = int(current["center"][0]), int(current["center"][1])
                rank = current.get("rank", "?")
                if current.get("is_down"):
                    label = f"{rank} (DOWN)"
                else:
                    label = str(rank)

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.8, 3)
                cv2.rectangle(output, (cx-tw//2-12, cy-th-12), (cx+tw//2+12, cy+12), (0,0,0), -1)
                cv2.putText(output, label, (cx-tw//2, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 255), 3)

                if now - highlight_start_time >= 1.0:
                    highlight_index += 1
                    highlight_start_time = now
            else:
                highlight_mode = False
        else:
            for tr in tracked:
                if tr["lost"] > 5:
                    continue
                cx, cy = int(tr["center"][0]), int(tr["center"][1])
                if tr["is_down"]:
                    label = f"{tr['rank']} (DOWN)" if tr.get("rank") else "DOWN"
                    color = (0, 140, 255)
                else:
                    label = tr.get("rank") or "?"
                    color = (0, 255, 0)

                if tr.get("contour") is not None:
                    cv2.drawContours(output, [tr["contour"].astype(np.int32)], -1, color, 2)

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
                cv2.rectangle(output, (cx-tw//2-7, cy-th-9), (cx+tw//2+7, cy+7), (0,0,0), -1)
                cv2.putText(output, label, (cx-tw//2, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

        fps = 0.9*fps + 0.1*(1/(now - prev_time + 1e-6))
        prev_time = now
        status = "HIGHLIGHT MODE" if highlight_mode else f"Tracked:{len(tracked)} Cache:{len(rank_cache)}"#troubleshooting via chatgpt for this function. Could not quite get the coutning function to work on my own.
        cv2.putText(output, f"FPS:{fps:.1f}  {status}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)

        cv2.imshow("Card Detection + Highlight", output)
        prev_gray = gray.copy()

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('h'), ord('H')):
            if not highlight_mode:
                # Include BOTH face-up and face-down cards that have a known rank
                valid = []
                for t in tracked:
                    if t.get("rank") in RANK_ORDER:
                        valid.append(t)

                valid.sort(key=lambda t: RANK_ORDER.get(t["rank"], 99))

                if valid:
                    highlight_list = valid
                    highlight_index = 0
                    highlight_start_time = now
                    highlight_mode = True
                    print(f"Highlighting {len(valid)} cards (face-up + face-down)...")
                else:
                    print("No cards to highlight")
            else:
                highlight_mode = False

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()