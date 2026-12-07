import cv2
import numpy as np
import os
import glob  # for file reading

IMAGE_FOLDER = "captured_cards"
TEMPLATES_RANKS = "templates/ranks" #template ranks for suits were unused for the main project. I kept the folder in for references sake.

#Load templates
def load_templates(folder):
    templates = {}
    if not os.path.exists(folder):
        print(f"'{folder}' not found!")
        return templates

    for path in glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")):
        filename = os.path.splitext(os.path.basename(path))[0]
        name = filename.split("_", 1)[0].upper()
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            if name not in templates:
                templates[name] = []
            templates[name].append(img)
            print(f"Template: {name}")
    return templates

rank_templates = load_templates(TEMPLATES_RANKS)


#confirms where the top left, top right, bottom left, and bottom right corners of the cards are.
#Needed before following steps to "unwrap" the card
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


#identify boundaries of the card
def warp_card(image, pts):
    rect = order_points(pts)
    tl, tr, br, bl = rect
    width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))

    # Makes sure that the cards are read correctly if they are rotated at an awkward angle or sideways.
    # if the card is not sideways, it will read the card as intended in the else section.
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


#Finds which corner has the most dark pixels (the rank index)
def get_best_corner(warped_card):
    h, w = warped_card.shape[:2]
    corners = {
        "top_left": warped_card[5:70, 5:50],
        "top_right": warped_card[5:70, w-50:w-5],
        "bottom_right": warped_card[h-70:h-5, w-50:w-5],
        "bottom_left": warped_card[h-70:h-5, 5:50]
    }
    best_corner = None
    best_total = 0
    for name, corner in corners.items():
        gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
        dark = cv2.countNonZero(cv2.inRange(gray, 0, 110))
        if dark > best_total:
            best_total = dark
            best_corner = name
    return best_corner


#orients the cards reading internally so it "sees" all cards with the value in the top left.
#Chatgpt suggested this function after troubleshooting cards not being read at any other angle than straight vertical.
def normalize_card_orientation(warped_card, corner):
    if corner == "top_right":
        warped_card = cv2.rotate(warped_card, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif corner == "bottom_right":
        warped_card = cv2.rotate(warped_card, cv2.ROTATE_180)
    elif corner == "bottom_left":
        warped_card = cv2.rotate(warped_card, cv2.ROTATE_90_CLOCKWISE)
    return warped_card


#removes cards in cards - card graphics in the middle of the card were being detected as extra cards
def remove_duplicate_cards(cards):
    cards = sorted(cards, key=lambda card: cv2.contourArea(card), reverse=True)
    unique_cards = []
    for card in cards:
        area1 = cv2.contourArea(card)
        center1 = np.mean(card.reshape(4, 2), axis=0)
        radius1 = max(np.linalg.norm(point - center1) for point in card.reshape(4, 2))
        duplicate = False
        for existing in unique_cards:
            area2 = cv2.contourArea(existing)
            center2 = np.mean(existing.reshape(4, 2), axis=0)
            radius2 = max(np.linalg.norm(point - center2) for point in existing.reshape(4, 2))
            intersection_area, _ = cv2.intersectConvexConvex(
                card.astype(np.float32), existing.astype(np.float32)
            )
            overlap = intersection_area / min(area1, area2)
            center_distance = np.linalg.norm(center1 - center2)
            center_limit = 0.25 * ((radius1 + radius2) / 2)
            if overlap > 0.80 and center_distance < center_limit:
                duplicate = True
                break
        if not duplicate:
            unique_cards.append(card)
    return unique_cards


#template matching (multi-scale + equalization)
def match_template(region, templates, threshold=0.52):
    if region is None or len(templates) == 0:
        return "?", 0.0

    region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if len(region.shape) == 3 else region.copy()
    region_gray = cv2.equalizeHist(region_gray)

    best_score = -1.0
    best_label = "?"

    for label, template_list in templates.items():
        for tmpl in template_list:
            for scale in [0.80, 0.95, 1.10, 1.25]:
                new_h = max(8, int(tmpl.shape[0] * scale))
                new_w = max(8, int(tmpl.shape[1] * scale))

                if new_h >= region_gray.shape[0] or new_w >= region_gray.shape[1]:
                    continue

                tmpl_resized = cv2.resize(tmpl, (new_w, new_h))
                tmpl_resized = cv2.equalizeHist(tmpl_resized)

                try:
                    res = cv2.matchTemplate(region_gray, tmpl_resized, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(res)
                    if max_val > best_score:
                        best_score = max_val
                        best_label = label
                except Exception:
                    continue

    if best_score < threshold:
        return "?", best_score
    return best_label, best_score


def recognize_card(warped):
    """Recognize rank only from a normalized card."""
    h, w = warped.shape[:2]

    #taller rank region so that 6 and 9 templates (which include the suit symbol) can match properly
    rank_region = warped[4:115, 2:65]

    #rank matching
    rank, rank_score = match_template(rank_region, rank_templates, threshold=0.52)

    #Force any 1 to be  10 (common mistake made by the code, could be caused by the Ace rank being labeled as "1"?)
    if rank == "1":
        rank = "10"

    #Extra help for 6 vs 9
    if rank in ["6", "9"] or rank_score < 0.68:
        bottom_half = rank_region[rank_region.shape[0]//2:, :]
        bottom_rank, _ = match_template(bottom_half, rank_templates, threshold=0.40)

        if bottom_rank == "6" and rank == "9":
            rank = "6"
        elif bottom_rank == "9" and rank == "6":
            rank = "9"

    return rank, rank_score


#main function - converts to greyscale, then canny, checks if the shape has 4 corners
#and is the same proportions as a card, then remove cards-in-cards
def detect_cards(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    detected_cards = []
    candidates = []
    if hierarchy is None:
        return edges, detected_cards
    hierarchy = hierarchy[0]

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < 10000:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if width == 0 or height == 0:
            continue
        aspect_ratio = max(width, height) / min(width, height)
        if not 1.25 <= aspect_ratio <= 1.85:
            continue
        candidates.append((i, contour, approx, area))

    for i, contour, approx, area in candidates:
        parent = hierarchy[i][3]
        inside_larger_card = False
        while parent != -1:
            for candidate in candidates:
                if candidate[0] == parent and candidate[3] > area * 1.3:
                    inside_larger_card = True
                    break
            if inside_larger_card:
                break
            parent = hierarchy[parent][3]
        if not inside_larger_card:
            detected_cards.append(approx)

    detected_cards = remove_duplicate_cards(detected_cards)
    return edges, detected_cards


def main():
    image_files = sorted(glob.glob(os.path.join(IMAGE_FOLDER, "*.jpg")))
    if not image_files:
        print("no images found in captured_cards folder. Double check they exist")
        return

    print(f"Found {len(image_files)} images.")
    print(f"Rank templates loaded: {list(rank_templates.keys())}")

    image_index = 0
    while image_index < len(image_files):
        filename = image_files[image_index]
        image = cv2.imread(filename)
        if image is None:
            image_index += 1
            continue

        edges, cards = detect_cards(image)
        output = image.copy()
        print("\n" + "="*50)
        print(f"Image: {filename}")
        print(f"Detected cards: {len(cards)}")

        for idx, card in enumerate(cards):
            cv2.drawContours(output, [card], -1, (0, 255, 0), 3)
            for point in card:
                x, y = point[0]
                cv2.circle(output, (x, y), 7, (0, 0, 255), -1)

            try:
                warped = warp_card(image, card)
                index_corner = get_best_corner(warped)
                warped = normalize_card_orientation(warped, index_corner)

                rank, rank_score = recognize_card(warped)
                label = rank   # rank only

                # Draw label @ center of card
                pts = card.reshape(4, 2)
                center_x = int(np.mean(pts[:, 0]))
                center_y = int(np.mean(pts[:, 1]))

                font = cv2.FONT_HERSHEY_SIMPLEX
                text_size = cv2.getTextSize(label, font, 1.0, 2)[0]
                text_x = center_x - text_size[0] // 2
                text_y = center_y + text_size[1] // 2

                # Background rectangle to make it easier to read the result
                cv2.rectangle(output,
                              (text_x - 5, text_y - text_size[1] - 5),
                              (text_x + text_size[0] + 5, text_y + 5),
                              (0, 0, 0), -1)

                cv2.putText(output, label, (text_x, text_y),
                            font, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

                print(f"  Card {idx+1}: {label}  (score={rank_score:.2f})")

                cv2.imshow(f"Card {idx+1} Normalized", warped)

            except Exception as e:
                print(f"  Card {idx+1}: Recognition failed → {e}")

        cv2.imshow("Original", image)
        cv2.imshow("Detected + Labels", output)
        cv2.imshow("Canny", edges)

        print("\nN = Next | Q = Quit")
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            cv2.destroyAllWindows()
            image_index += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()