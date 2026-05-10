import cv2
import numpy as np
from backend.filters import *

def connectedComponents(img):
    visited = np.zeros_like(img)
    comps = []
    dirs = [(-1,0), (1,0), (0,-1), (0,1)]
    h, w = img.shape
    for i in range(h):
        for j in range(w):
            if img[i,j] == 255 and visited[i,j] == 0:
                stack = [(i,j)]
                visited[i,j] = 1
                comp = []
                while stack:
                    curr_i, curr_j = stack.pop()
                    comp.append((curr_i, curr_j))
                    for di, dj in dirs:
                        ni, nj = curr_i + di, curr_j + dj
                        if 0 <= ni < h and 0 <= nj < w and img[ni,nj] == 255 and visited[ni,nj] == 0:
                            visited[ni,nj] = 1
                            stack.append((ni,nj))
                comps.append(comp)
    return comps

def normalizeCharacter(char_img, size=(40, 40)):
    th, tw = size
    sh, sw = char_img.shape
    out = np.zeros(size, dtype=np.uint8)
    if sh == 0 or sw == 0: return out
    for i in range(th):
        for j in range(tw):
            out[i, j] = char_img[int(i * sh / th), int(j * sw / tw)]
    return out

def knnPredict(feat, X_train, y_train, k=3):
    if len(X_train) == 0: return "?"
    distances = []
    for i in range(len(X_train)):
        dist = np.sqrt(np.sum((feat - X_train[i])**2))
        distances.append((dist, y_train[i]))
    distances.sort(key=lambda x: x[0])
    votes = {}
    for _, label in distances[:k]:
        votes[label] = votes.get(label, 0) + 1
    return max(votes, key=votes.get)

def detect_plate(image_path, X_train, y_train):
    img = cv2.imread(image_path)
    if img is None: return {"plate_number": "", "image": None}
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = convertRGBToGrayscale(rgb)
    smooth = gaussian(gray)
    edges = sobel(smooth)
    binary = binaryThreshold(edges, 100)
    closed = erosionBlack(dilationBlack(binary))
    
    comps = connectedComponents(closed)
    vis = rgb.copy()
    
    best_plate_num = "Not Found"
    max_chars_count = 0
    final_plate_crop = None
    
    
    for c in comps:
        rows = [p[0] for p in c]; cols = [p[1] for p in c]
        r1, r2, c1, c2 = min(rows), max(rows), min(cols), max(cols)
        h, w = r2-r1, c2-c1
        
        if h == 0: continue
        ar = w/h
        
        
        if 1.5 < ar < 8 and w > 50 and h > 15:
            
            cv2.rectangle(vis, (c1, r1), (c2, r2), (0, 255, 0), 2)
            
            
            crop = rgb[r1:r2, c1:c2]
            p_gray = convertRGBToGrayscale(crop)
            p_bin = binaryThreshold(p_gray, 120)
            
            char_comps = connectedComponents(p_bin)
            temp_results = []
            
            for cc in char_comps:
                cr = [p[0] for p in cc]; cc_cols = [p[1] for p in cc]
                cr1, cr2, cc1, cc2 = min(cr), max(cr), min(cc_cols), max(cc_cols)
                char_img = p_bin[cr1:cr2, cc1:cc2]
                
                
                if char_img.size > 40 and 0.2 < (char_img.shape[1]/char_img.shape[0]) < 1.2:
                    norm = normalizeCharacter(char_img).flatten() / 255.0
                    pred = knnPredict(norm, X_train, y_train)
                    if pred != "?":
                        temp_results.append((cc1, str(pred)))
            
            
            if len(temp_results) > max_chars_count:
                max_chars_count = len(temp_results)
                temp_results.sort()
                best_plate_num = "".join([r[1] for r in temp_results])
                final_plate_crop = crop
                
                cv2.putText(vis, "Target", (c1, r1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    return {
        "plate_number": best_plate_num, 
        "image": vis, 
        "plate_crop": final_plate_crop if final_plate_crop is not None else np.zeros((10,10,3))
    }