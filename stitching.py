'''
Notes:
1. All of your implementation should be in this file. This is the ONLY .py file you need to edit & submit. 
2. Please Read the instructions and do not modify the input and output formats of function stitch_background() and panorama().
3. If you want to show an image for debugging, please use show_image() function in util.py. 
4. Please do NOT save any intermediate files in your final submission.
'''
import torch
import kornia as K
from typing import Dict
from utils import show_image
'''
Please do NOT add any imports. The allowed libraries are already imported for you.
'''

SIFT_FEATURES = 2048
RANSAC_ITERS = 5000
RANSAC_CONF = 0.999
MOTION_THRESH = 0.06
DILATE_SIZE = 9
MIN_INLIERS = 6


def get_sift(tensor):
    fp = tensor.float()
    if fp.max() > 2.0:
        fp = fp / 255.0
    gray = K.color.rgb_to_grayscale(fp).unsqueeze(0)
    detector = K.feature.SIFTFeature(num_features=SIFT_FEATURES)
    with torch.no_grad():
        laf, _, des = detector(gray)
    pts = K.feature.get_laf_center(laf).squeeze(0)
    return pts, des.squeeze(0)


def snn_match(da, db, ratio=0.80):
    engine = K.feature.DescriptorMatcher(match_mode='snn', th=ratio)
    _, idx = engine(da, db)
    return idx


def run_ransac(pa, pb, thresh=2.0):
    solver = K.geometry.ransac.RANSAC(
        model_type='homography', inl_th=thresh,
        max_iter=RANSAC_ITERS, confidence=RANSAC_CONF
    )
    H, mask = solver(pa, pb)
    return H.squeeze(0), int(mask.sum().item())


def is_good_homography(H, h1, w1, h2, w2):
    if H is None:
        return False
    if torch.isnan(H).any() or torch.isinf(H).any():
        return False
    det = torch.det(H).item()
    if det < 0.01 or det > 100.0:
        return False
    corners = torch.tensor([[0.,0.,1.],[w1-1.,0.,1.],[w1-1.,h1-1.,1.],[0.,h1-1.,1.]])
    t = (H @ corners.T).T
    proj = t[:,:2] / t[:,2:3].clamp(min=1e-8)
    spread = proj.max(0).values - proj.min(0).values
    max_dim = max(h1, w1, h2, w2) * 8.0
    if spread[0].item() > max_dim or spread[1].item() > max_dim:
        return False
    e1 = proj[1] - proj[0]
    e2 = proj[3] - proj[0]
    cross = e1[0]*e2[1] - e1[1]*e2[0]
    return cross.item() > 0


def get_pair_homography(kp1, d1, kp2, d2, h1, w1, h2, w2):
    """Try multiple SNN ratios and RANSAC thresholds to find best homography from img1->img2."""
    configs = [
        (0.80, 2.0),
        (0.85, 3.0),
        (0.75, 1.5),
        (0.90, 4.0),
    ]

    best_H = None
    best_cnt = 0

    for ratio, thresh in configs:
        # Forward matching
        idx_fwd = snn_match(d1, d2, ratio)
        if idx_fwd.shape[0] >= MIN_INLIERS:
            p1 = kp1[idx_fwd[:, 0].long()]
            p2 = kp2[idx_fwd[:, 1].long()]
            H, n = run_ransac(p1, p2, thresh)
            if n > best_cnt and n >= MIN_INLIERS and is_good_homography(H, h1, w1, h2, w2):
                best_H = H
                best_cnt = n

        # Reverse matching then invert
        idx_rev = snn_match(d2, d1, ratio)
        if idx_rev.shape[0] >= MIN_INLIERS:
            p2r = kp2[idx_rev[:, 0].long()]
            p1r = kp1[idx_rev[:, 1].long()]
            Hr, nr = run_ransac(p2r, p1r, thresh)
            if nr > best_cnt and nr >= MIN_INLIERS:
                Hinv = torch.linalg.inv(Hr)
                if is_good_homography(Hinv, h1, w1, h2, w2):
                    best_H = Hinv
                    best_cnt = nr

    if best_H is None:
        return None, None, 0

    inv_H = torch.linalg.inv(best_H)
    return best_H, inv_H, best_cnt


def project_corners(H, h, w):
    corners = torch.tensor([[0.,0.,1.],[w-1.,0.,1.],[w-1.,h-1.,1.],[0.,h-1.,1.]])
    t = (H @ corners.T).T
    return (t[:,:2] / t[:,2:3].clamp(min=1e-8)).detach()


def get_canvas_info(Hmap, shapes):
    pts = torch.cat([project_corners(Hmap[k], *shapes[k]) for k in Hmap])
    lo = pts.min(0).values
    hi = pts.max(0).values
    T = torch.eye(3, dtype=torch.float32)
    T[0,2] = -lo[0].item()
    T[1,2] = -lo[1].item()
    cw = int((hi[0]-lo[0]).item()) + 3
    ch = int((hi[1]-lo[1]).item()) + 3
    return ch, cw, T


def distance_map(h, w):
    yd = torch.arange(h, dtype=torch.float32) + 1.0
    yd = torch.min(yd, yd.flip(0))
    xd = torch.arange(w, dtype=torch.float32) + 1.0
    xd = torch.min(xd, xd.flip(0))
    return torch.min(yd[:,None].expand(h,w), xd[None,:].expand(h,w))[None,None]


def warp_with_weight(src_4d, H, ch, cw):
    rgb = K.geometry.warp_perspective(src_4d, H[None], dsize=(ch,cw))[0]
    _,_,sh,sw = src_4d.shape
    mask = K.geometry.warp_perspective(torch.ones(1,1,sh,sw), H[None], dsize=(ch,cw))[0,0]
    valid = (mask > 0.45).float()
    dw = K.geometry.warp_perspective(distance_map(sh,sw), H[None], dsize=(ch,cw))[0,0]
    return rgb, dw * valid


def build_graph(n, edges, adj, root):
    """BFS from root to compute absolute homographies."""
    neighbors = {i: [j for j in range(n) if j != i and adj[i,j] > 0.5] for i in range(n)}
    absolutes = {root: torch.eye(3, dtype=torch.float32)}
    queue = [root]
    pos = 0
    while pos < len(queue):
        u = queue[pos]
        pos += 1
        for v in neighbors[u]:
            if v not in absolutes and (v, u) in edges:
                absolutes[v] = absolutes[u] @ edges[(v, u)]
                queue.append(v)
    return absolutes


# ------------------------------------ Task 1 ------------------------------------ #
def stitch_background(imgs: Dict[str, torch.Tensor]):
    """
    Args:
        imgs: input images are a dict of 2 images of torch.Tensor represent an input images for task-1.
    Returns:
        img: stitched_image: torch.Tensor of the output image.
    """
    img = torch.zeros((3, 256, 256)) # assumed 256*256 resolution. Update this as per your logic.

    #TODO: Add your code here. Do not modify the return and input arguments.

    keys = sorted(imgs.keys())
    a_raw, b_raw = imgs[keys[0]], imgs[keys[1]]
    a_f = a_raw.float() / 255.0 if a_raw.max() > 2 else a_raw.float()
    b_f = b_raw.float() / 255.0 if b_raw.max() > 2 else b_raw.float()

    _, ha, wa = a_f.shape
    _, hb, wb = b_f.shape

    kpa, da = get_sift(a_raw)
    kpb, db = get_sift(b_raw)
    Hab, Hba, cnt = get_pair_homography(kpa, da, kpb, db, ha, wa, hb, wb)

    if Hab is None:
        return img.byte()

    eye = torch.eye(3, dtype=torch.float32)
    ch, cw, T = get_canvas_info({0: Hab, 1: eye}, {0: (ha,wa), 1: (hb,wb)})

    warped_a = K.geometry.warp_perspective(a_f[None], (T @ Hab)[None], dsize=(ch,cw))[0]
    warped_b = K.geometry.warp_perspective(b_f[None], T[None], dsize=(ch,cw))[0]

    ma = (warped_a.sum(0) > 0.001).float()
    mb = (warped_b.sum(0) > 0.001).float()
    shared = ma * mb
    only_a = ma * (1.0 - mb)
    only_b = mb * (1.0 - ma)

    delta = torch.norm(warped_a - warped_b, dim=0) * shared
    motion = (delta > MOTION_THRESH).float() * shared
    kern = torch.ones(DILATE_SIZE, DILATE_SIZE)
    motion = K.morphology.dilation(motion[None,None], kern)[0,0].clamp(0,1) * shared
    still = shared - motion

    out = torch.zeros_like(warped_a)
    out += warped_a * only_a[None]
    out += warped_b * only_b[None]
    out += (warped_a + warped_b) * 0.5 * still[None]
    out += torch.max(warped_a, warped_b) * motion[None]

    img = (out * 255).clamp(0, 255).to(torch.uint8)
    return img


# ------------------------------------ Task 2 ------------------------------------ #
def panorama(imgs: Dict[str, torch.Tensor]):
    """
    Args:
        imgs: dict {filename: CxHxW tensor} for task-2.
    Returns:
        img: panorama, 
        overlap: torch.Tensor of the output image. 
    """
    img = torch.zeros((3, 256, 256)) # assumed 256*256 resolution. Update this as per your logic.
    overlap = torch.empty((3, 256, 256)) # assumed empty 256*256 overlap. Update this as per your logic.

    #TODO: Add your code here. Do not modify the return and input arguments.

    names = sorted(imgs.keys())
    N = len(names)

    # Extract features
    rgb = {}
    feat = {}
    for i, nm in enumerate(names):
        t = imgs[nm].float()
        rgb[i] = t / 255.0 if t.max() > 2 else t
        feat[i] = get_sift(imgs[nm])

    # Pairwise matching
    overlap = torch.zeros(N, N, dtype=torch.float32)
    edges = {}

    for i in range(N):
        for j in range(i+1, N):
            ki, di = feat[i]
            kj, dj = feat[j]
            hi, wi = rgb[i].shape[1], rgb[i].shape[2]
            hj, wj = rgb[j].shape[1], rgb[j].shape[2]
            Hij, Hji, cnt = get_pair_homography(ki, di, kj, dj, hi, wi, hj, wj)
            if Hij is not None and cnt >= MIN_INLIERS:
                overlap[i,j] = 1.0
                overlap[j,i] = 1.0
                edges[(i,j)] = Hij
                edges[(j,i)] = Hji

    # Pick anchor as the most connected node
    deg = overlap.sum(1)
    if deg.max().item() < 0.5:
        return imgs[names[0]], overlap

    anchor = int(deg.argmax().item())
    absolutes = build_graph(N, edges, overlap, anchor)

    # Place disconnected images at identity
    for i in range(N):
        if i not in absolutes:
            absolutes[i] = torch.eye(3, dtype=torch.float32)

    # Compute canvas size
    shapes = {i: (rgb[i].shape[1], rgb[i].shape[2]) for i in range(N)}
    ch, cw, T = get_canvas_info(absolutes, shapes)

    # Weighted blending
    color_sum = torch.zeros(3, ch, cw, dtype=torch.float32)
    w_sum = torch.zeros(ch, cw, dtype=torch.float32)

    for i in range(N):
        fH = T @ absolutes[i]
        warped, wt = warp_with_weight(rgb[i][None], fH, ch, cw)
        color_sum += warped * wt[None]
        w_sum += wt

    w_sum = w_sum.clamp(min=1e-7)
    blended = color_sum / w_sum[None]

    img = (blended * 255).clamp(0, 255).to(torch.uint8)
    return img, overlap
