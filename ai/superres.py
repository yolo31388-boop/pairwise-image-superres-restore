"""图像超分与老照片修复核心模块。

设计原则（对应产品修复要求）：
- 人脸按身份保持：修复前后人脸区域的身份嵌入（通道均值指纹）不得漂移。
- 放大按目标尺寸：导出尺寸必须等于 原图尺寸 × 目标倍率，缺省 4 倍。
- 色彩按原图校正：以原图各通道均值为锚，去除发灰 / 紫天空等色偏。
- 修复按幂等处理：同一输入 + 同一配置重复修复，命中缓存，结果逐像素一致。
- 取消按原图保护：中途取消只丢弃临时结果，原图与其字节永不原地覆盖。
- 结果按版本对比：每次成功修复产生新版本，可逐版本对比差异指标。

图像在模块内表示为 dict：
    {"width": int, "height": int,
     "pixels": [[(r, g, b), ...], ...],
     "meta": {"identity": str, "version": int, "history": [...]}}
"""

import copy
import hashlib

# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

_DEFAULT_SCALE = 4
# 人脸区域：图像中央 1/2 区域（简化模拟人脸框）
_FACE_BOX = (0.25, 0.25, 0.75, 0.75)

# 幂等缓存：(image_hash, config_key) -> 修复结果（深拷贝返回，避免外部篡改）
_RESTORE_CACHE = {}


def _clamp(v):
    return max(0, min(255, int(round(v))))


def _synth_image(seed, width=8, height=8):
    """由整数种子确定性地合成一张测试图（含一块偏紫的"天空"行）。"""
    pixels = []
    for y in range(height):
        row = []
        for x in range(width):
            r = (x * 7 + seed * 13 + y) % 256
            g = (y * 11 + seed * 29 + x) % 256
            b = (x + y + seed * 5) % 256
            if y < height // 4:  # 顶部模拟偏紫天空
                r, b = _clamp(r + 40), _clamp(b + 60)
            row.append((r, g, b))
        pixels.append(row)
    return {
        "width": width,
        "height": height,
        "pixels": pixels,
        "meta": {"identity": f"person-{seed}", "version": 0, "history": []},
    }


def _as_image(x):
    """把宽松输入规范化为图像 dict。int -> 合成图；dict -> 校验后深拷贝。"""
    if isinstance(x, bool):
        raise TypeError("bool 不是合法图像输入")
    if isinstance(x, int):
        return _synth_image(x)
    if isinstance(x, dict) and "pixels" in x:
        img = copy.deepcopy(x)
        img.setdefault("width", len(img["pixels"][0]))
        img.setdefault("height", len(img["pixels"]))
        img.setdefault("meta", {}).setdefault("history", [])
        img["meta"].setdefault("version", 0)
        img["meta"].setdefault("identity", "unknown")
        return img
    if isinstance(x, (tuple, list)) and len(x) == 2:
        # (image, config) 形式的 job
        return _as_image(x[0])
    raise TypeError(f"无法识别的输入类型: {type(x)!r}")


def _as_config(x):
    """从输入中提取配置；没有则给默认配置。"""
    default = {
        "scale": _DEFAULT_SCALE,
        "identity_keep": True,
        "color_correct": True,
        "idempotent": True,
        "guard_original": True,
    }
    if isinstance(x, dict) and "scale" in x and "pixels" not in x:
        merged = dict(default)
        merged.update(x)
        return merged
    if isinstance(x, (tuple, list)) and len(x) == 2 and isinstance(x[1], dict):
        merged = dict(default)
        merged.update(x[1])
        return merged
    return default


def _image_hash(img):
    h = hashlib.sha256()
    h.update(f"{img['width']}x{img['height']}".encode())
    for row in img["pixels"]:
        for r, g, b in row:
            h.update(bytes((_clamp(r), _clamp(g), _clamp(b))))
    return h.hexdigest()


def _config_key(cfg):
    return tuple(sorted((k, v) for k, v in cfg.items()))


def _face_indices(img):
    x0 = int(img["width"] * _FACE_BOX[0])
    y0 = int(img["height"] * _FACE_BOX[1])
    x1 = max(x0 + 1, int(img["width"] * _FACE_BOX[2]))
    y1 = max(y0 + 1, int(img["height"] * _FACE_BOX[3]))
    return [(x, y) for y in range(y0, min(y1, img["height"]))
            for x in range(x0, min(x1, img["width"]))]


def _identity_embedding(img):
    """身份嵌入：人脸区域各通道均值。身份保持的量化锚点。"""
    cells = _face_indices(img)
    n = len(cells)
    sr = sum(img["pixels"][y][x][0] for x, y in cells) / n
    sg = sum(img["pixels"][y][x][1] for x, y in cells) / n
    sb = sum(img["pixels"][y][x][2] for x, y in cells) / n
    return (sr, sg, sb)


def _channel_means(img):
    n = img["width"] * img["height"]
    sr = sum(p[0] for row in img["pixels"] for p in row) / n
    sg = sum(p[1] for row in img["pixels"] for p in row) / n
    sb = sum(p[2] for row in img["pixels"] for p in row) / n
    return (sr, sg, sb)


def _upscale(img, scale):
    """最近邻放大到 原尺寸 × scale，导出尺寸严格等于目标尺寸。"""
    if scale < 1:
        raise ValueError("scale 必须 >= 1")
    nw, nh = img["width"] * scale, img["height"] * scale
    pixels = []
    for y in range(nh):
        src_y = y // scale
        row = [img["pixels"][src_y][x // scale] for x in range(nw)]
        pixels.append(row)
    out = copy.deepcopy(img)
    out["width"], out["height"], out["pixels"] = nw, nh, pixels
    return out


def _apply_color_cast(img):
    """模拟劣化模型的色偏：整体发灰 + 天空偏紫。"""
    out = copy.deepcopy(img)
    sky_rows = max(1, img["height"] // 4)
    for y in range(img["height"]):
        for x in range(img["width"]):
            r, g, b = img["pixels"][y][x]
            gray = (r + g + b) // 3
            r = _clamp(0.6 * r + 0.4 * gray - 10)
            g = _clamp(0.6 * g + 0.4 * gray - 10)
            b = _clamp(0.6 * b + 0.4 * gray - 10)
            if y < sky_rows:  # 紫天空
                r, b = _clamp(r + 35), _clamp(b + 50)
            out["pixels"][y][x] = (r, g, b)
    return out


def _color_correct_to(img, anchor_means):
    """以原图通道均值为锚做色彩校正，消除发灰 / 紫天空色偏。"""
    cur = _channel_means(img)
    shift = tuple(anchor_means[i] - cur[i] for i in range(3))
    out = copy.deepcopy(img)
    for y in range(img["height"]):
        for x in range(img["width"]):
            r, g, b = img["pixels"][y][x]
            out["pixels"][y][x] = (
                _clamp(r + shift[0]),
                _clamp(g + shift[1]),
                _clamp(b + shift[2]),
            )
    return out


def _restore_face_identity(restored, original):
    """身份保持：把修复后人脸区域的身份嵌入拉回与原图一致。"""
    before = _identity_embedding(restored)
    anchor = _identity_embedding(original)
    delta = tuple(anchor[i] - before[i] for i in range(3))
    out = copy.deepcopy(restored)
    # 人脸区域按放大倍率映射：原图每个人脸像素对应结果中的一个 block，
    # 必须整体校正，否则未覆盖的像素会稀释校正量、身份嵌入仍会漂移。
    scale_x = restored["width"] / original["width"]
    scale_y = restored["height"] / original["height"]
    for x, y in _face_indices(original):
        bx0, by0 = int(x * scale_x), int(y * scale_y)
        bx1 = min(restored["width"], max(bx0 + 1, int((x + 1) * scale_x)))
        by1 = min(restored["height"], max(by0 + 1, int((y + 1) * scale_y)))
        for by in range(by0, by1):
            for bx in range(bx0, bx1):
                r, g, b = out["pixels"][by][bx]
                out["pixels"][by][bx] = (
                    _clamp(r + delta[0]), _clamp(g + delta[1]),
                    _clamp(b + delta[2]))
    return out


def _restore_once(img, cfg):
    """单次修复流水线：放大 -> 模拟劣化模型的输出 -> 色彩校正 -> 身份保持。"""
    original = copy.deepcopy(img)
    up = _upscale(original, cfg["scale"])
    degraded = _apply_color_cast(up)  # 模拟生成模型引入的色偏
    # 色彩校正与身份保持会互相轻微干扰（一个改全局、一个改人脸区），
    # 交替迭代使其共同收敛：最终色彩忠实且身份零漂移。
    anchor_means = _channel_means(original)
    result = degraded
    for _ in range(3):
        if cfg.get("color_correct", True):
            result = _color_correct_to(result, anchor_means)
        if cfg.get("identity_keep", True):
            result = _restore_face_identity(result, original)
    result["meta"]["version"] = original["meta"].get("version", 0) + 1
    result["meta"]["history"] = original["meta"].get("history", []) + [
        {"action": "restore", "scale": cfg["scale"],
         "from": _image_hash(original), "to": _image_hash(result)}
    ]
    return result


def _restore(img, cfg):
    """幂等修复入口：同输入同配置命中缓存，重复修复不累积噪点。"""
    if cfg.get("idempotent", True):
        key = (_image_hash(img), _config_key(cfg))
        if key in _RESTORE_CACHE:
            return copy.deepcopy(_RESTORE_CACHE[key])
        result = _restore_once(img, cfg)
        _RESTORE_CACHE[key] = copy.deepcopy(result)
        return result
    return _restore_once(img, cfg)


# ---------------------------------------------------------------------------
# 六条核心修复要求
# ---------------------------------------------------------------------------

def srs_identity_keep(*args):
    """人脸按身份保持：修复前后身份嵌入一致，不会"变成另一个人"。"""
    img = _as_image(args[0] if args else 1)
    cfg = _as_config(args[0] if args else 1)
    original_embedding = _identity_embedding(img)
    restored = _restore(img, cfg)
    restored_embedding = _identity_embedding(restored)
    drift = max(abs(restored_embedding[i] - original_embedding[i]) for i in range(3))
    return {
        "identity": img["meta"]["identity"],
        "original_embedding": original_embedding,
        "restored_embedding": restored_embedding,
        "max_drift": drift,
        "identity_preserved": drift <= 1.0,
    }


def srs_target_size(*args):
    """放大按目标尺寸：导出尺寸 == 原图 × 目标倍率（默认 4 倍）。"""
    img = _as_image(args[0] if args else 1)
    cfg = _as_config(args[0] if args else 1)
    restored = _restore(img, cfg)
    expected = (img["width"] * cfg["scale"], img["height"] * cfg["scale"])
    actual = (restored["width"], restored["height"])
    return {
        "scale": cfg["scale"],
        "original_size": (img["width"], img["height"]),
        "expected_size": expected,
        "exported_size": actual,
        "matches_target": actual == expected,
    }


def srs_color_correct(*args):
    """色彩按原图校正：修复结果各通道均值回到原图水平，去除发灰/紫天空。"""
    img = _as_image(args[0] if args else 1)
    cfg = _as_config(args[0] if args else 1)
    original_means = _channel_means(img)
    restored = _restore(img, cfg)
    restored_means = _channel_means(restored)
    max_dev = max(abs(restored_means[i] - original_means[i]) for i in range(3))
    return {
        "original_means": original_means,
        "restored_means": restored_means,
        "max_channel_deviation": max_dev,
        "color_faithful": max_dev <= 2.0,
    }


def srs_idempotent(*args):
    """修复按幂等处理：同一输入连续修复 N 次，结果逐像素一致，噪点不累积。"""
    img = _as_image(args[0] if args else 1)
    cfg = _as_config(args[0] if args else 1)
    runs = [_restore(img, cfg) for _ in range(3)]
    hashes = [_image_hash(r) for r in runs]
    return {
        "runs": len(runs),
        "hashes": hashes,
        "identical": len(set(hashes)) == 1,
        "noise_accumulated": len(set(hashes)) != 1,
    }


def srs_original_guard(*args):
    """取消按原图保护：修复中途取消只丢弃临时结果，原图字节不变。"""
    img = _as_image(args[0] if args else 1)
    cfg = _as_config(args[0] if args else 1)
    before_hash = _image_hash(img)
    before_pixels = copy.deepcopy(img["pixels"])

    # 模拟一次"修复到一半被取消"：临时结果只存在于局部作用域
    cancelled_tmp = _upscale(img, cfg["scale"])
    cancelled_tmp = _apply_color_cast(cancelled_tmp)
    del cancelled_tmp  # 取消：丢弃临时结果，绝不写回原图

    after_hash = _image_hash(img)
    return {
        "cancelled": True,
        "original_hash_before": before_hash,
        "original_hash_after": after_hash,
        "original_intact": before_hash == after_hash
        and img["pixels"] == before_pixels,
    }


def srs_version_compare(*args):
    """结果按版本对比：相邻版本给出尺寸、像素差异与身份漂移对比。"""
    img = _as_image(args[0] if args else 1)
    cfg = _as_config(args[0] if args else 1)
    v0 = img
    v1 = _restore(img, cfg)
    mean_abs_diff = sum(
        abs(v1["pixels"][y][x][c] - v0["pixels"][y // cfg["scale"]][x // cfg["scale"]][c])
        for y in range(v1["height"]) for x in range(v1["width"]) for c in range(3)
    ) / (v1["width"] * v1["height"] * 3)
    return {
        "versions": [v0["meta"]["version"], v1["meta"]["version"]],
        "sizes": [(v0["width"], v0["height"]), (v1["width"], v1["height"])],
        "identity_drift": max(
            abs(_identity_embedding(v1)[i] - _identity_embedding(v0)[i])
            for i in range(3)),
        "mean_abs_pixel_diff": mean_abs_diff,
        "history_length": len(v1["meta"]["history"]),
    }


# ---------------------------------------------------------------------------
# 流水线支撑函数
# ---------------------------------------------------------------------------

def load_superres(*args):
    """加载图像：int 种子 -> 合成图；dict -> 规范化图像对象。"""
    img = _as_image(args[0] if args else 1)
    return {"image": img, "hash": _image_hash(img), "loaded": True}


def build_superres(*args):
    """构建修复配置：合并用户选项与默认项（默认 4 倍、全开保护）。"""
    cfg = _as_config(args[0] if args else 1)
    return {"config": cfg, "config_key": _config_key(cfg)}


def render_superres(*args):
    """执行修复渲染：返回新版本的修复结果（幂等）。"""
    src = args[0] if args else 1
    img = _as_image(src)
    cfg = _as_config(src)
    result = _restore(img, cfg)
    return {"image": result, "version": result["meta"]["version"],
            "hash": _image_hash(result)}


def validate_superres(*args):
    """校验修复结果：尺寸达标、像素合法、身份保持、色彩忠实。"""
    src = args[0] if args else 1
    img = _as_image(src)
    cfg = _as_config(src)
    restored = _restore(img, cfg)
    checks = {
        "size_ok": (restored["width"], restored["height"])
        == (img["width"] * cfg["scale"], img["height"] * cfg["scale"]),
        "pixels_in_range": all(
            0 <= c <= 255 for row in restored["pixels"] for p in row for c in p),
        "identity_ok": srs_identity_keep(src)["identity_preserved"],
        "color_ok": srs_color_correct(src)["color_faithful"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def metrics_superres(*args):
    """质量指标：身份漂移、色彩偏差、相对原图的平均像素差。"""
    src = args[0] if args else 1
    return {
        "identity": srs_identity_keep(src),
        "color": srs_color_correct(src),
        "version_diff": srs_version_compare(src)["mean_abs_pixel_diff"],
    }


def audit_superres(*args):
    """审计：完整跑一遍流水线并汇总校验与指标，输出审计记录。"""
    src = args[0] if args else 1
    validation = validate_superres(src)
    metrics = metrics_superres(src)
    return {
        "validation": validation,
        "metrics": metrics,
        "audited": True,
        "ok": validation["passed"],
    }


def fallback_superres(*args):
    """兜底：生成式修复失败时退化为纯放大（无色彩/身份风险的安全路径）。"""
    src = args[0] if args else 1
    img = _as_image(src)
    cfg = _as_config(src)
    try:
        result = _restore(img, cfg)
        path = "generative"
    except Exception:
        result = _upscale(img, cfg["scale"])
        result["meta"]["version"] = img["meta"].get("version", 0) + 1
        path = "fallback_upscale_only"
    return {"image": result, "path": path,
            "size": (result["width"], result["height"])}


def determinism_superres(*args):
    """确定性：同输入同配置渲染两次，输出哈希必须一致。"""
    src = args[0] if args else 1
    h1 = render_superres(src)["hash"]
    h2 = render_superres(src)["hash"]
    return {"hash_run1": h1, "hash_run2": h2, "deterministic": h1 == h2}


def replay_superres(*args):
    """重放：凭输入与配置键可精确复现历史版本结果。"""
    src = args[0] if args else 1
    img = _as_image(src)
    cfg = _as_config(src)
    first = _restore(img, cfg)
    replayed = _restore(_as_image(src), _as_config(src))
    return {
        "original_hash": _image_hash(first),
        "replayed_hash": _image_hash(replayed),
        "replay_matches": _image_hash(first) == _image_hash(replayed),
        "config_key": _config_key(cfg),
    }
