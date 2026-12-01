#!/usr/bin/env python3
"""
HAND GALAXY
Real-time hand tracking visuals. Pure Python, runs from VS Code, no TouchDesigner.

  1st hand you raise  -> a white galaxy made of millions of GPU particles
  2nd hand you raise  -> orbiting rings of dots, numbers and connecting lines
  hands close together -> galaxy and network merge into one

Install (Python 3.9 to 3.12, use a venv):
    pip install "numpy<2" "opencv-contrib-python==4.10.0.84" "mediapipe==0.10.14" pygame moderngl

Run:
    python hand_galaxy.py

Keys:
    ESC / Q   quit
    C         toggle camera background
    [ ]       fewer / more particles
    - =       darker / brighter
"""

import math
import os
import threading
import time

import cv2
import mediapipe as mp
import moderngl
import numpy as np
import pygame

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
CAM_INDEX = 0
CAM_W, CAM_H = 1280, 720
WIN_W, WIN_H = 1280, 720
FULLSCREEN = False
PARTICLES = 4_000_000          # live-adjustable with [ and ]
MAX_PARTICLES = 100_000_000    # hard cap for the ] key
BASE_ALPHA = 0.02              # per-particle brightness at 3M particles
MERGE_NEAR = 1.1               # hands closer than this (x palm size) are fully merged
MERGE_FAR = 3.2                # hands farther than this are fully separate

TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
HAND_CONN = np.array(sorted(mp.solutions.hands.HAND_CONNECTIONS), dtype=np.int32)

# ----------------------------------------------------------------------------
# SHADERS
# ----------------------------------------------------------------------------
GALAXY_VS = """
#version 330
uniform float uTime;
uniform vec2  uCenter;
uniform float uScale;
uniform float uRoll;
uniform float uAspect;
uniform float uAlpha;
uniform float uPresence;
uniform float uSpin;
out vec3 vCol;

uint pcg(uint v){
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
float nxt(inout uint s){
    s = pcg(s);
    return float(s) * 2.3283064e-10;
}

void main(){
    uint s = uint(gl_VertexID) * 2654435761u + 2654435769u;
    float a = nxt(s);
    float b = nxt(s);
    float c = nxt(s);
    float d = nxt(s);
    float e = nxt(s);
    float f = nxt(s);
    float g = nxt(s);

    vec3 p;
    float rad;
    if (a < 0.14) {
        // dense glowing core
        rad = pow(b, 2.0) * 0.30;
        float th = c * 6.2831853;
        float z = d * 2.0 - 1.0;
        float rr = sqrt(max(1.0 - z * z, 0.0));
        p = vec3(rr * cos(th), rr * sin(th), z) * rad;
        float w = uTime * 0.55;
        p.xy = mat2(cos(w), sin(w), -sin(w), cos(w)) * p.xy;
    } else {
        // three spiral arms
        rad = pow(b, 1.3);
        float arm = floor(c * 3.0);
        float ang = arm * 2.0943951 + rad * 6.8 + uTime * 0.26 * uSpin
                  + 0.35 * sin(uTime * 0.45 - rad * 5.0);
        vec2 sc = vec2(d + e - 1.0, f + g - 1.0) * (0.03 + 0.15 * rad);
        p = vec3(rad * cos(ang) + sc.x, rad * sin(ang) + sc.y,
                 (e - f) * 0.10 * (1.0 - 0.7 * rad));
    }

    // tilt the disc so it reads as 3D, then mild perspective
    float tilt = 1.02 + 0.10 * sin(uTime * 0.31);
    float ct = cos(tilt), st = sin(tilt);
    float y2 = p.y * ct - p.z * st;
    float z2 = p.y * st + p.z * ct;
    float k = 1.0 / (1.0 - z2 * 0.55);
    vec2 q = vec2(p.x, y2) * k;

    float cr = cos(uRoll), sr = sin(uRoll);
    q = vec2(cr * q.x - sr * q.y, sr * q.x + cr * q.y);

    vec2 pos = uCenter + q * uScale;
    gl_Position = vec4(pos.x / uAspect, pos.y, 0.0, 1.0);

    float core = exp(-rad * 4.5);
    float star = step(0.9985, f);
    float twk = 0.72 + 0.28 * sin(uTime * (1.5 + 4.0 * g) + a * 61.0);
    float br = uAlpha * (0.45 + 0.9 * core) * twk * (1.0 + star * 10.0) * (0.7 + 0.6 * k) * uPresence;
    vec3 tint = mix(vec3(0.70, 0.83, 1.0), vec3(1.0, 0.94, 0.84), clamp(core * 0.9 + 0.15 * g, 0.0, 1.0));
    vCol = tint * br;
    gl_PointSize = 1.0 + star * 2.0;
}
"""

GALAXY_FS = """
#version 330
in vec3 vCol;
out vec4 fragColor;
void main(){
    vec2 q = gl_PointCoord - 0.5;
    float k = smoothstep(1.0, 0.0, dot(q, q) * 4.0);
    fragColor = vec4(vCol * k, 1.0);
}
"""

LINE_VS = """
#version 330
uniform float uAspect;
in vec2 in_pos;
in float in_a;
out float vA;
void main(){
    gl_Position = vec4(in_pos.x / uAspect, in_pos.y, 0.0, 1.0);
    vA = in_a;
}
"""

LINE_FS = """
#version 330
in float vA;
out vec4 fragColor;
void main(){
    fragColor = vec4(vec3(0.82, 0.92, 1.0) * vA, 1.0);
}
"""

PT_VS = """
#version 330
uniform float uAspect;
in vec2 in_pos;
in float in_size;
in float in_a;
out float vA;
void main(){
    gl_Position = vec4(in_pos.x / uAspect, in_pos.y, 0.0, 1.0);
    gl_PointSize = in_size;
    vA = in_a;
}
"""

PT_FS = """
#version 330
in float vA;
out vec4 fragColor;
void main(){
    vec2 q = gl_PointCoord - 0.5;
    float d = length(q) * 2.0;
    if (d > 1.0) discard;
    float core = smoothstep(0.55, 0.0, d);
    float halo = exp(-d * d * 4.0) * 0.5;
    fragColor = vec4(vec3(0.9, 0.95, 1.0) * (core + halo) * vA * 1.4, 1.0);
}
"""

TXT_VS = """
#version 330
uniform float uAspect;
uniform vec2 uGlyph;
in vec2 in_quad;
in vec2 in_pos;
in float in_glyph;
in float in_a;
out vec2 vUV;
out float vA;
void main(){
    vec2 p = in_pos + in_quad * uGlyph;
    gl_Position = vec4(p.x / uAspect, p.y, 0.0, 1.0);
    vUV = vec2((in_glyph + in_quad.x + 0.5) / 10.0, in_quad.y + 0.5);
    vA = in_a;
}
"""

TXT_FS = """
#version 330
uniform sampler2D uAtlas;
in vec2 vUV;
in float vA;
out vec4 fragColor;
void main(){
    float a = texture(uAtlas, vUV).a * vA;
    fragColor = vec4(vec3(0.85, 0.93, 1.0) * a, 1.0);
}
"""

FS_VS = """
#version 330
out vec2 uv;
void main(){
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

DOWN_FS = """
#version 330
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uThr;
in vec2 uv;
out vec4 fragColor;
void main(){
    vec3 c = texture(uTex, uv + uTexel * vec2(-1.0, -1.0)).rgb;
    c += texture(uTex, uv + uTexel * vec2( 1.0, -1.0)).rgb;
    c += texture(uTex, uv + uTexel * vec2(-1.0,  1.0)).rgb;
    c += texture(uTex, uv + uTexel * vec2( 1.0,  1.0)).rgb;
    c *= 0.25;
    fragColor = vec4(max(c - vec3(uThr), 0.0), 1.0);
}
"""

BLUR_FS = """
#version 330
uniform sampler2D uTex;
uniform vec2 uDir;
in vec2 uv;
out vec4 fragColor;
void main(){
    vec3 c = texture(uTex, uv).rgb * 0.2270270270;
    c += texture(uTex, uv + uDir * 1.3846153846).rgb * 0.3162162162;
    c += texture(uTex, uv - uDir * 1.3846153846).rgb * 0.3162162162;
    c += texture(uTex, uv + uDir * 3.2307692308).rgb * 0.0702702703;
    c += texture(uTex, uv - uDir * 3.2307692308).rgb * 0.0702702703;
    fragColor = vec4(c, 1.0);
}
"""

COMPOSITE_FS = """
#version 330
uniform sampler2D uScene;
uniform sampler2D uBloom1;
uniform sampler2D uBloom2;
uniform sampler2D uCam;
uniform float uCamMix;
uniform float uExposure;
uniform float uTime;
uniform float uAspect;
uniform vec2 uRes;
in vec2 uv;
out vec4 fragColor;

float hash12(vec2 p){
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main(){
    vec2 d = uv - 0.5;
    vec2 off = d * dot(d, d) * 0.02;
    vec3 c;
    c.r = texture(uScene, uv + off).r;
    c.g = texture(uScene, uv).g;
    c.b = texture(uScene, uv - off).b;

    vec3 bl = texture(uBloom1, uv).rgb * 0.65 + texture(uBloom2, uv).rgb * 1.1;
    c += bl;

    // faint background stars (only when the camera image is off)
    float h = hash12(floor(uv * uRes * 0.5));
    float st = step(0.9992, h);
    c += vec3(0.7, 0.82, 1.0) * st * (0.6 + 0.4 * sin(uTime * (1.0 + h * 40.0) + h * 100.0)) * 0.35 * (1.0 - uCamMix);

    c = 1.0 - exp(-c * uExposure);

    if (uCamMix > 0.0) {
        vec3 cam = texture(uCam, vec2(uv.x, 1.0 - uv.y)).rgb;
        cam = pow(cam, vec3(1.15)) * uCamMix;   // a bit darker so the light effects pop
        c = 1.0 - (1.0 - c) * (1.0 - cam);      // screen blend
    }
    float v = smoothstep(1.05, 0.15, length(d * vec2(uAspect, 1.0)));
    c += mix(vec3(0.0), vec3(0.006, 0.010, 0.024), v);
    c *= mix(0.65, 1.0, v);
    c += (hash12(uv * uRes + fract(uTime) * 91.7) - 0.5) * 0.022;
    fragColor = vec4(pow(max(c, 0.0), vec3(0.95)), 1.0);
}
"""


# ----------------------------------------------------------------------------
# CAMERA + HAND TRACKING (background thread)
# ----------------------------------------------------------------------------
def open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    cap = None
    for b in backends:
        cap = cv2.VideoCapture(CAM_INDEX, b)
        if cap.isOpened():
            break
    if cap is None or not cap.isOpened():
        raise SystemExit("Could not open the camera. Change CAM_INDEX at the top of the file.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class HandTracker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.cap = open_camera()
        self.lock = threading.Lock()
        self.running = True
        self.hands = []
        self.frame = None
        self.stamp = 0

    def run(self):
        det = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        while self.running:
            ok, img = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            img = cv2.flip(img, 1)  # mirror, so Left/Right labels match your real hands
            h, w = img.shape[:2]
            disp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # full size, for the background
            sc = 640.0 / w
            small = cv2.resize(img, (640, int(h * sc)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = det.process(rgb)
            out = []
            if res.multi_hand_landmarks:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    pts = np.array([(p.x, p.y) for p in lm.landmark], dtype=np.float32)
                    out.append((hd.classification[0].label, pts))
            with self.lock:
                self.hands = out
                self.frame = disp
                self.stamp += 1
        det.close()
        self.cap.release()

    def snapshot(self):
        with self.lock:
            return list(self.hands), self.frame, self.stamp

    def stop(self):
        self.running = False


# ----------------------------------------------------------------------------
# HAND SLOTS (slot 0 = galaxy hand, slot 1 = network hand)
# ----------------------------------------------------------------------------
class Slot:
    def __init__(self):
        self.label = None
        self.pts = None
        self.pres = 0.0
        self.missing = 0.0
        self.center = np.zeros(2, dtype=np.float32)
        self.size = 0.25
        self.roll = 0.0

    def update(self, raw, dt):
        if raw is not None:
            if self.pts is None or self.pres < 0.02:
                self.pts = raw.copy()
            else:
                self.pts += (raw - self.pts) * (1.0 - math.exp(-dt * 20.0))
            self.missing = 0.0
            target, rate = 1.0, 6.0
        else:
            self.missing += dt
            target, rate = 0.0, 3.0
            if self.label is not None and self.missing > 0.7:
                self.label = None
        self.pres += (target - self.pres) * (1.0 - math.exp(-dt * rate))
        if self.label is None and self.pres < 0.01:
            self.pts = None
            self.pres = 0.0
        if self.pts is not None:
            self.center = self.pts[PALM].mean(axis=0)
            v = self.pts[9] - self.pts[0]
            self.size = max(float(np.hypot(v[0], v[1])), 0.06)
            self.roll = math.atan2(v[1], v[0]) - math.pi / 2.0


def assign_slots(slots, by_label):
    for lab in by_label:
        if any(s.label == lab for s in slots):
            continue
        if len(by_label) == 1:
            live = [s for s in slots if s.label is not None and s.missing < 0.3]
            if live:  # the tracker flipped Left/Right on a single hand, keep it in place
                live[0].label = lab
                continue
        for s in slots:
            if s.label is None:
                s.label = lab
                break


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


# ----------------------------------------------------------------------------
# NETWORK (orbit rings, nodes, lines, numbers) built with numpy each frame
# ----------------------------------------------------------------------------
class Network:
    RINGS, PER = 4, 28
    ADV = 0.046 * (32.0 / 48.0) * 0.68

    def __init__(self):
        r, per = self.RINGS, self.PER
        n = r * per
        self.n_orb = n
        self.ring = np.repeat(np.arange(r), per)
        self.phase = np.tile(np.arange(per) * (2 * np.pi / per), r) + self.ring * 0.7
        self.r0 = np.array([1.15, 1.6, 2.05, 2.5])[self.ring]
        self.speed = np.array([0.6, -0.42, 0.3, -0.22])[self.ring]
        self.incl0 = np.array([1.05, 0.55, 1.25, 0.85])[self.ring]
        self.phi0 = np.array([0.3, 1.9, 3.6, 5.0])[self.ring]
        self.dir = np.where(self.ring % 2 == 0, 1.0, -1.0)

        self.N = 21 + 21 + n
        self.iu = np.triu_indices(self.N, 1)
        grp = np.concatenate([np.zeros(21), np.ones(21), np.full(n, 2)])
        gi, gj = grp[self.iu[0]], grp[self.iu[1]]
        self.allow = ~((gi == gj) & (gi < 2))  # no web between landmarks of the same hand

        self.label_idx = np.concatenate([
            np.array(TIPS),
            21 + np.array(TIPS),
            42 + np.arange(0, n, 2),
        ])
        self.sizes_lm = np.where(np.isin(np.arange(21), TIPS), 8.0, 4.5)

    # --- small geometry helpers: every segment is (x, y, alpha) x 2 ---
    @staticmethod
    def _seg(c, a0, a1, r0, r1, alpha):
        v = np.stack([
            np.stack([c[0] + r0 * np.cos(a0), c[1] + r0 * np.sin(a0)], 1),
            np.stack([c[0] + r1 * np.cos(a1), c[1] + r1 * np.sin(a1)], 1),
        ], axis=1)
        a = np.full((len(a0), 2, 1), alpha, dtype=np.float32)
        return np.concatenate([v, a], axis=2).astype(np.float32)

    def _circle(self, c, R, n, rot, alpha, dash=None, t=0.0):
        k = np.arange(n)
        a0 = k * (2 * np.pi / n) + rot
        a1 = a0 + 2 * np.pi / n
        if dash:
            keep = ((k + int(t * 8)) % dash[0]) < dash[1]
            a0, a1 = a0[keep], a1[keep]
        return self._seg(c, a0, a1, R, R, alpha)

    def _poly(self, c, R, sides, rot, alpha, step=1):
        k = np.arange(sides)
        a0 = k * (2 * np.pi / sides) + rot
        a1 = (k + step) * (2 * np.pi / sides) + rot
        return self._seg(c, a0, a1, R, R, alpha)

    def _glyphs(self, px, py, vals, al, centered=False):
        vals = np.asarray(vals, dtype=np.int64)
        digits = np.stack([vals // 100, (vals // 10) % 10, vals % 10], axis=1).astype(np.float32)
        x0 = px - (self.ADV if centered else 0.0)
        xs = x0[:, None] + np.arange(3)[None, :] * self.ADV
        ys = np.repeat(np.asarray(py)[:, None], 3, axis=1)
        a = np.repeat(np.asarray(al)[:, None], 3, axis=1)
        return np.stack([xs, ys, digits, a], axis=2).reshape(-1, 4).astype(np.float32)

    def build(self, t, L, aL, G, aG, lc, hs, merge, aspect):
        # orbit nodes
        th = self.phase + t * self.speed
        wob = 1.0 + 0.07 * np.sin(3.0 * th + t * 0.8 + self.ring)
        r = self.r0 * wob * (1.0 + 0.4 * merge) * hs
        x, y = r * np.cos(th), r * np.sin(th)
        incl = self.incl0 + 0.25 * np.sin(t * 0.35 + self.ring * 2.0)
        y2, z2 = y * np.cos(incl), y * np.sin(incl)
        phi = self.phi0 + t * 0.12 * self.dir
        X = x * np.cos(phi) - y2 * np.sin(phi)
        Y = x * np.sin(phi) + y2 * np.cos(phi)
        persp = 1.0 / (1.0 - z2 / (hs * 12.0))
        O = np.stack([X * persp, Y * persp], axis=1) + lc
        depth = np.clip(0.5 + z2 / (hs * 7.0), 0.0, 1.0)

        P = np.concatenate([L, G, O]).astype(np.float32)
        A = np.concatenate([
            np.full(21, aL), np.full(21, aG), aL * (0.35 + 0.65 * depth)
        ]).astype(np.float32)
        S = np.concatenate([self.sizes_lm, self.sizes_lm, 2.0 + 3.5 * depth]).astype(np.float32)

        segs = []
        circle_glyphs = []

        # proximity web
        i, j = self.iu
        diff = P[i] - P[j]
        dd = np.sqrt((diff * diff).sum(axis=1))
        T = hs * 0.85 * (1.0 + 0.3 * merge)
        amin = np.minimum(A[i], A[j])
        ok = self.allow & (dd < T) & (amin > 0.02)
        if ok.any():
            i, j, dd, amin = i[ok], j[ok], dd[ok], amin[ok]
            ea = (0.7 * (1.0 - dd / T) ** 1.4 * amin).astype(np.float32)
            v = np.stack([P[i], P[j]], axis=1)
            a = np.repeat(ea[:, None, None], 2, axis=1)
            segs.append(np.concatenate([v, a], axis=2))

        # skeletons
        for off, al in ((0, aL), (21, aG)):
            if al > 0.02:
                v = P[off:off + 21][HAND_CONN]
                a = np.full((len(HAND_CONN), 2, 1), 0.85 * al, dtype=np.float32)
                segs.append(np.concatenate([v, a], axis=2))

        # magic circle around the palm
        if aL > 0.02:
            R = hs * 3.0 * (1.0 + 0.3 * merge)
            pulse = 0.85 + 0.15 * math.sin(t * 1.7)
            ab = aL * pulse

            # outer dashed dial + tick marks
            n = 96
            k = np.arange(n)
            ang = k * (2 * np.pi / n) + t * 0.2
            keep = ((k + int(t * 8)) % 6) < 4
            segs.append(self._seg(lc, ang[keep], ang[keep] + 2 * np.pi / n * 0.85, R, R, 0.40 * ab))
            k = np.arange(72)
            at = k * (2 * np.pi / 72) - t * 0.15
            segs.append(self._seg(lc, at, at, R * 1.03, R * np.where(k % 6 == 0, 1.12, 1.06), 0.32 * ab))

            # solid rings
            segs.append(self._circle(lc, 0.88 * R, 160, 0.0, 0.50 * ab))
            segs.append(self._circle(lc, 0.70 * R, 128, 0.0, 0.40 * ab))
            segs.append(self._circle(lc, 0.52 * R, 72, -t * 0.3, 0.45 * ab, dash=(4, 3), t=t))
            segs.append(self._circle(lc, 0.30 * R, 64, t * 0.4, 0.35 * ab))

            # rotating geometry: hexagram, pentagram, two squares
            segs.append(self._poly(lc, 0.70 * R, 3, t * 0.25, 0.55 * ab))
            segs.append(self._poly(lc, 0.70 * R, 3, t * 0.25 + np.pi / 3, 0.55 * ab))
            segs.append(self._poly(lc, 0.52 * R, 5, -t * 0.35, 0.50 * ab, step=2))
            segs.append(self._poly(lc, 0.88 * R, 4, t * 0.15, 0.35 * ab))
            segs.append(self._poly(lc, 0.88 * R, 4, t * 0.15 + np.pi / 4, 0.35 * ab))

            # radial spokes between the two big rings
            k = np.arange(36)
            sp = k * (2 * np.pi / 36) + t * 0.1
            segs.append(self._seg(lc, sp, sp, 0.70 * R, 0.88 * R, 0.28 * ab))

            # numbers sitting on the rings
            step = int(t * 0.8)
            for rr, nlab, rot in ((0.79 * R, 24, t * 0.12), (0.61 * R, 12, -t * 0.18), (0.41 * R, 8, t * 0.25)):
                k = np.arange(nlab)
                an = k * (2 * np.pi / nlab) + rot
                px = lc[0] + rr * np.cos(an)
                py = lc[1] + rr * np.sin(an)
                vals = ((k * 7919 + (step + k // 3) * 104729) ^ (step * 31 + k)) % 1000
                al = aL * 0.75 * (0.65 + 0.35 * np.sin(t * 2.0 + k))
                circle_glyphs.append(self._glyphs(px, py, vals, al, centered=True))

        lines = (np.concatenate(segs).reshape(-1, 3).astype(np.float32)
                 if segs else np.zeros((0, 3), dtype=np.float32))

        pts = np.stack([P[:, 0], P[:, 1], S, A], axis=1)
        pts = pts[A > 0.02].astype(np.float32)

        # numbers on fingertips and orbit nodes
        li = self.label_idx
        la = A[li]
        keep = la > 0.06
        li, la = li[keep], la[keep]
        vals = np.zeros(len(li), dtype=np.int64)
        for n_, k_ in enumerate(li):
            if k_ < 42:  # fingertip: show live screen coordinates
                tip = k_ % 21
                px, py = P[k_]
                nx = (px / aspect + 1.0) * 0.5
                ny = (py + 1.0) * 0.5
                vals[n_] = int(np.clip(nx if (tip // 4) % 2 == 0 else ny, 0.0, 0.999) * 1000)
            else:  # orbit node: number that keeps changing
                o = k_ - 42
                st_ = int(t * 0.9 + o * 0.173)
                vals[n_] = ((o * 7919 + st_ * 104729) ^ (st_ * 31)) % 1000
        glyph_list = list(circle_glyphs)
        if len(li):
            glyph_list.append(self._glyphs(P[li, 0] + 0.016, P[li, 1] + 0.022, vals, la * 0.9))
        glyphs = (np.concatenate(glyph_list) if glyph_list
                  else np.zeros((0, 4), dtype=np.float32))
        return lines, pts, glyphs


# ----------------------------------------------------------------------------
# GL HELPERS
# ----------------------------------------------------------------------------
def setu(prog, **kw):
    for k, v in kw.items():
        try:
            prog[k].value = v
        except KeyError:
            pass


def make_target(ctx, w, h):
    tex = ctx.texture((w, h), 4, dtype="f2")
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    return tex, ctx.framebuffer(color_attachments=[tex])


def build_atlas(ctx):
    pygame.font.init()
    cw, ch = 32, 48
    try:
        font = pygame.font.SysFont("consolas,menlo,dejavusansmono,couriernew,monospace", 38)
    except Exception:
        font = pygame.font.Font(None, 46)
    surf = pygame.Surface((cw * 10, ch), pygame.SRCALPHA, 32)
    for n in range(10):
        g = font.render(str(n), True, (255, 255, 255))
        surf.blit(g, g.get_rect(center=(n * cw + cw // 2, ch // 2)))
    data = pygame.image.tostring(surf, "RGBA", True)
    tex = ctx.texture((cw * 10, ch), 4, data)
    tex.build_mipmaps()
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    return tex


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG)
    flags = pygame.OPENGL | pygame.DOUBLEBUF
    size = (WIN_W, WIN_H)
    if FULLSCREEN:
        flags |= pygame.FULLSCREEN
        size = (0, 0)
    try:
        pygame.display.set_mode(size, flags, vsync=1)
    except Exception:
        pygame.display.set_mode(size, flags)
    W, H = pygame.display.get_surface().get_size()
    aspect = W / H

    ctx = moderngl.create_context()
    ctx.enable(moderngl.PROGRAM_POINT_SIZE)
    ctx.blend_func = moderngl.ONE, moderngl.ONE

    # programs
    p_gal = ctx.program(vertex_shader=GALAXY_VS, fragment_shader=GALAXY_FS)
    p_line = ctx.program(vertex_shader=LINE_VS, fragment_shader=LINE_FS)
    p_pt = ctx.program(vertex_shader=PT_VS, fragment_shader=PT_FS)
    p_txt = ctx.program(vertex_shader=TXT_VS, fragment_shader=TXT_FS)
    p_down = ctx.program(vertex_shader=FS_VS, fragment_shader=DOWN_FS)
    p_blur = ctx.program(vertex_shader=FS_VS, fragment_shader=BLUR_FS)
    p_comp = ctx.program(vertex_shader=FS_VS, fragment_shader=COMPOSITE_FS)

    # buffers
    net = Network()
    max_line_verts = 2 * 12000
    line_vbo = ctx.buffer(reserve=max_line_verts * 3 * 4, dynamic=True)
    pt_vbo = ctx.buffer(reserve=net.N * 4 * 4, dynamic=True)
    txt_vbo = ctx.buffer(reserve=1024 * 4 * 4, dynamic=True)
    quad_vbo = ctx.buffer(np.array([-.5, -.5, .5, -.5, -.5, .5, .5, .5], dtype="f4").tobytes())

    vao_gal = ctx.vertex_array(p_gal, [])
    vao_line = ctx.vertex_array(p_line, [(line_vbo, "2f 1f", "in_pos", "in_a")])
    vao_pt = ctx.vertex_array(p_pt, [(pt_vbo, "2f 1f 1f", "in_pos", "in_size", "in_a")])
    vao_txt = ctx.vertex_array(p_txt, [(quad_vbo, "2f", "in_quad"),
                                       (txt_vbo, "2f 1f 1f/i", "in_pos", "in_glyph", "in_a")])
    vao_fs = ctx.vertex_array(p_down, [])
    vao_blur = ctx.vertex_array(p_blur, [])
    vao_comp = ctx.vertex_array(p_comp, [])

    atlas = build_atlas(ctx)

    # render targets
    scene_tex, scene_fbo = make_target(ctx, W, H)
    w1, h1 = max(W // 2, 1), max(H // 2, 1)
    w2, h2 = max(W // 4, 1), max(H // 4, 1)
    a1_tex, a1_fbo = make_target(ctx, w1, h1)
    b1_tex, b1_fbo = make_target(ctx, w1, h1)
    a2_tex, a2_fbo = make_target(ctx, w2, h2)
    b2_tex, b2_fbo = make_target(ctx, w2, h2)

    cam_tex = ctx.texture((2, 2), 3, bytes(12))
    cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    cam_size = (2, 2)

    def down(src, dst, texel, thr):
        dst.use()
        src.use(0)
        setu(p_down, uTex=0, uTexel=texel, uThr=thr)
        vao_fs.render(moderngl.TRIANGLES, vertices=3)

    def blur(src, dst, direction):
        dst.use()
        src.use(0)
        setu(p_blur, uTex=0, uDir=direction)
        vao_blur.render(moderngl.TRIANGLES, vertices=3)

    tracker = HandTracker()
    tracker.start()

    slots = [Slot(), Slot()]  # 0 = galaxy hand, 1 = network hand
    merge = 0.0
    n_particles = PARTICLES
    exposure = 1.4
    show_cam = True
    last_stamp = -1

    clock = pygame.time.Clock()
    t0 = time.perf_counter()
    last = t0
    running = True

    while running:
        now = time.perf_counter()
        dt = min(now - last, 0.1)
        last = now
        t = now - t0

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                ch = ev.unicode
                if ev.key == pygame.K_ESCAPE or ch in ("q", "Q"):
                    running = False
                elif ch in ("c", "C"):
                    show_cam = not show_cam
                elif ch == "]":
                    n_particles = int(min(n_particles * 1.5, MAX_PARTICLES))
                elif ch == "[":
                    n_particles = int(max(n_particles / 1.5, 100_000))
                elif ch == "=":
                    exposure *= 1.15
                elif ch == "-":
                    exposure /= 1.15

        # hands -> aspect-corrected space (x in -aspect..aspect, y in -1..1, y up)
        raw_hands, frame, stamp = tracker.snapshot()
        by_label = {}
        for lab, pts in raw_hands:
            if lab in by_label:
                lab = "Left" if lab == "Right" else "Right"
            sp = np.empty_like(pts)
            sp[:, 0] = (pts[:, 0] * 2.0 - 1.0) * aspect
            sp[:, 1] = 1.0 - pts[:, 1] * 2.0
            by_label[lab] = sp
        assign_slots(slots, by_label)
        for s in slots:
            s.update(by_label.get(s.label) if s.label else None, dt)
        g, l = slots

        if show_cam and frame is not None and stamp != last_stamp:
            fh, fw = frame.shape[:2]
            if (fw, fh) != cam_size:
                cam_tex.release()
                cam_tex = ctx.texture((fw, fh), 3)
                cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                cam_size = (fw, fh)
            cam_tex.write(frame.tobytes())
        last_stamp = stamp

        # merge amount
        both = g.pts is not None and l.pts is not None and g.pres > 0.3 and l.pres > 0.3
        if both:
            d = float(np.hypot(*(g.center - l.center)))
            hs_avg = 0.5 * (g.size + l.size)
            mt = 1.0 - smoothstep(MERGE_NEAR * hs_avg, MERGE_FAR * hs_avg, d)
        else:
            mt = 0.0
        merge += (mt - merge) * (1.0 - math.exp(-dt * 5.0))

        gc = g.center.copy()
        lc = l.center.copy()
        if g.pts is not None and l.pts is not None:
            mid = 0.5 * (g.center + l.center)
            gc = gc + (mid - gc) * merge
            lc = lc + (mid - lc) * merge

        # ---- scene pass ----
        scene_fbo.use()
        scene_fbo.clear(0.0, 0.0, 0.0, 1.0)
        ctx.enable(moderngl.BLEND)

        if g.pts is not None and g.pres > 0.004:
            ease = 1.0 - (1.0 - g.pres) ** 3
            scale = g.size * 3.0 * (1.0 + 0.5 * merge) * (0.2 + 0.8 * ease) * (1.0 + 0.025 * math.sin(t * 1.3))
            alpha = BASE_ALPHA * (3_000_000.0 / n_particles)
            setu(p_gal, uTime=t, uCenter=(float(gc[0]), float(gc[1])), uScale=float(scale),
                 uRoll=float(g.roll * 0.8), uAspect=aspect, uAlpha=alpha,
                 uPresence=float(g.pres * (1.0 + 0.5 * merge)), uSpin=1.0 + 0.8 * merge)
            vao_gal.render(moderngl.POINTS, vertices=n_particles)

        aL = l.pres if l.pts is not None else 0.0
        aG = g.pres * merge if g.pts is not None else 0.0
        if aL > 0.01:
            Lp = l.pts
            Gp = g.pts if g.pts is not None else np.zeros((21, 2), dtype=np.float32)
            hs = l.size + (0.5 * (l.size + g.size) - l.size) * merge if g.pts is not None else l.size
            lines, pts, glyphs = net.build(t, Lp, aL, Gp, aG, lc, hs, merge, aspect)

            setu(p_line, uAspect=aspect)
            setu(p_pt, uAspect=aspect)
            setu(p_txt, uAspect=aspect, uGlyph=(0.046 * 32.0 / 48.0, 0.046), uAtlas=0)

            nv = min(len(lines), max_line_verts)
            if nv:
                line_vbo.write(lines[:nv].tobytes())
                vao_line.render(moderngl.LINES, vertices=nv)
            if len(pts):
                pt_vbo.write(pts.tobytes())
                vao_pt.render(moderngl.POINTS, vertices=len(pts))
            ng = min(len(glyphs), 1024)
            if ng:
                txt_vbo.write(glyphs[:ng].tobytes())
                atlas.use(0)
                vao_txt.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=ng)

        # ---- bloom ----
        ctx.disable(moderngl.BLEND)
        down(scene_tex, a1_fbo, (1.0 / W, 1.0 / H), 0.12)
        blur(a1_tex, b1_fbo, (1.0 / w1, 0.0))
        blur(b1_tex, a1_fbo, (0.0, 1.0 / h1))
        down(a1_tex, a2_fbo, (1.0 / w1, 1.0 / h1), 0.0)
        for _ in range(2):
            blur(a2_tex, b2_fbo, (1.0 / w2, 0.0))
            blur(b2_tex, a2_fbo, (0.0, 1.0 / h2))

        # ---- composite to screen ----
        ctx.screen.use()
        scene_tex.use(0)
        a1_tex.use(1)
        a2_tex.use(2)
        cam_tex.use(3)
        setu(p_comp, uScene=0, uBloom1=1, uBloom2=2, uCam=3,
             uCamMix=0.8 if show_cam else 0.0, uExposure=exposure,
             uTime=t, uAspect=aspect, uRes=(float(W), float(H)))
        vao_comp.render(moderngl.TRIANGLES, vertices=3)

        pygame.display.flip()
        clock.tick()
        pygame.display.set_caption(
            f"HAND GALAXY   {clock.get_fps():.0f} fps   {n_particles / 1e6:.1f}M particles   "
            f"hands: {sum(1 for s in slots if s.pts is not None and s.pres > 0.3)}   "
            f"camera background: {'ON' if show_cam else 'OFF'} (C)"
        )

    tracker.stop()
    pygame.quit()


if __name__ == "__main__":
    main()