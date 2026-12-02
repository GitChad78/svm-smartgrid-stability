"""
Smart Grid Stability Research Timeline (2018-2026)
Author: Pablo Soham | Don Bosco Symposium on AI in Education 2026
Output: review_figures/smart_grid_timeline_2018_2026.png (400 DPI)
Run:    python review_figures/fig_timeline.py
"""
import matplotlib
matplotlib.use('Agg')          # change to 'TkAgg'/'QtAgg' (or remove) to use plt.show() interactively
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

os.makedirs('review_figures', exist_ok=True)
plt.rcParams['font.family'] = 'DejaVu Sans'

# colour ramps: (fill, border, title text, body text)
RAMP = {
    'gray':   ('#F1EFE8', '#5F5E5A', '#444441', '#5F5E5A'),
    'purple': ('#EEEDFE', '#534AB7', '#3C3489', '#534AB7'),
    'blue':   ('#E6F1FB', '#185FA5', '#0C447C', '#185FA5'),
    'green':  ('#EAF3DE', '#3B6D11', '#27500A', '#3B6D11'),
    'coral':  ('#FAECE7', '#993C1D', '#712B13', '#993C1D'),
    'red':    ('#FCEBEB', '#A32D2D', '#791F1F', '#A32D2D'),
    'teal':   ('#E1F5EE', '#0F6E56', '#085041', '#0F6E56'),
    'amber':  ('#FAEEDA', '#854F0B', '#633806', '#854F0B'),
}
INK, MUTED, LINE = '#2C2C2A', '#5F5E5A', '#B4B2A9'
TITLE_FS, BODY_FS = 8.8, 7.2

fig = plt.figure(figsize=(6.8, 8.06), dpi=400, facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 680); ax.set_ylim(806, 0); ax.axis('off')

def rbox(x, y, w, h, fc, ec, dashed=False, r=8, z=2):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2*r, h - 2*r,
                 boxstyle=f'round,pad={r}', fc=fc, ec=ec, lw=0.8, zorder=z,
                 ls=(0, (5, 4)) if dashed else '-'))

def card(x, y, ramp, title, line1, line2, w=290):
    fc, ec, tc, sc = RAMP[ramp]
    rbox(x, y, w, 72, fc, ec)
    ax.text(x + 16, y + 22, title, fontsize=TITLE_FS, fontweight='bold', color=tc, va='center', zorder=3)
    ax.text(x + 16, y + 42, line1, fontsize=BODY_FS, color=sc, va='center', zorder=3)
    ax.text(x + 16, y + 60, line2, fontsize=BODY_FS, color=sc, va='center', zorder=3)

# column headers
ax.text(165, 26, 'Methodology advances', ha='center', va='center', fontsize=TITLE_FS, fontweight='bold', color=INK)
ax.text(515, 26, 'Datasets & benchmarks', ha='center', va='center', fontsize=TITLE_FS, fontweight='bold', color=INK)

# central spine + arrow
ax.plot([340, 340], [50, 640], color=LINE, lw=1.5, zorder=1)
ax.annotate('', xy=(340, 657), xytext=(340, 630), arrowprops=dict(arrowstyle='->', color=LINE, lw=1.5))

# year pills
for y, yr in [(50,'2018'), (136,'2020'), (222,'2021'), (308,'2023'), (394,'2024'), (480,'2025'), (566,'2026')]:
    rbox(314, y + 24, 52, 24, '#F7F6F2', LINE, r=12, z=3)
    ax.text(340, y + 36, yr, ha='center', va='center', fontsize=TITLE_FS, fontweight='bold', color=INK, zorder=4)

# cards  (L = methodology column, R = datasets & benchmarks column)
L, R = 20, 370
card(R,  50, 'gray',   'UCI dataset introduced',         'Arzamasov et al.',                    '4-node star network · 10,000 instances')
card(L, 136, 'purple', 'XAI for grid stability',         'SHAP frameworks applied to SVM',      'Fault detection')
card(R, 222, 'blue',   'First systematic ML comparison', 'Bashir et al. · SVM vs 5 classifiers','~95.8% accuracy')
card(R, 308, 'green',  'Data balancing & hybrids',       'Zhang + Hinz & Dressel · SMOTF',      'MLP/XGB mix · ~97% accuracy')
card(L, 394, 'coral',  'ANN+SVM fusion model',           'Sreelakshmi et al. · Hybrid approach','98.92% accuracy')
card(R, 394, 'green',  'DNN exceeds 99% accuracy',       'Lahon et al. · DNN vs SVM-RBF',       '99.5% achieved')
card(L, 480, 'red',    'StarNet & B0-SVM',               'Ahmed + Danach · 98.94% / 96.00%',    'Cross-dataset val.')
card(L, 566, 'teal',   'Inference benchmarking',         'Soham (this paper) · SVM: 0.074 ms',  '387× faster than RF')

# future directions
fc, ec, tc, sc = RAMP['amber']
rbox(20, 662, 640, 64, fc, ec, dashed=True)
ax.text(36, 684, 'Future directions', fontsize=TITLE_FS, fontweight='bold', color=tc, va='center', zorder=3)
for x, t in [(36, '→ Real PMU data'), (236, '→ LSTM time-series'), (436, '→ XAI regulation')]:
    ax.text(x, 708, t, fontsize=BODY_FS, color=sc, va='center', zorder=3)

# legend
legend = [(20,752,'gray','Dataset / benchmark'), (190,752,'blue','Classical ML'),
          (320,752,'green','Deep learning'),     (460,752,'coral','Hybrid architectures'),
          (20,776,'purple','Explainability (XAI)'), (190,776,'red','Ensemble methods'),
          (360,776,'teal','Deployment analysis')]
for x, y, r, label in legend:
    rbox(x, y, 12, 12, RAMP[r][0], RAMP[r][1], r=2)
    ax.text(x + 18, y + 6, label, fontsize=BODY_FS, color=MUTED, va='center')

plt.savefig('review_figures/smart_grid_timeline_2018_2026.png', dpi=400, facecolor='white', bbox_inches='tight', pad_inches=0.1)
plt.show()
