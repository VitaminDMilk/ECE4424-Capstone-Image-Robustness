"""Fill the course's supplied PowerPoint poster template with real pilot data."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT.parent / 'Poster Template ECE 4424 _ CS 4824.pptx'
METRICS = ROOT/'results/metrics.csv'
rows = list(csv.DictReader(open(METRICS, newline='')))

def acc(name, kind, level):
    return float(next(r['accuracy'] for r in rows if r['model']==name and r['corruption']==kind and int(r['severity']) == level)) * 100

colors = {'HOG + linear SVM':'#008B8D','Pixel RBF SVM':'#C76D36','Tiny CNN':'#24679E','Pixel SVM (raw)':'#8A6294'}
fig, axs = plt.subplots(1, 2, figsize=(15.6,4.3), sharey=True)
for j, kind in enumerate(['blur','noise']):
    for name in ['HOG + linear SVM','Pixel RBF SVM','Tiny CNN','Pixel SVM (raw)']:
        vals = [acc(name,'clean',0)] + [acc(name,kind,l) for l in [1,2,3]]
        axs[j].plot([0,1,2,3],vals,marker='o',lw=2.6,markersize=5.6,
                    label=name, color=colors[name], linestyle='--' if name=='Pixel SVM (raw)' else '-')
    axs[j].set_xlabel('Corruption severity (0 = clean)', fontsize=14)
    axs[j].set_xticks([0,1,2,3])
    axs[j].set_title('Gaussian blur' if kind=='blur' else 'Gaussian noise', fontsize=18, weight='bold')
    axs[j].grid(alpha=.15)
    axs[j].tick_params(labelsize=13)
axs[0].set_ylim(0,104)
axs[0].set_ylabel('Test accuracy (%)',fontsize=15)
handles, labels=axs[1].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(.5,-.025))
fig.subplots_adjust(left=.06,right=.99,bottom=.20,top=.89,wspace=.15)
fig.savefig(ROOT/'figures/poster_robustness.png',dpi=190,facecolor='white')
plt.close(fig)

p = Presentation(str(TEMPLATE))
slide = p.slides[0]

def text_shape(index, value, font_pt=None, color=None, bold=None):
    sh = slide.shapes[index]
    tf = sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Pt(0); tf.margin_right=Pt(0)
    tf.margin_top = Pt(0); tf.margin_bottom=Pt(0)
    for i,line in enumerate(value.split('\n')):
        para = tf.paragraphs[0] if i==0 else tf.add_paragraph()
        para.text = line
        para.space_after=Pt(0)
        if font_pt:
            for run in para.runs:
                run.font.size = Pt(font_pt)
                if color: run.font.color.rgb = RGBColor(*color)
                if bold is not None: run.font.bold=bold
    return sh

dark=(25,60,60); grey=(64,86,83)
text_shape(2, 'When Image Quality Degrades: Which Classifier Fails?', 49, dark, True)
text_shape(4, 'David Dai   |   Computer vision   |   Experimental application   |   Corruption / distribution shift', 26, grey)
text_shape(6, 'Clean accuracy hid a severe failure: a scaled SVM fell to ~10%.', 59, dark, True)
text_shape(7, 'Early evidence: 360 held-out 8x8 digit images under synthetic blur and noise; not natural-camera imagery.', 27,grey)
text_shape(9, 'User: vision engineer choosing a classifier.', 28,dark)
text_shape(10, 'Decision: clean accuracy alone vs. robustness.', 28,dark)
text_shape(11, 'Risk: a model that looks accurate on clean data may fail when image quality changes [1].', 27,dark)
text_shape(15, 'Scaled pixel SVM: 99.2% clean vs. 10.3% at severe noise; raw-pixel SVM: 84.7% at the same noise. Single split (n=360).', 27,dark)
text_shape(17, 'Built: HOG + linear SVM, pixel RBF SVM, tiny CNN; plus raw-pixel SVM ablation.', 27,dark)
text_shape(18, 'Data: 1,797 UCI-derived 8x8 handwritten digit images [2].', 28,dark)
text_shape(19, 'Eval: clean-only training; stratified 80/20 train/test; same 360 test images at 3 blur and 3 noise levels; accuracy + macro-F1.', 25,dark)
text_shape(20, 'Done: 4 model configurations, 28 model-condition evaluations, severity curves, failure matrices.', 27,dark)
text_shape(22, 'Only one split/seed and 8x8 digits; synthetic corruptions are not camera-realistic. The scaling effect is diagnostic, not a proven causal mechanism. No claim about deployment.', 28,dark)
text_shape(24, 'Next: standardized CIFAR-10-C conditions; repeat seeds; test why scaling changes SVM failures.\nClass link: reliability under distribution shift and verification.', 26,dark)
text_shape(25, 'Sources: [1] Hendrycks & Dietterich, ICLR 2019; [2] scikit-learn load_digits / UCI; [3] Dalal & Triggs, CVPR 2005.  |  Code + results: separate ZIP  |  AI-assisted drafting: ChatGPT', 19,grey)
# Empty out the two instructional figure placeholders, then overlay actual chart.
text_shape(13,'')
text_shape(14,'')
slide.shapes.add_picture(str(ROOT/'figures/poster_robustness.png'), Inches(1.35), Inches(7.57), width=Inches(18.2), height=Inches(4.95))
out = ROOT/'Milestone_Poster_David_Dai.pptx'
p.save(str(out))
print(out)
