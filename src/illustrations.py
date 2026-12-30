"""Paper figures derived from the measurements. Requires the inputs for the image panels."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np
from benchmark import ROOT, RESULTS, city, real_pairs
from adaptive import phase, window, register, sample

FIG = ROOT / 'figures'
plt.rcParams.update({'font.size':9, 'text.color':'#152b40', 'axes.labelcolor':'#152b40',
                     'axes.spines.top':False, 'axes.spines.right':False})


def save(fig, name):
    fig.savefig(FIG/(name+'.png'), dpi=290, bbox_inches='tight', pad_inches=.025)
    plt.close(fig)


def panels(axs, items):
    for ax, (title, array, cm) in zip(axs, items):
        ax.imshow(array, cmap=cm, interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(title, fontsize=9, pad=5)


def synthetic():
    d = city(131)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2), layout='constrained')
    panels(axes, [('Первая дата', d['a'], 'gray'), ('Вторая дата', d['b'], 'gray'),
                  ('Высота кровель', d['height_a'], 'viridis'), ('Изменения', d['mask'], 'gray_r')])
    save(fig,'city')
    d = city(129)
    a, b = [d[k].astype('f') for k in ('a','b')]
    fa, fb = [np.fft.fftshift(np.fft.fft2((v-v.mean())*window(len(v)))) for v in (a,b)]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2), layout='constrained')
    panels(axes[:3], [('Логарифм амплитуды', np.log1p(abs(fa)), 'inferno'),
                     ('Фаза первого кадра', np.angle(fa)[152:232,152:232], 'twilight'),
                     ('Разность фаз', np.angle(fb*fa.conj())[152:232,152:232], 'twilight')])
    ax = axes[-1]
    c = phase(a,b, surface=True)
    ax.imshow(c,extent=(-20.5,20.5,20.5,-20.5),cmap='inferno',interpolation='nearest')
    u, _ = phase(a,b)
    ax.scatter(*u, s=74, edgecolors='white', facecolors='none', linewidths=.7)
    ax.set_xticks([-16,0,16])
    ax.set_yticks([-16,0,16])
    ax.set_title('Пик корреляции', fontsize=9, pad=5)
    ax.tick_params(labelsize=7)
    save(fig,'spectra')
    print('129 true/estimated', d['H'][:2,2],u)


def landmarks():
    with (RESULTS/'landmarks.csv').open() as f:
        marks = list(csv.DictReader(f))
    out = []
    fig, axes = plt.subplots(2, 3, figsize=(7.0,3.8), layout='constrained')
    for scene, a,b, _ in real_pairs('side'):
        subset = [r for r in marks if r['scene']==scene]
        if not subset:
            continue
        for row in subset:
            x,y,u,v = [int(row[k]) for k in ('x_a','y_a','x_b','y_b')]
            out.append((scene,x,y,u,v))
        if scene in ('4015.png','4029.png'):
            j = int(scene=='4029.png')
            x0,y0 = [(470,465),(330,339)][j]
            imgs = []
            for im in (a,b):
                sl = im[y0:y0+240,x0:x0+240]
                imgs.append(cv.normalize(cv.cvtColor(sl,cv.COLOR_BGR2GRAY),None,0,255,cv.NORM_MINMAX))
            panels(axes[j,:2], [(f'{scene[:-4]}, первая дата', imgs[0], 'gray'),
                                 ('Вторая дата',imgs[1],'gray')])
            ax = axes[j,2]
            for i,r in enumerate(subset):
                x,y,u,v = [int(r[k]) for k in ('x_a','y_a','x_b','y_b')]
                if not (x0<=x<x0+240 and y0<=y<y0+240):
                    continue
                for axis,xx,yy in ((axes[j,0],x,y),(axes[j,1],u,v)):
                    axis.scatter(xx-x0,yy-y0,facecolors='none',edgecolors='#ffd642',s=55,lw=1)
                    offset = -20 if xx-x0 > 214 else 9
                    axis.text(xx-x0+offset,yy-y0-8,str(i+1),weight='bold',color='#ffe34c')
                ax.plot([0,u-x],[0,v-y],color='#147663',alpha=.6)
                ax.scatter(u-x,v-y,s=20,color='#147663')
            ax.axvline(0,color='#87929e',lw=.6)
            ax.axhline(0,color='#87929e',lw=.6)
            ax.set(xlim=(-10,10),ylim=(10,-10),aspect='equal',xticks=[-10,0,10],yticks=[-10,0,10])
            ax.set_title('Смещение, пикс.',fontsize=9)
        if len(out)==len(marks):
            break
    assert len(out)==len(marks)
    save(fig, 'landmarks')
    print('landmarks median', np.median([np.hypot(u-x,v-y) for _,x,y,u,v in out]))


def real_errors():
    from statistics_report import read, counts, dice
    from benchmark import full
    from adaptive import grid
    from experiment import ROI, distance
    from matplotlib.colors import ListedColormap
    records = read('side')
    methods = ('phase','adaptive')
    rows = [[r for r in records if r['method']==k] for k in methods]
    delta = dice(counts(rows[1]))-dice(counts(rows[0]))
    scenes = [rows[0][i]['scene'] for i in [delta.argmax(),delta.argmin()]]
    fig, axes = plt.subplots(2, 4, figsize=(7.1,3.8),layout='constrained')
    cm = ListedColormap(['#ffffff','#e5923d','#303451','#007964'])
    for scene, a,b, mask in real_pairs('side'):
        if scene not in scenes:
            continue
        idx = scenes.index(scene)
        truth = mask[ROI]
        codes = []
        for j,key in enumerate(methods):
            with np.load(ROOT/'tmp'/'side'/(scene+key+'.npz')) as file:
                corrected = sample(b,full(grid(512)+file['delta']))
            gray = lambda im: cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype('f')
            pred = distance(gray(a),gray(corrected))>=.90
            code = truth.astype(int)*2+pred
            _,fp,fn,tp = np.bincount(code.ravel(),minlength=4)
            expected=next(r for r in rows[j] if r['scene']==scene)
            assert (tp,fp,fn)==tuple(int(expected[k]) for k in ('tp','fp','fn'))
            codes.append(code)
        low, high = np.percentile(np.stack([a[ROI], b[ROI]]), [.5,99.5])
        for j,(im,title) in enumerate(zip([a[ROI],b[ROI],*codes],
                            ['Первая дата','Вторая дата','Единый перенос','Выбор модели'])):
            ax=axes[idx,j]
            if j<2:
                ax.imshow(np.clip((cv.cvtColor(im,cv.COLOR_BGR2RGB)-low)/(high-low),0,1))
            else:
                ax.imshow(im,vmin=0,vmax=3,cmap=cm,interpolation='nearest')
            if idx==0:
                ax.set_title(title,fontsize=9)
            if j==0:
                ax.set_ylabel(scene[:-4],fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_color('#aab4bc')
    save(fig,'side_errors')


def errors():
    with (RESULTS/'city.csv').open() as f:
        data = list(csv.DictReader(f))
    fig,axes = plt.subplots(1,2,figsize=(7.1,2.4),layout='constrained')
    names=['raw','phase','SIFT','ORB','ECC','adaptive']
    labels=['Исходные','Фазы','SIFT','ORB','ECC','Выбор']
    for ax,key,title in zip(axes,('ground','roof'),('Поверхность земли','Кровли')):
        for j,name in enumerate(names):
            vals=[float(r[key]) for r in data if r['regime']=='oblique' and r['method']==name]
            assert len(vals)==96
            lo,mid,hi=np.percentile(vals,[25,50,75])
            color='#087765' if j==5 else '#365d85'
            ax.plot([lo,hi],[j,j],lw=3,color=color,alpha=.6,solid_capstyle='round')
            ax.scatter(mid,j,color=color,s=28)
        ax.set_yticks(range(6),labels)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.grid(axis='x',alpha=.25)
        ax.set_xlabel('Ошибка, пикс.')
        ax.set_title(title,fontsize=10)
    save(fig,'surfaces')


if __name__ == '__main__':
    synthetic()
    landmarks()
    errors()
    real_errors()
