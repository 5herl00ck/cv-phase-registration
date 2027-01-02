"""Paper figures from RGB crops, point labels and tabulated measurements."""
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1]/'tmp'/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
from urban_stats import TYPES,CODES,METHODS
from urban_data import read, pair, OUT
from urban_registration import methods


colors = dict(R='#be4a20', C='#176e93', M='#735096', O='#43804f')
names = dict(R='Регулярная',C='Компактная',M='Смешанная',O='Открытая')
mn = ['Исходные','Фазы','SIFT','ORB','ECC','Выбор','SGBM','Поиск']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#152b44','axes.titlecolor':'#152b44',
                     'font.family':'DejaVu Sans','axes.titlesize':10.5})
out = OUT/'figures'
out.mkdir(exist_ok=True)
stroke = [pe.withStroke(linewidth=2,foreground='#151a23')]
def finish(f,key):
    f.savefig(out/(key+'.png'),dpi=280,bbox_inches='tight',pad_inches=.05)
    plt.close(f)


def plan():
    f,ax=plt.subplots(figsize=(8,4.35))
    annotated = {int(r['scene']) for r in read('landmarks')}
    for i,c in enumerate(TYPES):
        x=i%10+(i//100)*10.25
        y=9-(i%100)//10
        ax.add_patch(Rectangle((x-.46,y-.46),.92,.92,facecolor=colors[c]))
        ax.text(x,y,str(i),ha='center',va='center',color='white',fontsize=7.6)
        if i in annotated:
            ax.plot(x+.29,y+.30,'o',color='white',ms=2.3)
    ax.set_xlim(-.5,19.75)
    ax.set_ylim(-.5,9.5)
    ax.set_aspect('equal')
    ax.axis('off')
    for x,label in [(4.5,'Западный сектор'),(14.75,'Восточный сектор')]:
        ax.text(x,9.7,label,ha='center',va='bottom',fontsize=11)
    ax.legend(handles=[Line2D([],[],marker='s',ls='',color=colors[c],ms=9,
                 label=f'{names[c]} ({TYPES.count(c)})') for c in CODES],loc='upper center',
                 bbox_to_anchor=(.5,0),ncol=4,frameon=False,handlelength=1,columnspacing=1.5)
    finish(f,'plan')


def examples():
    f,axes=plt.subplots(2,4,figsize=(8,4.1))
    for col,i in enumerate([11,126,52,50]):
        for t,im in enumerate(pair(i)):
            ax=axes[t,col]
            ax.imshow(im[:,:,::-1])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if t==0:
                ax.set_title(names[TYPES[i]]+' · '+str(i),color=colors[TYPES[i]])
            if col==0:
                ax.set_ylabel(['20.07.2022','02.01.2023'][t])
            for j,r in enumerate([r for r in read('landmarks') if int(r['scene'])==i and r['keep']=='1']):
                x,y = [float(r[k]) for k in ('xy' if not t else 'uv')]
                ax.plot(x,y,'o',ms=9,markerfacecolor='none',mec='#fff242',mew=1.3,
                        path_effects=stroke)
                ax.text(x-48 if x>440 else x+19,y-14,str(j+1),color='white',weight='bold',path_effects=stroke)
    f.subplots_adjust(wspace=.025,hspace=.04)
    finish(f,'types')


def matches():
    """Display the input and every retained automatic match for the same scene."""
    images = pair(126)
    points = [r for r in read('candidates') if r['scene'] == '126']
    f, axes = plt.subplots(2, 2, figsize=(4.1, 4.1))
    for col, (im, date, keys) in enumerate(zip(images, ('20.07.2022', '02.01.2023'), ('xy', 'uv'))):
        axes[0, col].set_title(date, fontsize=10)
        for ax in axes[:, col]:
            ax.imshow(im[:, :, ::-1])
            ax.set_axis_off()
        ax = axes[1, col]
        for idx, point in enumerate(points, 1):
            x, y = (int(point[k]) for k in keys)
            ax.plot(x, y, 'o', ms=8, mec='#fff242', mfc='none', mew=1.3, path_effects=stroke)
            dx, dy = [(-36, -22), (-36, -22), (25, 16), (20, 38), (20, -14)][idx-1]
            ax.text(x+dx, y+dy, str(idx), color='white', fontsize=9, weight='bold',
                    ha='center', va='center', path_effects=stroke)
    f.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=.02, hspace=.02)
    finish(f, 'matches')


def objects():
    f,axes=plt.subplots(2,4,figsize=(8,4.1))
    for col,i in enumerate([52,101,157,190]):
        for t,im in enumerate(pair(i)):
            ax=axes[t,col]
            ax.imshow(im[:,:,::-1])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if t==0:
                ax.set_title('Участок '+str(i))
            if col==0:
                ax.set_ylabel(['20.07.2022','02.01.2023'][t])
            if not t:continue
            for r in read('objects'):
                if int(r['scene'])!=i:continue
                x,y,u,v = [round(int(r[k])*512/352) for k in ('left','top','right','bottom')]
                ax.add_patch(Rectangle((x,y),u-x,v-y,lw=1.35,fill=False,
                     ec={'roof':'#58ffff','site':'#fff645','level':'#ff7445'}[r['state']],
                     path_effects=stroke))
    f.subplots_adjust(wspace=.025,hspace=.04)
    finish(f,'objects')


def vectors():
    f,axes=plt.subplots(1,2,figsize=(8,3.8))
    pts=[r for r in read('landmarks') if r['keep']=='1']
    for ax,keys in zip(axes,['RC','MO']):
        for c in keys:
            for surface,marker in [('ground','^'),('roof','o')]:
                rows=[r for r in pts if TYPES[int(r['scene'])]==c and r['surface']==surface]
                if not rows:continue
                x,y,u,v = np.array([[float(r[k]) for k in 'xyuv'] for r in rows]).T
                ax.scatter(u-x,v-y,c=colors[c],s=29,marker=marker,edgecolor='white',linewidth=.45,
                           label=names[c]+(' · земля' if surface=='ground' else ' · крыша'),alpha=.87)
        ax.plot([4,-35],[4*3**.5,-35*3**.5],ls='--',lw=1,c='#697887',zorder=-1)
        ax.grid(alpha=.22)
        ax.axhline(0,color='#98a6b0',lw=.8,zorder=-2)
        ax.axvline(0,color='#98a6b0',lw=.8,zorder=-2)
        ax.set(xlim=(-42,15),ylim=(18,-76),xlabel='Смещение вправо, пикс.')
        ax.legend(loc='upper right',fontsize=8,frameon=False)
    axes[0].set_ylabel('Смещение вниз, пикс.')
    f.tight_layout()
    finish(f,'vectors')


def chart():
    f,axes=plt.subplots(1,2,figsize=(8,3.4),sharey=True)
    data = read('summary')
    for ax,g,label in zip(axes,('visual','auto'),('Визуальные ориентиры','Автоматические соответствия')):
        vals = {(r['type'],r['method']):float(r['mean']) for r in data if r['group']==g}
        for j,k in enumerate(METHODS):
            ax.plot([vals['C',k],vals['R',k]],[j,j],lw=1.5,color='#b5c3cb',zorder=-1)
        for c in 'CR':
            ax.scatter([vals[c,k] for k in METHODS],range(len(METHODS)),color=colors[c],
                       s=34,edgecolor='white',lw=.5,label=names[c])
        ax.set_yticks(range(len(METHODS)),mn)
        ax.set(xlabel='Средняя ошибка, пикс.',title=label,xlim=(0,30))
        ax.grid(axis='x',alpha=.2)
        ax.set_ylim(7.5,-.5)
    f.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
    f.tight_layout(rect=(0,.08,1,1))
    finish(f,'contrast')


def details():
    # Keep identical absolute pixel coordinates in both dates; no resampling
    # of the winter scene. Only display the evaluated predictions.
    f,axes=plt.subplots(2,3,figsize=(7.4,4.9))
    for row,(i,j) in enumerate([(22,17),(25,19)]):
        a,b = pair(i)
        x,y,u,v = [float(read('landmarks')[j][k]) for k in 'xyuv']
        key = next(r for r in read('errors') if r['source']=='visual' and int(r['idx'])==j)
        m = next(m for name,m,_ in methods(*pair(i,True)) if name=='directional')
        p,q = m[int(y):int(y)+2,int(x):int(x)+2].mean(axis=(0,1))
        assert abs(float(key['directional'])-np.hypot(u-p,v-q))<.001
        for col,im in enumerate([a,b,b]):
            ax=axes[row,col]
            ax.imshow(im[:,:,::-1])
            ax.set(xlim=(x-110,x+80),ylim=(y+65,y-125),xticks=[],yticks=[])
            for sp in ax.spines.values():sp.set_visible(False)
            if row==0:ax.set_title(['Летний ориентир','Зима без поправки','Зима после поиска'][col])
            if col==0:ax.set_ylabel('Участок '+str(i))
            tx,ty = (u,v) if col else (x,y)
            ax.plot(tx,ty,'o',mfc='none',mec='#fff242',mew=1.6,ms=11,path_effects=stroke)
            if col:
                px,py = (x,y) if col==1 else (p,q)
                ax.plot(px,py,'+',ms=11,mew=1.8,color='#53f6ff',path_effects=stroke)
                value = ('%.1f пикс.'%np.hypot(px-u,py-v)).replace('.',',')
                ax.text(.95,.06,value,ha='right',transform=ax.transAxes,color='white',path_effects=stroke)
    f.subplots_adjust(hspace=.04,wspace=.04)
    finish(f,'details')


if __name__ == '__main__':
    plan()
    examples()
    matches()
    objects()
    vectors()
    chart()
    details()
