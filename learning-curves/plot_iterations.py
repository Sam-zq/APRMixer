"""Rebuild the manuscript's 12-panel figure from recorded iteration logs.
Tested with Python 3.12, NumPy 2.3.5, Matplotlib 3.10.7.
Run: python plot_iterations.py --output my-figure.pdf
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

data=Path(__file__).resolve().parent/'iterations'
blue,orange,green,light,navy,gray='#00649C','#B34806','#00745B','#5993AC','#002846','#425662'
models=['APRMixer','BarePatchMixer','iTransformer','PatchTST','TimeMixer','TimeXer','TimesNet','DLinear']
labels=['Station 4','DKASC Site 10']
rc={'font.family':'DejaVu Sans','font.size':7.2,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
    'xtick.direction':'out','ytick.direction':'out','axes.linewidth':.53,'axes.edgecolor':'#7C9099',
    'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2,'ytick.major.size':2,
    'xtick.major.pad':2,'ytick.major.pad':2,'xtick.labelsize':6.65,'ytick.labelsize':6.65,
    'xtick.color':gray,'ytick.color':gray,'text.color':'#142834','axes.labelcolor':gray,
    'legend.frameon':False,'pdf.compression':7,'path.simplify':False,'figure.facecolor':'white'}
def record(tag,initial):
    r=np.loadtxt(data/(tag+'.csv'),delimiter=',',skiprows=1,ndmin=2)
    assert np.isfinite(r).all() and np.array_equal(r[:,0],np.arange(initial,len(r)+initial))
    return r

def draw(dest,height):
    f=plt.figure(figsize=(451.2756/72,height/72))
    left=[.081,.314,.547,.780]
    w=.205
    def header(ax,i,title):
        ax.set_title('('+chr(97+i)+') '+title,loc='left',pad=3.2,fontsize=7.15,fontweight='bold')
        ax.grid(axis='y',color='#D5E0E5',lw=.45)
    def legend(x,y,handles,gap=1.0):
        f.legend(handles=handles,loc='center',bbox_to_anchor=(x,y),ncol=len(handles),
                 handlelength=1.85,columnspacing=gap,handletextpad=.45,borderpad=0,fontsize=6.9)
    legend(.51,.976,[Line2D([],[],lw=.8,color=light,label='Mini-batch MSE'),
                   Line2D([],[],lw=1.3,color=navy,label='Trailing mean (50 updates)'),
                   Line2D([],[],lw=.75,ls=(0,(3,2)),color=gray,label='Epoch boundary')],2)
    total=0
    for i,name in enumerate(models):
        row,col=divmod(i,4)
        ax=f.add_axes([left[col],[.695,.445][row],w,.177])
        header(ax,i,name)
        d=record('DKASC_'+name+'_H96_seed2021',1)
        x,y=d[:,0],d[:,-1]*1000
        total+=len(x)
        assert .385<y.min() and y.max()<620 and x[-1]<14600
        ax.set_yscale('log',base=10)
        ax.minorticks_off()
        ax.set_yticks([.5,5,50,500],labels=['0.5','5','50','500'])
        ax.set_ylim(.385,620)
        ax.set_xticks([0,7000,14000],labels=['0','7','14'])
        ax.tick_params(axis='y',labelleft=col==0,length=2 if col==0 else 0)
        ax.set_xlim(-200,14600)
        ax.tick_params(axis='x',labelbottom=bool(row),length=2 if row else 0)
        ax.plot(x,y,color=light,lw=.21)
        for end in x[np.flatnonzero(np.diff(d[:,1]))]:
            ax.axvline(end+.5,ls=(0,(3,2)),color=gray,lw=.53)
        ax.plot(x[49:],np.convolve(y,np.full(50,.02),mode='valid'),lw=1.0,color=navy)
    assert total==113602
    f.text(.012,.655,'Training MSE × 1,000 (log scale)',va='center',ha='center',rotation=90,fontsize=7.1)
    f.text(.52,.379,'Training iteration (thousands)',ha='center',fontsize=7.3)
    f.add_artist(Line2D([.012,.994],[.362,.362],transform=f.transFigure,lw=.55,color='#C3CFD5'))
    updates=0
    for col in range(4):
        j=col%2
        s=['S4','DKASC'][j]
        m='ETS' if col<2 else 'SARIMA'
        ax=f.add_axes([[.071,.304,.555,.800][col],.095,.181,.162])
        header(ax,col+8,m+' · '+['Station 4','DKASC'][j])
        inset=ax.inset_axes([.37,.49,.609,.469]) if col<2 else None
        orders=['No trend','Damped trend'] if col<2 else ['(1,0,0)','(0,0,1)','(1,0,1)']
        for k,desc in enumerate(orders):
            d=record(s+'_'+m+'_candidate'+str(k),0)
            updates+=len(d)-1
            st=dict(color=[blue,orange,green][k],marker=['o','s','^'][k],ls=['-','--','-.'][k],
                    lw=.8,mew=.63,ms=[3.45,2.05,2.6][k],mfc='none' if k==0 else 'white')
            ax.plot(*d.T,label=desc,**st)
            if inset is not None:
                st.update(ms=[2.1,1.15][k],mew=.38,lw=.57)
                inset.plot(*d[1:].T,**st)
        ax.margins(x=.039,y=.13 if col<2 else .19)
        ax.set_xticks([[0,10,20,26],[0,5,10,14],[0,5,10,15],[0,10,20]][col])
        ax.set_yticks([[100,350,600],[60,140,220],[-1.45,-1.15,-.85],[-1.65,-1.50,-1.35]][col])
        if inset is not None:
            inset.set_xticks([1,[26,14][col]])
            inset.tick_params(labelsize=5.7,length=1.2,pad=.7)
            inset.set_yticks([[90,100],[65,85]][col])
            inset.margins(x=.058,y=.11)
        if col in [0,2]:
            legend(.255 if col==0 else .764,.333,ax.get_legend_handles_labels()[0],.9)
    assert updates==132
    f.text(.52,.012,'Optimizer iteration',ha='center',fontsize=7.3)
    f.savefig(dest,metadata={'Title':'Training and optimization traces','CreationDate':None})
    plt.close(f)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='training_iterations.pdf')
    p.add_argument('--height',type=float,default=280)
    args=p.parse_args()
    with plt.rc_context(rc):
        draw(args.output,args.height)

