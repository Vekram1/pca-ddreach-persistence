"""Paper-sized views of the completed, unchanged experiment results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run(root):
    out=root/'output/research_completion_v1';figures=root/'paper_figures';figures.mkdir(exist_ok=True)
    r=json.loads((out/'results.json').read_text());s=json.loads((out/'synthetic/report.json').read_text())
    fits=np.load(out/'synthetic/fits.npz')
    methods=['axis_box','axis_ellipsoid','pca_box','pca_ellipsoid','pca_cov_ellipsoid']
    labels=['SAB','SAE','PCB','PME','PCE'];colors=['#777777','#548f7c','#204be0','#d17b00','#8e4bb5']
    plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'legend.fontsize':7.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.45));paths=[]
    for ax,orientation in zip(axes,['identity','fixed_random_orthogonal']):
        row=next(v for v in s['results'] if v['dimension']==2 and v['covariance_condition_number']==100 and v['distribution']=='gaussian' and v['repeat']==0 and v['orientation']==orientation)
        case=row['case'];center=fits[case+'_mean'];basis=fits[case+'_basis'];points=fits[case+'_illustration_points']
        ax.scatter(points[:,0],points[:,1],s=1,color='#999999',alpha=.4,rasterized=True)
        for k,label,color in zip(methods,labels,colors):
            scales=np.sqrt(fits[case+'_eigenvalues']) if k=='pca_cov_ellipsoid' else fits[case+'_axis_scales'] if k.startswith('axis') else fits[case+'_scales']
            rotation=np.eye(2) if k.startswith('axis') else basis;rho=row['methods'][k]['radius']
            if k.endswith('box'):z=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])
            else:
                angle=np.linspace(0,2*np.pi,400);z=np.column_stack([np.cos(angle),np.sin(angle)])
            boundary=(rho*z*scales)@rotation.T+center
            ax.plot(boundary[:,0],boundary[:,1],color=color,lw=1,label=label)
        ax.set_aspect('equal');ax.set(xlabel=r'$e_1$',ylabel=r'$e_2$',title='Aligned' if orientation=='identity' else 'Rotated')
    limx=max(max(abs(v) for v in ax.get_xlim()) for ax in axes);limy=max(max(abs(v) for v in ax.get_ylim()) for ax in axes)
    for ax in axes:ax.set_xlim(-limx,limx);ax.set_ylim(-limy,limy)
    handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.12,1,1),pad=.4)
    fig.savefig(figures/'geometry.png',dpi=300,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.45,3.25))
    tasks=r['verification_tasks'];axis={v['direction']:v for v in tasks if v['method']=='axis_box'}
    rows=[v for v in tasks if v['method']=='pca_ellipsoid' and v['group']!='coordinate']
    gains=[100*(1-v['minimum_symmetric_boundary']/axis[v['direction']]['minimum_symmetric_boundary']) for v in rows]
    ax.barh(np.arange(len(rows)),gains,color=colors[3],height=.65);ax.axvline(0,color='#333333',lw=.8)
    for j,value in enumerate(gains):ax.annotate(f'{value:+.1f}',(value,j),xytext=(2 if value>=0 else -2,0),textcoords='offset points',va='center',ha='left' if value>=0 else 'right',fontsize=7)
    ax.set_yticks(np.arange(len(rows)),[v['direction'] for v in rows]);ax.invert_yaxis()
    ax.set(xlim=(-11,20),xlabel='Reduction in required boundary (%)');ax.grid(axis='x',alpha=.12)
    fig.tight_layout(pad=.4);fig.savefig(figures/'coupled_constraints.png',dpi=300,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.45,2.05))
    for j,(k,label,color) in enumerate(zip(methods,labels,colors)):
        values=[v['normalized_integrated_width'] for v in r['results'] if v['method']==k and v['coverage_target']=='0.9999']
        ax.plot([min(values),max(values)],[j,j],color=color,lw=1.5)
        ax.scatter(values,j+np.linspace(-.1,.1,len(values)),color=color,s=12)
    ax.set_yticks(np.arange(5),labels);ax.invert_yaxis();ax.axvline(1,color='#333333',ls='--',lw=.7)
    ax.set(xlim=(.60,1.03),xlabel='Normalized integrated-width score');ax.grid(axis='x',alpha=.12)
    fig.tight_layout(pad=.4);fig.savefig(figures/'calibration_stability.png',dpi=300,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':run(Path(__file__).resolve().parents[1])
