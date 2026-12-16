from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
navy='#142f4a'; teal='#006e68'; rust='#a6421f'
f,ax=plt.subplots(figsize=(7.3,4.1));ax.set(xlim=(0,730),ylim=(0,332));ax.axis('off');f.subplots_adjust(0,0,1,1)
def box(x,y,w,h,title,body,c=navy,bg='#f2f6fa',ls='-'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=6',facecolor=bg,edgecolor=c,lw=1,linestyle=ls))
 ax.text(x+w/2,y+h-21,title,ha='center',va='center',color=c,weight='bold',fontsize=12.5)
 ax.text(x+w/2,y+(h-29)/2,body,ha='center',va='center',color=navy,linespacing=1.42,fontsize=11.8)
def arr(x,y,u,v,train=False):
 ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.25,mutation_scale=11,color=rust if train else navy,ls='--' if train else '-',shrinkA=1,shrinkB=1))
box(3,230,203,94,'Image and leaf box','Full image  ·  Crop\nMask  ·  Letterbox')
box(255,230,213,94,'Frozen features','DINOv2 per view\nDual adds ConvNeXt')
box(519,230,207,94,'Learned view gate',r'$f=\sum_v\alpha_v x_v$'+'\nFour softmax weights')
arr(206,277,255,277);arr(468,277,519,277);arr(623,230,623,196)
box(519,89,207,107,'Joint Cayley frame',r'$U=[U_P,U_B],\quad U^\top U=I$'+'\n'+r'$z_P=U_P^\top f,\quad z_B=U_B^\top f$',teal,'#e8f6f3')
box(255,89,213,107,'Subspace gains',r'Task   1.00'+'\n'+r'Background   0.25'+'\n'+r'Residual   0.60',teal,'#e8f6f3')
box(3,89,203,107,'Linear classifier','Temperature scaling\nClass probabilities\nConformal set')
arr(519,142,468,142);arr(255,142,206,142)
arr(623,89,623,61,True);arr(361,89,361,61,True)
box(3,3,723,58,'Auxiliary objectives during training','Paired background perturbations    ·    Masking-response probes on both blocks',rust,'#fff6ef','--')
f.savefig('Fig2.pdf');plt.close(f)
p=Path(__file__).parent/'evidence'
d=pd.read_csv(p/'distortion_per_fit.csv');w=pd.read_csv(p/'effective_weight_fractions.csv')
f,(a,b)=plt.subplots(2,1,figsize=(5,4.6));f.subplots_adjust(left=.23,right=.945,bottom=.115,top=.91,hspace=.88)
b.set_position([.14,.115,.805,.276])
for z,title in [(a,'(a)  Held-out coordinate distortion'),(b,'(b)  Background weight share')]:
 z.set_title(title,loc='left',color=navy,fontsize=10.5,pad=10,weight='bold')
 z.tick_params(length=0,pad=6,colors=navy)
 for spine in z.spines.values():spine.set_color('#bccbd5')
a.set_xscale('log');a.set_xlim(1e-17,1e4);a.set_xticks(10.**np.arange(-16,5,4),['10⁻¹⁶','10⁻¹²','10⁻⁸','10⁻⁴','1','10⁴']);a.grid(axis='x',color='#dde4ea',lw=.65);a.set_ylim(-.55,4.6)
a.set_yticks(range(5),['CISD-Net-S','Joint QR','Blockwise QR','Soft penalty','Free-form'])
for i,name in enumerate(['cisd_net_single','joint_qr','ablation_qr_decoupled_v1','ablation_soft_ortho','ablation_unconstrained']):
 v=d[d.config_name==name].distortion_normalized_rms;c=[teal,teal,navy,rust,rust][i]
 a.hlines(i,v.min(),v.max(),color=c,lw=2);a.plot([v.min(),v.max()],[i,i],'|',color=c);a.plot(v.median(),i,marker=['D','D','s','o','o'][i],color=c,ms=5)
a.set_xlabel('Input-normalized RMS (log scale)',labelpad=6,color=navy)
v=100*w.pivot(index=['protocol','seed'],columns='config_name',values='background_fraction')[['cayley_b020','cisd_net_single','cayley_b050']].values
x=[.2,.35,.5];b.set_ylim(0,.84);b.set_xlim(.17,.53);b.grid(axis='y',color='#dde4ea',lw=.65)
b.plot(x,v.T,color='#509e9b',lw=1,alpha=.8,marker='o',ms=3);b.plot(x,v.mean(0),color='black',lw=1.8,marker='D',ms=5)
b.set_xticks(x,['0.20','0.35','0.50']);b.set_xlabel('Attenuation coefficient $b$',labelpad=5,color=navy);b.set_yticks(np.arange(5)/5,[f'{t:.1f}%' for t in np.arange(5)/5]);f.savefig('Fig3.pdf')
